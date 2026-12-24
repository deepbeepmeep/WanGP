# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Upsamplers a model applies itself to the frames it makes. Each model_upsamplers slot accepts "realtime", explicit method IDs, or "3d" (all the
3D Refiners / Texturers, for a model that runs them on its mesh with shared.utils.mesh_postprocessing.process_mesh).
WanGP offers only these methods in the model's Post Processing tab (Late Post Processing keeps all of them), passes the chosen values to
generate() as model_upsampling and does not run them afterwards. The model opens a ModelUpsampling, which asks each chosen upsampler's
handler for a stream of frames (open_stream), and hands it its frames a chunk at a time: a model that streams its output (a live view)
shows them upsampled while it works."""
from __future__ import annotations

import contextlib
import queue
import threading

import numpy as np
import torch

from .processor_status import handler_method_available, handler_realtime

SLOTS = ("spatial", "temporal")


def allowed_methods(model_def, slot: str) -> set[str] | None:
    """Resolve at menu or validation time so extensions registered after model discovery participate."""
    methods = model_def.get("model_upsamplers", {}).get(slot)
    if methods != "realtime":
        return None if methods in (None, "3d") else set(methods)
    if slot == "spatial":
        from . import spatial_upsamplers as spatial
        handlers = spatial.upsampler_handlers(spatial.UPSAMPLER_TYPE_POSTPROCESSING)
    else:
        from . import temporal_upsamplers as temporal
        handlers = temporal.registered_temporal_upsamplers()
    allowed = set()
    for handler in handlers:
        definition = handler.query_upsampler_def() if slot == "spatial" else handler.query_temporal_upsampler_def()
        if handler_realtime(handler, definition):
            allowed.update(method for _, method in definition["methods"] if handler_method_available(handler, method))
    return allowed


def _split(value, slot: str):
    if slot == "temporal":
        from postprocessing import temporal_upsamplers
        return temporal_upsamplers.split_temporal_upsampling_value(value)
    from postprocessing import spatial_upsamplers
    return spatial_upsamplers.split_upsampling_value(value)


def validate(model_def, spatial_upsampling: str, temporal_upsampling: str) -> str:
    if "model_upsamplers" not in model_def:
        return ""
    for slot, value in zip(SLOTS, (spatial_upsampling, temporal_upsampling)):
        allowed = allowed_methods(model_def, slot) or set()
        split = _split(value, slot) if value else None
        if value and (split is None or split[0] not in allowed):
            return f"{slot.capitalize()} upsampling '{value}' is not available for this model" + (f" (choices: {', '.join(sorted(allowed))})" if allowed else "")
    return ""


def take(model_def, spatial_upsampling: str, temporal_upsampling: str, spatial_parameters=None, temporal_parameters=None):
    """(the request generate() receives as model_upsampling, or None, and the spatial / temporal values WanGP still runs itself)."""
    if "model_upsamplers" not in model_def or not (spatial_upsampling or temporal_upsampling):
        return None, spatial_upsampling, temporal_upsampling
    request = {"spatial": spatial_upsampling, "temporal": temporal_upsampling, "spatial_parameters": dict(spatial_parameters or {}), "temporal_parameters": dict(temporal_parameters or {})}
    return request, "", ""


class SpatialStreamHandoff:
    """One explicit, sequential transfer to a replacement stream, never a global worker pool.
    Set successor before closing the producer. Wait for close before opening the successor.
    Release an unclaimed stream if the replacement exits early.
    """
    def __init__(self):
        self.successor = self.pending = None

    def take(self, key):
        if self.pending is None:
            return None
        previous, stream = self.pending
        self.pending = None
        if key == previous and not getattr(stream, "closed", False):
            try:
                stream.restart()  # reset flow and temporal history, keep the worker
                return stream
            except Exception:
                stream.release()
                raise
        stream.release()
        return None

    def release(self):
        if self.pending is not None:
            _, stream = self.pending
            self.pending = None
            stream.release()


class ModelUpsampling:
    """The model's frames through the chosen upsamplers, temporal then spatial (WanGP's order), on a thread and a CUDA stream of their own:
    publish() queues a chunk (waiting while `depth` chunks are queued) and returns; each processed chunk goes to sink(frames, times,
    captures) in order. width, height, fps: the model's frames; output_width, output_height, fps_out: the processed ones. times / captures
    (seconds on the stream's clock / when their source frames were captured), when given, are interpolated for the generated frames."""

    def __init__(self, request, width: int, height: int, fps: float, sink, depth: int = 3):
        from postprocessing import spatial_upsamplers, temporal_upsamplers

        self.streams, self.sink, self.error, self.closed = [], sink, None, False
        self.handoff = request.get("spatial_handoff") if request["spatial"] and not request["temporal"] else None
        self.fps_in, self.on_chunk = fps, None  # optional observer of source times and output count, once per input chunk
        try:
            joint = temporal_upsamplers.joint_spatial_value(request["temporal"], request["spatial"])
            if request["temporal"]:
                handler = temporal_upsamplers.find_temporal_upsampler(request["temporal"])
                extra = dict(joint_spatial=joint, spatial_parameters=request["spatial_parameters"]) if joint else {}
                self.streams.append(handler.open_stream(request["temporal"], width, height, fps, request["temporal_parameters"], **extra))
                width, height, fps = self.streams[-1].output_width, self.streams[-1].output_height, fps * self.streams[-1].frame_multiplier
            if request["spatial"] and not joint:
                handler = spatial_upsamplers.find_postprocessing_upsampler(request["spatial"])
                reused = None
                if self.handoff is not None:
                    self.stream_key = (request["spatial"], width, height, fps, request["spatial_parameters"])
                    reused = self.handoff.take(self.stream_key)
                self.streams.append(reused if reused is not None else handler.open_stream(request["spatial"], width, height, fps, request["spatial_parameters"]))
                width, height = self.streams[-1].output_width, self.streams[-1].output_height
            for stream in self.streams:
                stream.warmup()
        except BaseException:
            self._release()
            raise
        self.output_width, self.output_height, self.fps_out = width, height, fps
        self.multiplier = int(np.prod([stream.frame_multiplier for stream in self.streams]))
        self.last_time = None
        self.cuda_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.queue = queue.Queue(maxsize=depth)
        self.thread = threading.Thread(target=self._run, name="Model Upsampling", daemon=True)
        self.thread.start()

    def _times(self, count, times, captures):
        """The times and captures of a chunk's processed frames (the frames generated between two frames get evenly spaced times)."""
        if times is None or self.multiplier == 1:
            return times, captures
        out_times, out_captures = [], []
        for index, t in enumerate(times):
            if self.last_time is not None:
                out_times += [self.last_time + (t - self.last_time) * step / self.multiplier for step in range(1, self.multiplier)]
                out_captures += [None if captures is None else captures[index]] * (self.multiplier - 1)
            out_times.append(t)
            out_captures.append(None if captures is None else captures[index])
            self.last_time = t
        return out_times, None if captures is None else out_captures

    def _run(self):
        with torch.cuda.stream(self.cuda_stream) if self.cuda_stream is not None else contextlib.nullcontext():
            while True:
                work = self.queue.get()
                if work is None:
                    return
                if self.error is not None:
                    continue
                frames, times, captures = work
                try:
                    source_times = times
                    times, captures = self._times(len(frames), times, captures)  # (the output frames')
                    shown = 0

                    def deliver(piece):  # the last upsampler's frames, handed on as they are made (the live view's latency)
                        nonlocal shown
                        if not shown and self.on_chunk is not None and source_times is not None:
                            self.on_chunk(source_times, len(times), self.fps_in)
                        self.sink(piece) if times is None else self.sink(piece, times[shown:shown + len(piece)], None if captures is None else captures[shown:shown + len(piece)])
                        shown += len(piece)
                    with torch.inference_mode():
                        for stream in self.streams[:-1]:
                            frames = stream.process_frames(frames)
                        self.streams[-1].process_frames(frames, emit=deliver)
                except BaseException as error:
                    self.error = error

    def publish(self, frames: np.ndarray, times=None, captures=None):
        if self.error is not None:
            raise self.error
        self.queue.put((frames, None if times is None else list(times), None if captures is None else list(captures)))

    def _release(self):
        for stream in self.streams:
            stream.release()
        self.streams = []

    def close(self, abort: bool = False):
        """Processes the queued chunks (dropped when aborting), then closes the upsamplers' streams."""
        if self.closed:
            return
        self.closed = True
        if abort:
            self.error = self.error or RuntimeError("aborted")
            for stream in self.streams:
                cancel = getattr(stream, "cancel", None)
                if callable(cancel):
                    cancel()
            while True:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break
        self.queue.put(None)
        self.thread.join()
        # The old sink has received the last frame. Only the spatial processor can
        # cross this boundary, never the timestamps, CUDA stream, queue or sink.
        if (not abort and self.error is None and self.handoff is not None and self.handoff.successor is not None
                and self.handoff.successor.pending is None and callable(getattr(self.streams[0], "restart", None))):
            finish = getattr(self.streams[0], "finish_video", None)
            if callable(finish):
                finish()
            self.handoff.successor.pending = self.stream_key, self.streams.pop()
        self._release()
        if not abort and self.error is not None:
            raise self.error
