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
from concurrent.futures import ThreadPoolExecutor
from functools import partial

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

    def __init__(self, request, width: int, height: int, fps: float, sink, depth: int = 3, *, camera=False):
        from postprocessing import spatial_upsamplers, temporal_upsamplers

        self.streams, self.sink, self.error, self.closed = [], sink, None, False
        self.handoff = request.get("spatial_handoff") if request["spatial"] and not request["temporal"] else None
        self.fps_in, self.on_chunk = fps, None  # optional observer of source times and output count, once per input chunk
        try:
            if camera and request["temporal"] and request["spatial"]:
                # Private to this stream. Neither the saved settings nor a
                # following file or audio-led session inherits camera policy.
                request = dict(request, temporal_parameters=dict(request["temporal_parameters"], live_camera=True),
                               spatial_parameters=dict(request["spatial_parameters"], live_camera=True))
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
        # Only independent CPU/native sessions can overlap. Keep the extra in-flight
        # chunk within the queue budget, and never overlap calls on the same stream.
        self.pipeline = depth > 1 and len(self.streams) == 2 and all(getattr(s, "pipeline_safe", False) for s in self.streams)
        self.queue = queue.Queue(maxsize=depth - int(self.pipeline))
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

    @torch.inference_mode()
    def _deliver(self, process, times, captures, source_times):
        shown = 0

        def deliver(piece):
            nonlocal shown
            if not shown and self.on_chunk is not None and source_times is not None:
                self.on_chunk(source_times, len(times), self.fps_in)
            if times is None:
                self.sink(piece)
            else:
                self.sink(piece, times[shown:shown + len(piece)], None if captures is None else captures[shown:shown + len(piece)])
            shown += len(piece)

        process(emit=deliver)

    def _camera_chunk(self, spatial, previous, frames, prepare, times, captures, source_times):
        """Start the spatial stage with the first interpolated pair. Preparation
        stays in source order. The queue holds at most the pieces of this one
        edit and the renderer retains a single delivery clock for all of them."""
        ready = queue.SimpleQueue()
        rendering = None

        def render(emit):
            while (process := ready.get()) is not None:
                process(emit=emit)

        def enqueue(piece):
            nonlocal rendering
            ready.put(prepare(piece))
            if rendering is None:
                if previous is not None:
                    previous.result()
                rendering = spatial.submit(self._deliver, render, times, captures, source_times)

        try:
            self.streams[0].process_frames(frames, emit=enqueue)
        finally:
            ready.put(None)
        return rendering if rendering is not None else previous

    def _run(self):
        pending = None
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Spatial Upsampling") if self.pipeline else contextlib.nullcontext()
        cuda = torch.cuda.stream(self.cuda_stream) if self.cuda_stream is not None else contextlib.nullcontext()
        with worker as spatial, cuda:
            while True:
                work = self.queue.get()
                if work is None:
                    if pending is not None:
                        try:
                            pending.result()
                        except BaseException as error:
                            self.error = self.error or error
                    return
                if self.error is not None:
                    continue
                frames, times, captures = work
                try:
                    source_times = times
                    times, captures = self._times(len(frames), times, captures)  # (the output frames')
                    with torch.inference_mode():
                        last = self.streams[-1]
                        prepare = getattr(last, "prepare_frames", None) if spatial is not None else None
                        if captures is not None and prepare is not None and len(frames) > 1:
                            pending = self._camera_chunk(spatial, pending, frames, prepare, times, captures, source_times)
                            continue
                        for stream in self.streams[:-1]:
                            frames = stream.process_frames(frames)
                        # CPU guides for this chunk can start while the renderer
                        # is still finishing the previous one.
                        process = prepare(frames) if prepare is not None else partial(last.process_frames, frames)
                    if spatial is None:
                        self._deliver(process, times, captures, source_times)
                    else:
                        if pending is not None:
                            pending.result()
                        if self.error is None:
                            pending = spatial.submit(self._deliver, process, times, captures, source_times)
                except BaseException as error:
                    self.error = self.error or error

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
