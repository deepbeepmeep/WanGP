# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One source timeline for live video and offline postprocessing.

The model sees RGB in [0, 1]. WanGP passes either uint8 or signed floating point CTHW
video to offline processors, and THWC RGB bytes to a live stream.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from postprocessing import chunking
from . import core
from .core.history import FeatureHistory, video_history
from .core.runtime.tiled import tiled_video
from .engine import Engine
from .handlers import SPATIAL_CHUNKS, TEMPORAL_CHUNKS

_offline = None


def release_offline():
    global _offline
    if _offline is not None:
        _offline.release()
        _offline = None


def _shots(frames):
    """ObsSplat's luma cut test, confined to the available observations. Never wait for a future chunk."""
    if len(frames) > 1:
        small = frames[:, :3, ::max(1, frames.shape[2] // 64), ::max(1, frames.shape[3] // 96)].float()
        luma = small[:, 0] * .299 + small[:, 1] * .587 + small[:, 2] * .114
        diffs = luma.diff(dim=0).abs().mean((1, 2)).cpu().numpy()
        if frames.is_floating_point():
            diffs *= 127.5
        start = 0
        for i in np.flatnonzero(diffs > 18):
            neighbors = np.concatenate((diffs[max(start, i - 6):i], diffs[i + 1:i + 7]))
            if not len(neighbors) or diffs[i] > 6 * np.median(neighbors):
                yield frames[start:i + 1], True
                start = i + 1
        frames = frames[start:]
    yield frames, False


def _render_shot(engine, frames, space, multiplier, skip_first):
    """Time-major pieces. Emit the previous endpoint only when it has not already been delivered."""
    if space == 1:
        if not skip_first:
            yield frames[:1]
        if len(frames) == 1:
            return

    rgb = frames[:, :3].to(engine.device)
    if rgb.is_floating_point():
        rgb = rgb.float().add(1).mul_(.5).clamp_(0, 1)
    if len(frames) == 1:
        rgb = rgb.expand(2, -1, -1, -1).contiguous()
    # Keep ObsSplat's native time grid for a complete shot. In a continuing stream the
    # preceding frame is context only. A singleton uses just the first target of a static pair.
    targets = None
    if space == 1:
        intervals = torch.arange(len(frames) - 1, device=engine.device)
        tau = torch.full_like(intervals, .5, dtype=torch.float32)
        targets = intervals, tau
    elif skip_first or len(frames) == 1 or frames.shape[1] == 4:
        pos = torch.arange(int(skip_first), (len(frames) - 1) * multiplier + 1, device=engine.device) / multiplier
        intervals = pos.long().clamp_max_(len(rgb) - 2)
        tau = pos - intervals
        if skip_first or len(frames) == 1:
            targets = intervals, tau

    if frames.shape[1] == 4:
        alpha = frames[:, 3:4].to(device=engine.device, dtype=torch.float32)
        if len(frames) == 1:
            alpha = alpha.expand(2, -1, -1, -1)
        alpha = alpha.div(255) if frames.dtype == torch.uint8 else alpha.add(1).mul(.5)

    offset = 0
    pack_tiles = frames.dtype == torch.uint8 and frames.shape[1] == 3
    for piece in tiled_video(engine.model, rgb, space, multiplier, targets=targets, pack_tiles=pack_tiles):
        core.check_abort()
        count = len(piece)
        if frames.shape[1] == 4:
            # Alpha is a separate signal. Interpolate it at exactly the model's target times.
            idx = intervals[offset:offset + count]
            a = torch.lerp(alpha[idx], alpha[idx + 1], tau[offset:offset + count, None, None, None])
            piece = torch.cat((piece, F.interpolate(a, scale_factor=space, mode="bilinear").to(piece.device)), dim=1)
        if piece.dtype != torch.uint8:
            piece.clamp_(0, 1)
            piece = piece.mul_(255).add_(.5) if frames.dtype == torch.uint8 else piece.mul_(2).sub_(1)
        piece = piece.to(frames)
        if space == 1:
            # Preserve the originals exactly, including floating point samples.
            piece = torch.stack((piece, frames[offset + 1:offset + count + 1]), dim=1).flatten(0, 1)
        yield piece
        offset += count


def _pieces(engine, frames, space, multiplier, previous=None, last_output=None):
    if previous is not None:
        if previous.dtype == torch.uint8 and frames.is_floating_point():
            previous = previous.float().div_(127.5).sub_(1)
        elif previous.is_floating_point() and frames.dtype == torch.uint8:
            previous = previous.float().add(1).mul_(127.5).round_().clamp_(0, 255)
        frames = torch.cat((previous.to(frames), frames))
    skip = previous is not None
    for shot, ends_at_cut in _shots(frames):
        core.check_abort()
        if skip and len(shot) == 1:
            # Cut immediately after a chunk boundary. Offline continuation carries only the raw frame.
            if last_output is None and multiplier > 1:
                last_output = next(_render_shot(engine, shot, space, multiplier, False))
        else:
            for piece in _render_shot(engine, shot, space, multiplier, skip):
                last_output = piece[-1:]
                yield piece
        skip = False
        if multiplier > 1 and ends_at_cut:
            # Hold the last picture across the cut instead of inventing motion between unrelated shots.
            yield last_output


def _write_video(engine, sample, space, multiplier, previous, output):
    """Render into the final buffer. Keep the same window and endpoint ownership as file processing."""
    rules = TEMPORAL_CHUNKS if multiplier > 1 else SPATIAL_CHUNKS
    frame_bytes = output[:, 0].numel() * output.element_size() * multiplier
    plans = chunking.chunk_plans(rules, rules.method, sample.shape[1], frame_bytes)
    left = None
    written = 0
    for i, plan in enumerate(plans):
        start = plan.control_start_frame
        frames = sample[:, start:start + plan.requested_frames].transpose(0, 1)
        next_overlap = plans[i + 1].overlap_frames if i + 1 < len(plans) else 0
        first = written
        for piece in _pieces(engine, frames, space, multiplier, previous):
            output[:, written:written + len(piece)].copy_(piece.transpose(0, 1))
            written += len(piece)
            yield written - next_overlap
        previous = None
        if len(plans) > 1:
            pieces, left, _ = chunking.join_chunk(rules, output[:, first:written], left, overlap_frames=plan.overlap_frames,
                                                  source_frames=len(frames), next_overlap_frames=next_overlap)
            # join_chunk leaves each body in place. Spatial overlap can also return a blended head.
            if len(pieces) > 1:
                output[:, first:first + pieces[0].shape[1]].copy_(pieces[0])
            written = first + sum(piece.shape[1] for piece in pieces)


class _ChunkProgress:
    """Track submitted work without waiting for CUDA or reading any device tensors."""

    def __init__(self, model, callback):
        rvrt = model.encoder.rvrt
        self.clip = rvrt.cfg.clip
        self.passes = len(rvrt.backbone)
        self.callback = callback
        self.last = time.monotonic()
        self.bar = None

    def begin(self, frames, targets, tiles=1, group_size=None):
        # Each group repeats the flow, recurrent pairs and motion heads per tile.
        pairs = (frames + self.clip - 1) // self.clip
        groups = (targets + group_size - 1) // group_size if group_size else 1
        self.total = tiles * (groups * (2 + self.passes * pairs) + targets)
        self.tiles = tiles
        self.tile = 1
        self.done = 0

    def advance(self, phase, steps):
        self.done += steps
        if self.done == self.total:
            self.close()
            return
        now = time.monotonic()
        if now - self.last < 1 / 3:
            return
        self.last = now
        label = f"ObsSplat - Tile {self.tile}/{self.tiles} - {phase}" if self.tiles > 1 else f"ObsSplat - {phase}"
        if self.bar is None:
            self.bar = tqdm(total=self.total, desc=label, initial=self.done, leave=False, mininterval=0)
        else:
            self.bar.set_description_str(label, refresh=False)
            self.bar.update(self.done - self.bar.n)
        if self.callback is not None:
            self.callback(label, self.done, self.total)

    def frames_written(self, title, written, count):
        if self.callback is None:
            return
        if written == count or (self.bar is None and time.monotonic() - self.last >= 1 / 3):
            self.callback(title, written, count)
            self.last = time.monotonic()

    def close(self):
        if self.bar is not None:
            self.bar.close()
            self.bar = None


@torch.inference_mode()
@video_history()
def offline(handler, sample, space, multiplier, *, previous=None, processing_device=None, init_pipe=None,
            abort_callback=None, progress_callback=None, **kwargs):
    global _offline
    if abort_callback is not None and abort_callback():
        return None
    title = "Upsampling Video With ObsSplat"
    if space == 1 and previous is None and sample.shape[1] == 1:
        # With no interval there is nothing to predict or load.
        if progress_callback is not None:
            progress_callback(title, 0, 1)
        with tqdm(total=1, desc=title, unit="frames") as bar:
            output = sample.clone(memory_format=torch.contiguous_format)
            bar.update()
        if progress_callback is not None:
            progress_callback(title, 1, 1)
        return output
    if _offline is None or _offline.model is None or _offline.path != handler.checkpoint():
        release_offline()
        if progress_callback is not None:
            progress_callback("Loading ObsSplat", 0, 1)
        _offline = Engine(handler, init_pipe=init_pipe, processing_device=processing_device)
    engine = _offline
    engine.prepare()
    count = (sample.shape[1] - 1) * multiplier + (multiplier if previous is not None else 1)
    output = sample.new_empty((sample.shape[0], count, sample.shape[2] * space, sample.shape[3] * space))
    last_poll = 0.

    def cancelled():
        nonlocal last_poll
        now = time.monotonic()
        if abort_callback is not None and now - last_poll >= 1 / 3:
            last_poll = now
            return abort_callback()
        return False

    tracker = _ChunkProgress(engine.model, progress_callback)
    progress_token = core.progress.set(tracker)
    token = core.abort.set(cancelled)
    try:
        if progress_callback is not None:
            progress_callback(title, 0, count)
        with tqdm(total=count, desc=title, unit="frames") as bar:
            prior = None if previous is None else previous.transpose(0, 1)
            written = 0
            for written in _write_video(engine, sample, space, multiplier, prior, output):
                bar.update(written - bar.n)
                tracker.frames_written(title, written, count)
            if written != count:
                raise RuntimeError(f"ObsSplat returned {written} frames, expected {count}")
        return output
    except core.Cancelled:
        return None
    finally:
        core.abort.reset(token)
        core.progress.reset(progress_token)
        tracker.close()
        engine.clear_scratch()


class Stream:
    def __init__(self, handler, width, height, space, multiplier):
        self.handler = handler
        self.output_width, self.output_height = width * space, height * space
        self.space, self.frame_multiplier = space, multiplier
        self.engine = self.previous = self.last_output = None
        self.stopped = threading.Event()
        self.history = FeatureHistory()
        self._lock = threading.Lock()
        self._processing = False
        self.closed = False

    def warmup(self):
        if self.closed:
            raise RuntimeError("ObsSplat stream is closed")
        if self.engine is None:
            self.engine = Engine(self.handler, live=True)
        self.engine.prepare()

    @torch.inference_mode()
    def process_frames(self, frames, emit=None):
        with self._lock:
            self._processing = True
        try:
            with self.history.activate():
                return self._process_frames(frames, emit)
        except BaseException:
            self.history.close()
            raise
        finally:
            with self._lock:
                self._processing = False
                if self.stopped.is_set():
                    self.history.close()

    def _process_frames(self, frames, emit):
        if self.closed or self.engine is None:
            raise RuntimeError("ObsSplat stream is not open")
        if not len(frames):
            return 0 if emit is not None else np.empty((0, self.output_height, self.output_width, 3), dtype=np.uint8)
        data = torch.from_numpy(frames).permute(0, 3, 1, 2)
        pieces = []
        count = 0
        token = core.abort.set(self.stopped.is_set)
        try:
            self.engine.prepare()
            for piece in _pieces(self.engine, data, self.space, self.frame_multiplier, self.previous, self.last_output):
                value = piece.permute(0, 2, 3, 1).contiguous().numpy()
                if emit is None:
                    pieces.append(value)
                else:
                    emit(value)
                    count += len(value)
            self.previous = data[-1:].clone()
            if self.frame_multiplier > 1:
                self.last_output = piece[-1:].clone()
            if emit is not None:
                return count
            return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)
        finally:
            core.abort.reset(token)

    def finish_video(self):
        self.history.close()
        self.previous = self.last_output = None

    def restart(self):
        self.finish_video()
        self.stopped.clear()

    def cancel(self):
        self.stopped.set()
        # A running worker owns its transfers until it unwinds.
        with self._lock:
            if not self._processing:
                self.history.close()

    def release(self):
        self.closed = True
        self.finish_video()
        if self.engine is not None:
            self.engine.release()
            self.engine = None
