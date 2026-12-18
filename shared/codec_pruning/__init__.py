# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Codec pruning of reference tokens (CodecOPSD, arXiv 2611.31184), written for WanGP from the paper and the published
description of the method: a reference picture or video is encoded with H.264 and the 32 x 32 pixel tokens the encoder
spends neither motion nor residual on are dropped before the transformer. It reads pixels only: no model, no GPU.

    masks = prune(guide, kind="video", drop=0.7)        # guide: [C, T, H, W] uint8 0..255 or float in [-1, 1]
    masks.keep, masks.text_keep                         # bool [T', H / 32, W / 32]: transformer rows, text encoder tokens
    future = submit(pool, picture, kind="image")        # in a thread, while the GPU encodes the same reference

The encode is x264 through FFmpeg (`encoder`), the stream is read by WanGP's own reader (`h264_reader`), the decision
is in `masks`. The masks follow the encoder's decisions, so its settings and thread count are part of the method."""
import threading
from dataclasses import dataclass

import numpy as np

from . import encoder, h264_reader, masks
from .encoder import KINDS
from .masks import COSMOS3, MINIMAX_H3, frame_groups

__all__ = ["prune", "submit", "signals", "warm_up", "PruneMasks", "MINIMAX_H3", "COSMOS3", "KINDS", "frame_groups"]

_work = threading.local()


@dataclass
class PruneMasks:
    keep: object  # bool [T', H / 32, W / 32]: tokens the transformer keeps
    text_keep: object  # the same grid: tokens a text encoder that reads the reference keeps
    motion: np.ndarray = None  # token signals the decision used
    residual: np.ndarray = None


def _reader_work(rows, columns):
    work = getattr(_work, "value", None)
    if work is None or (work.mbh, work.mbw) != (rows, columns):
        work = _work.value = h264_reader.Work(columns, rows)
    return work


def read_stream(pieces, frames, rows, columns):
    """Read an H.264 stream as it arrives (an iterable of byte pieces) into per-frame, per-macroblock arrays
    (kind, residual, mv2) [frames, rows, columns]; every frame is read as soon as its last byte is there."""
    kind, residual, mv2 = np.empty((frames, rows, columns), np.uint8), np.empty((frames, rows, columns), np.int32), np.empty((frames, rows, columns), np.int32)
    work, buffer, state = _reader_work(rows, columns), bytearray(), {"sps": None, "params": None, "slices": [], "frame": 0, "nal": -1, "scan": 0}

    def flush():
        if not state["slices"]:
            return
        if state["frame"] >= frames:
            raise ValueError(f"codec pruning: the encoder returned more than {frames} frames")
        data = np.frombuffer(buffer, np.uint8)
        work.frame(data, state["slices"], state["params"])
        del data
        t = state["frame"]
        kind[t], residual[t], mv2[t] = work.mbi[:, h264_reader.M_KIND].reshape(rows, columns), work.resid.reshape(rows, columns), work.mv2.reshape(rows, columns)
        state["frame"], state["slices"] = t + 1, []

    def unit(start, end):
        while end > start and buffer[end - 1] == 0:
            end -= 1
        nal_type = buffer[start] & 31
        if nal_type in (1, 5):
            if buffer[start + 1] & 0x80:  # first_mb_in_slice 0: the previous picture is complete
                flush()
            state["slices"].append((start, end))
        elif nal_type == 7:
            state["sps"] = h264_reader.parse_sps(bytes(buffer[start:end]))
            if (state["sps"]["mbh"], state["sps"]["mbw"]) != (rows, columns):
                raise ValueError("codec pruning: the stream is not of the size that was encoded")
        elif nal_type == 8:
            state["params"] = h264_reader.parameters(state["sps"], h264_reader.parse_pps(bytes(buffer[start:end])))
        else:
            h264_reader._refuse(nal_type in (2, 3, 4, 20, 21), f"NAL unit type {nal_type}")

    for piece in pieces:
        buffer += piece
        while True:
            found = buffer.find(b"\x00\x00\x01", state["scan"])
            if found < 0:
                state["scan"] = max(len(buffer) - 2, 0)
                break
            if state["nal"] >= 0:
                unit(state["nal"], found)
            state["nal"] = state["scan"] = found + 3
    if state["nal"] >= 0 and len(buffer) > state["nal"]:
        unit(state["nal"], len(buffer))
    flush()
    if state["frame"] != frames:
        raise ValueError(f"codec pruning: {state['frame']} frames read, {frames} encoded")
    return kind, residual, mv2


def signals(frames, kind="video", grid=MINIMAX_H3, ffmpeg=None):
    """Token signals (motion in pixels, mean |luma residual|) [T', H / 32, W / 32] of a guide [C, T, H, W]."""
    height, width = encoder.padded_size(*frames.shape[-2:])
    if encoder.IN_PROCESS_PICTURES and frames.shape[1] == 1 and ffmpeg is None:
        stream = [encoder.encode_in_process(encoder.rgb24_frames(frames), height, width, kind)]
    else:
        stream = encoder.encode_stream(encoder.planar_frames(frames), height, width, kind, ffmpeg, planar=True)
    return masks.token_signals(*read_stream(stream, frames.shape[1], height // 16, width // 16), grid)


def prune(frames, kind="video", grid=MINIMAX_H3, drop=None, select="max", ffmpeg=None):
    """Masks of a reference. frames: [C, T, H, W] RGB, uint8 0..255 or float in [-1, 1] (a picture: one frame), as a torch
    tensor or a NumPy array. kind: "image" for pictures (threshold decision), "video" for RGB videos, or a condition
    of `KINDS`. drop: share of a video's tokens to drop by priority (0.7 for MiniMax H3 references), None for the threshold
    decision. Returns masks as torch tensors when given one, else NumPy arrays."""
    motion, residual = signals(frames, kind, grid, ffmpeg)
    height, width = encoder.padded_size(*frames.shape[-2:])
    keep, text_keep = masks.decide(motion, residual, kind, height, width, drop, select)
    if hasattr(frames, "detach"):
        import torch
        keep, text_keep = torch.from_numpy(keep), torch.from_numpy(text_keep)
    return PruneMasks(keep, text_keep, motion, residual)


def submit(pool, frames, kind="video", grid=MINIMAX_H3, drop=None, select="max", ffmpeg=None):
    """`prune` in a thread of `pool` (a concurrent.futures executor): returns a future of the masks. The encoder is a
    process of its own and the reader runs without the interpreter lock, so the caller's thread stays free for the GPU."""
    return pool.submit(prune, frames, kind, grid, drop, select, ffmpeg)


def warm_up():
    """Read one tiny video and one tiny picture, so that the reader's compiled code is loaded (or, the first time on a
    machine, compiled: about twenty seconds) before the first reference needs it. Meant for a thread at model load."""
    frames = np.zeros((3, 5, 64, 64), np.uint8)
    frames[:, 1:, 16:48, 16:48] = 200
    prune(frames, "video", drop=0.7), prune(frames[:, 1:2], "image")
