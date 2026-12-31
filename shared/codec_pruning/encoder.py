# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The H.264 encode of codec pruning: x264 through an FFmpeg binary, with the settings the CodecOPSD adapters were
trained on (arXiv 2611.31184 and the published settings of its codec pruning). The encoder's decisions are the pruning
signal, so nothing here may change for speed: preset, crf, x264 options and the thread count all change the stream."""
import os
import subprocess
import sys
import threading
from dataclasses import dataclass, replace

import numpy as np

from shared import media_process

TOKEN = 32  # pixels of a token: 2 x 2 macroblocks
FPS = 16
X264_PARAMS = "scenecut=0:bframes=0:ref=1:aq-mode=0"


@dataclass(frozen=True)
class Kind:
    preset: str
    crf: int
    keyint: int
    motion_px: float  # motion threshold in pixels, given at 480 x 640
    residual: float  # mean |luma residual| threshold
    residual_short_side: int | None = None  # pictures: the residual threshold is given at this short side


_VIDEO = Kind("ultrafast", 33, 250, 5.0, 1.0)
KINDS = {
    "video": _VIDEO,
    "image": Kind("superfast", 35, 1, 4.0, 1.5, 1024),
    "motion_track": replace(_VIDEO, motion_px=1.0, residual=0.5),
    "bbox": replace(_VIDEO, motion_px=1.0, residual=0.1),
    "degradation": replace(_VIDEO, preset="veryfast"),
}

FFMPEG = None  # path of the FFmpeg binary to use; None: WanGP's ffmpeg_bins, else the one of imageio-ffmpeg
IN_PROCESS_PICTURES = False  # single pictures through PyAV's libx264 (`encode_in_process`) instead of an FFmpeg process


def ffmpeg_path():
    if FFMPEG is not None:
        return FFMPEG
    local = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ffmpeg_bins", "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if os.path.isfile(local):
        return local
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def x264_threads(height):
    """One x264 thread per two macroblock rows: x264's decisions depend on its thread count, so it never follows the machine."""
    return max(1, height // TOKEN)


def x264_command(width, height, kind, ffmpeg=None, threads=None, planar=False):
    settings = KINDS[kind] if isinstance(kind, str) else kind
    return [ffmpeg or ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gbrp" if planar else "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", settings.preset, "-crf", str(settings.crf), "-g", str(settings.keyint), "-pix_fmt", "yuv444p",
            "-x264-params", X264_PARAMS, "-threads", str(threads or x264_threads(height)), "-f", "h264", "pipe:1"]


def padded_size(height, width):
    return -(-height // TOKEN) * TOKEN, -(-width // TOKEN) * TOKEN


def _uint8(frames):
    if hasattr(frames, "detach"):
        frames = frames.detach()
        if frames.dtype != np.uint8 and str(frames.dtype) != "torch.uint8":
            frames = frames.float().add(1).mul(127.5).round().clamp(0, 255).byte()
        frames = frames.cpu().numpy()
    elif frames.dtype != np.uint8:
        frames = np.clip(np.rint((frames.astype(np.float32) + 1) * 127.5), 0, 255).astype(np.uint8)
    return frames


def rgb24_frames(frames):
    """Yield the frames of a guide as contiguous uint8 RGB [H', W', 3] arrays, reflect-padded at the bottom / right to
    multiples of 32. `frames`: [C, T, H, W] uint8 0..255 or float in [-1, 1] (torch tensor or NumPy array)."""
    frames = _uint8(frames)
    height, width = frames.shape[-2:]
    pad_h, pad_w = (p - s for p, s in zip(padded_size(height, width), (height, width)))
    for t in range(frames.shape[1]):
        frame = frames[:, t].transpose(1, 2, 0)
        yield np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect") if pad_h or pad_w else np.ascontiguousarray(frame)


def planar_frames(frames):
    """Yield the same frames plane by plane in FFmpeg's gbrp order (G, B, R), each a contiguous uint8 [H', W'] array: no
    copy when the guide needs no padding. FFmpeg converts gbrp and rgb24 to the same yuv444p (checked for every colour
    by tests/codec_pruning), so the stream is the one of the rgb24 input."""
    frames = _uint8(frames)
    height, width = frames.shape[-2:]
    pad_h, pad_w = (p - s for p, s in zip(padded_size(height, width), (height, width)))
    for t in range(frames.shape[1]):
        for c in (1, 2, 0):
            yield np.pad(frames[c, t], ((0, pad_h), (0, pad_w)), mode="reflect") if pad_h or pad_w else np.ascontiguousarray(frames[c, t])


def _feed(pipe, frames, errors):
    try:
        for frame in frames:
            pipe.write(frame.data)
    except Exception as error:  # a closed pipe means FFmpeg stopped: its return code and stderr say why
        errors.append(error)
    finally:
        try:
            pipe.close()
        except OSError:
            pass


def encode_stream(frames, height, width, kind, ffmpeg=None, threads=None, chunk=1 << 16, planar=False):
    """Encode RGB frames (an iterable of uint8 [height, width, 3] arrays, or of planes from `planar_frames` with `planar`;
    sizes multiples of 32) and yield the H.264 elementary stream (Annex B) in pieces as x264 produces it."""
    command = x264_command(width, height, kind, ffmpeg, threads, planar)
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    process = media_process.popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
    errors, stderr = [], []
    feeder = threading.Thread(target=_feed, args=(process.stdin, frames, errors), daemon=True)
    drain = threading.Thread(target=lambda: stderr.append(process.stderr.read()), daemon=True)
    feeder.start(), drain.start()
    try:
        while True:
            piece = process.stdout.read1(chunk)
            if not piece:
                break
            yield piece
    finally:
        if process.poll() is None and feeder.is_alive():
            process.kill()
        process.stdout.close()
        feeder.join(), drain.join(), process.wait()
        process.stderr.close()
    if process.returncode:
        raise RuntimeError(f"codec pruning: FFmpeg failed ({process.returncode}): {stderr[0].decode(errors='replace').strip()[-2000:]}")
    if errors:
        raise errors[0]


def encode_in_process(frames, height, width, kind, threads=None):
    """The same encode with the libx264 of PyAV, in this process: no FFmpeg process to start, which is most of the time
    of a single picture (a long video is faster through the FFmpeg process, which converts and encodes in its own
    threads). Frame threads as FFmpeg's command line uses: PyAV's default, slice threads, writes other streams."""
    from fractions import Fraction

    import av
    settings = KINDS[kind] if isinstance(kind, str) else kind
    context = av.CodecContext.create("libx264", "w")
    context.width, context.height, context.pix_fmt, context.time_base, context.framerate = width, height, "yuv444p", Fraction(1, FPS), Fraction(FPS, 1)
    context.gop_size, context.thread_count, context.thread_type = settings.keyint, threads or x264_threads(height), "FRAME"
    context.options = {"preset": settings.preset, "crf": str(settings.crf), "x264-params": X264_PARAMS}
    out = []
    for t, frame in enumerate(frames):
        picture = av.VideoFrame.from_ndarray(frame, format="rgb24").reformat(format="yuv444p")
        picture.pts = t
        out += [bytes(packet) for packet in context.encode(picture)]
    return b"".join(out + [bytes(packet) for packet in context.encode(None)])


def encode(frames, height, width, kind, ffmpeg=None, threads=None, planar=False):
    return b"".join(encode_stream(frames, height, width, kind, ffmpeg, threads, planar=planar))
