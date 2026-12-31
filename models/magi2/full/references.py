# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

# Modified for WanGP by DeepBeepMeep, 2026. See LICENSE and NOTICE.
"""MAGI-2 reference media, adapted from SandAI's inference/pipeline/references.py."""
from __future__ import annotations

from dataclasses import dataclass
import functools
import math
import os
import re

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps

from shared import media_process

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# Videos and every audio track keep their first 30 s.
MAX_REFERENCE_SECONDS = 30.0
MAX_REFERENCE_IMAGES = 50
# Each video and standalone audio runs 2-30 s, at most 60 s of either in all (with a little container slack).
CLIP_SECONDS, TOTAL_SECONDS, SECONDS_SLACK = (2.0, 30.0), 60.0, 0.1
# Each reference video frame fits one output frame's pixel budget, up to this area.
REFERENCE_VIDEO_FPS = 12.5
REFERENCE_VIDEO_PIXELS = 896 * 513
# Reference images of the base: fit into the nearest aspect bucket (width, height), black pad in whole 16 px cells.
IMAGE_BUCKETS = (
    (1024, 1024), (1200, 896), (896, 1200), (1248, 832), (832, 1248), (1360, 768), (768, 1360), (1440, 720),
    (720, 1440), (1568, 672), (1776, 592), (592, 1776), (2048, 512), (512, 2048),
)  # fmt: skip
PAD_CELL = 16


# ---------------------------------------------------------------------------
# Media probing
# ---------------------------------------------------------------------------

_STREAM = re.compile(r"^\s*Stream #")
_SAR = re.compile(r"\[SAR (\d+):(\d+) DAR")
_ROTATION = re.compile(r"display ?matrix: rotation of (-?\d+(?:\.\d+)?)|^\s*rotate\s*: (-?\d+(?:\.\d+)?)", re.I | re.M)
_DURATION = re.compile(r"^  Duration: (\d+):(\d+):(\d+(?:\.\d+)?),", re.M)


@functools.lru_cache(maxsize=256)
def _media_report(path: str, size: int, mtime_ns: int) -> str:
    return media_process.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace").stderr


def media_report(path) -> str:
    """``ffmpeg -i``'s report on ``path``."""
    stat = os.stat(path)
    return _media_report(str(path), stat.st_size, stat.st_mtime_ns)


def media_seconds(path) -> float | None:
    match = _DURATION.search(media_report(path))
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def video_has_audio(path) -> bool:
    return any(_STREAM.match(line) and ": Audio:" in line for line in media_report(path).splitlines())


def video_size(path) -> tuple[int, int]:
    """Displayed (width, height) of the first video stream other than cover art: the coded size with the width scaled
    by the sample aspect ratio, swapped under a 90 / 270 degree rotation (ffmpeg decodes such a stream upright)."""
    lines = media_report(path).splitlines()
    for index, line in enumerate(lines):
        if not _STREAM.match(line) or ": Video:" not in line or "(attached pic)" in line:
            continue
        size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line.split(": Video:", 1)[1])
        if size is None:
            break
        width, height = int(size[1]), int(size[2])
        if (sar := _SAR.search(line)) and int(sar[1]) > 0 and int(sar[2]) > 0:
            width = round(width * int(sar[1]) / int(sar[2]))
        block = []
        for follow in lines[index + 1 :]:
            if _STREAM.match(follow) or not follow.startswith(" "):
                break
            block.append(follow)
        rotation = 0.0
        for match in _ROTATION.finditer("\n".join(block)):
            rotation = float(match[1] or match[2])
        return (height, width) if round(rotation) % 180 else (width, height)
    raise ValueError(f"cannot find the video size of {path}")


def load_image(path) -> Image.Image:
    """An RGB image, EXIF orientation applied."""
    if isinstance(path, Image.Image):
        return ImageOps.exif_transpose(path).convert("RGB")
    with Image.open(path) as source:
        source.load()
        return ImageOps.exif_transpose(source).convert("RGB")


# ---------------------------------------------------------------------------
# Pixels and waveforms
# ---------------------------------------------------------------------------


def _select_bucket(width: int, height: int) -> tuple[int, int]:
    return min(IMAGE_BUCKETS, key=lambda size: abs(math.log(width / height) - math.log(size[0] / size[1])))


def _contain_size(width: int, height: int, bucket_w: int, bucket_h: int) -> tuple[int, int]:
    if width / height > bucket_w / bucket_h:
        return bucket_w, round(height / width * bucket_w)
    if width / height < bucket_w / bucket_h:
        return round(width / height * bucket_h), bucket_h
    return bucket_w, bucket_h


def _cell_pad(pad: int) -> int:
    return (pad + PAD_CELL // 2) // PAD_CELL * PAD_CELL


def prepare_reference_image(path, pixel_budget: int = 0) -> np.ndarray:
    """[1, H, W, 3] uint8 base reference image: lanczos fit into its aspect bucket on black. Each side's pad is rounded
    to whole 16 px VAE cells (the image stretched over the rest), since a pad ending inside a cell is encoded into it
    as a dark line the model then draws. A zero budget keeps SandAI's original bucket."""
    image = load_image(path)
    width, height = _select_bucket(*image.size)
    if pixel_budget:
        width, height = area_resize(width, height, max(PAD_CELL**2, pixel_budget), allow_upscale=True)
    fit_w, fit_h = _contain_size(*image.size, width, height)
    pad_w, pad_h = width - fit_w, height - fit_h
    left, right = _cell_pad(pad_w // 2), _cell_pad(pad_w - pad_w // 2)
    top, bottom = _cell_pad(pad_h // 2), _cell_pad(pad_h - pad_h // 2)
    size = (width - left - right, height - top - bottom)
    if min(size) < 1:
        left, top, size = pad_w // 2, pad_h // 2, (max(1, fit_w), max(1, fit_h))
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (left, top))
    return np.asarray(canvas).copy()[None]


def area_resize(width: int, height: int, max_pixels: int, multiple: int = 16, *, allow_upscale=False) -> tuple[int, int]:
    """Fit the aspect ratio on the VAE grid. Only still image buckets may grow beyond their original area."""
    limit = max_pixels if allow_upscale else min(width * height, max_pixels)
    cells = limit // (multiple * multiple)
    if cells < 1:
        raise ValueError(f"source area {width * height} cannot fit one {multiple}x{multiple} cell")
    if width % multiple == height % multiple == 0 and width * height == limit:
        return width, height
    scale = math.sqrt(limit / (width * height))
    ideal_w, ideal_h = width * scale / multiple, height * scale / multiple
    if min(ideal_w, ideal_h) < 1:
        return (multiple, cells * multiple) if ideal_w < ideal_h else (cells * multiple, multiple)
    candidates = set()
    for w in {max(1, math.floor(ideal_w)), max(1, math.ceil(ideal_w))}:
        for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
            if w * h <= cells:
                candidates.add((w, h))
        if w <= cells:
            candidates.add((w, max(1, min(math.ceil(ideal_h), cells // w))))
    for h in {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}:
        if h <= cells:
            candidates.add((max(1, min(math.ceil(ideal_w), cells // h)), h))
    w, h = min(candidates, key=lambda s: (abs(math.log((s[0] / s[1]) / (width / height))), -s[0] * s[1]))
    return w * multiple, h * multiple


def prepare_reference_video(path, pixel_budget: int = REFERENCE_VIDEO_PIXELS) -> np.ndarray:
    """[T, H, W, 3] uint8 frames of a reference video: its first 30 s at ``REFERENCE_VIDEO_FPS`` from the start of the
    file, resized by :func:`area_resize`, the last frame repeated up to 4k + 1 frames."""
    width, height = area_resize(*video_size(path), min(pixel_budget, REFERENCE_VIDEO_PIXELS))
    command = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
        "-t", f"{MAX_REFERENCE_SECONDS:g}", "-i", str(path), "-map", "0:V:0", "-an", "-sn",
        "-vf", f"fps={REFERENCE_VIDEO_FPS}:start_time=0,scale={width}:{height}:flags=lanczos",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip
    stdout = media_process.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode complete frames of {path}")
    frames = np.frombuffer(stdout, dtype=np.uint8).reshape(-1, height, width, 3).copy()
    padding = (1 - len(frames)) % 4
    if padding:
        frames = np.concatenate((frames, np.repeat(frames[-1:], padding, axis=0)))
    return frames


def load_reference_audio(path, *, own_track: bool = False) -> np.ndarray:
    """[2, S] float32 stereo waveform at 44.1 kHz of the first 30 s of ``path``'s first audio stream, scaled down to at
    most -31 dB RMS. ``own_track``: ``path`` is a video and this its own track, padded with silence where it starts
    later than the frames do."""
    align = ["-af", "aresample=async=1:first_pts=0"] if own_track else []
    command = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-t", f"{MAX_REFERENCE_SECONDS:g}",
        "-i", str(path), "-map", "0:a:0", "-vn", *align, "-ac", "2", "-ar", "44100",
        "-acodec", "pcm_f32le", "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    stdout = media_process.run(command, capture_output=True, check=True).stdout
    if not stdout or len(stdout) % 8:
        raise ValueError(f"{path} has no decodable audio samples")
    waveform = np.frombuffer(stdout, dtype="<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(waveform).all():
        raise ValueError(f"{path} has nonfinite audio samples")
    rms = float(np.sqrt(np.mean(waveform**2)))
    if rms:
        waveform *= min(1.0, 10 ** (-31 / 20) / rms)
    return waveform


@dataclass(frozen=True)
class References:
    """Prompt order is images, videos, standalone audio. A soundtrack belongs to the video slot."""
    images: tuple = ()
    videos: tuple = ()
    audios: tuple = ()
    parents: tuple = ()

    def __bool__(self):
        return bool(self.images or self.videos or self.audios)

    def slots(self):
        """One numbering for the enhancer and the aliases accepted at generation."""
        first_video = len(self.images) + 1
        first_audio = first_video + len(self.videos)
        audio_slots = iter(range(first_audio, first_audio + len(self.parents)))
        return {"picture": range(1, first_video), "video": range(first_video, first_audio),
                "audio": [first_video + p if p >= 0 else next(audio_slots) for p in self.parents]}

    def prompt(self, text):
        """Translate H3's per-kind tags to MAGI-2's global numbering."""
        slots = self.slots()

        def replace(match):
            values = slots[match[1].lower()]
            index = int(match[2]) - 1
            if not 0 <= index < len(values):
                raise ValueError(f"{match[0]} has no matching MAGI-2 reference.")
            return f"ref_{values[index]}"

        return re.sub(r"<(Picture|Video|Audio)\s+(\d+)>", replace, text, flags=re.IGNORECASE)

    def validate(self):
        if len(self.images) > MAX_REFERENCE_IMAGES:
            raise ValueError(f"MAGI-2 supports up to {MAX_REFERENCE_IMAGES} reference images.")
        standalone = [path for path, parent in zip(self.audios, self.parents) if parent == -1]
        for kind, paths in (("Video", self.videos), ("Audio", standalone)):
            total = 0
            for index, path in enumerate(paths, 1):
                if not path:
                    raise ValueError(f"Please provide {kind} Reference {index}.")
                seconds = media_seconds(path)
                if seconds is None or not CLIP_SECONDS[0] - SECONDS_SLACK <= seconds <= CLIP_SECONDS[1] + SECONDS_SLACK:
                    raise ValueError(f"{kind} Reference {index} must be between 2 and 30 seconds long.")
                if kind == "Audio" and not video_has_audio(path):
                    raise ValueError(f"Audio Reference {index} has no audio stream.")
                if kind == "Video":
                    video_size(path)
                total += seconds
            if total > TOTAL_SECONDS + SECONDS_SLACK * len(paths):
                raise ValueError(f"{kind} references must total at most 60 seconds.")
        for parent in self.parents:
            if parent >= 0 and not video_has_audio(self.videos[parent]):
                raise ValueError(f"Reference Video {parent + 1} has no soundtrack. Choose another audio reference mode.")


def reference_inputs(settings, images):
    video = settings.get("video_prompt_type") or ""
    audio = settings.get("audio_prompt_type") or ""

    def selected(name, letters, mode):
        return tuple(settings.get(name + suffix) for suffix, letter in zip(("", "2", "3"), letters) if letter in mode)

    images = tuple(images or ()) if "I" in video else ()
    if "I" in video and not images:
        raise ValueError("Please provide a reference image.")
    videos = selected("video_guide", "V+*", video)
    if "K" in audio:
        if not videos:
            raise ValueError("Select a reference video to use its soundtrack.")
        return References(images, videos, videos, tuple(range(len(videos))))
    audios = selected("audio_guide", "ABD", audio)
    return References(images, videos, audios, (-1,) * len(audios))
