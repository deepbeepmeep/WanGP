# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

from collections.abc import Callable, Iterator
import json
import os
from pathlib import Path
import re
import stat

import gradio as gr
from tqdm import tqdm

from shared.utils.file_moves import move_file_if_absent
from . import constants


IMAGE_CODEC_EXTENSIONS = {
    "jpeg_95": ".jpg",
    "jpeg_85": ".jpg",
    "jpeg_70": ".jpg",
    "jpeg_50": ".jpg",
    "png": ".png",
    "webp_95": ".webp",
    "webp_85": ".webp",
    "webp_70": ".webp",
    "webp_50": ".webp",
    "webp_lossless": ".webp",
}


def choose_resolution(budget_label: str) -> str:
    resolutions = {"256p": "448x256", "320p": "576x320", "384p": "672x384", "480p": "832x480", "540p": "960x544", "720p": "1280x720", "900p": "1600x896", "1080p": "1920x1088", "1440p": "2560x1440", "2160p": "3840x2176"}
    try:
        return resolutions[str(budget_label)]
    except KeyError as exc:
        raise gr.Error(f"Unsupported Output Resolution: {budget_label}") from exc


def format_time_token(seconds: float | None) -> str:
    if seconds in (None, ""):
        return "end"
    total_centiseconds = max(0, int(round(float(seconds) * 100.0)))
    total_seconds, centiseconds = divmod(total_centiseconds, 100)
    minutes, seconds_only = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    seconds_text = f"{seconds_only:02d}" if centiseconds <= 0 else f"{seconds_only:02d}.{centiseconds:02d}"
    if hours > 0:
        return f"{hours:02d}h{minutes:02d}m{seconds_text}s"
    return f"{minutes:02d}m{seconds_text}s"


def get_process_filename_token(process_name: str) -> str:
    words = str(process_name or "").strip().split()
    if len(words) == 0:
        return "process"
    token = "".join(char for char in words[0].lower() if char.isalnum() or char in {"-", "_"})
    return token or "process"


def _supported_suffix(preferred_suffix: str, default_container: str) -> str:
    preferred_container = str(preferred_suffix or "").strip().lower().lstrip(".")
    if preferred_container in constants.SUPPORTED_OUTPUT_CONTAINERS:
        return f".{preferred_container}"
    fallback_container = str(default_container or "mp4").strip().lower() or "mp4"
    return f".{fallback_container}" if fallback_container in constants.SUPPORTED_OUTPUT_CONTAINERS else ".mp4"


def image_output_extension(image_output_codec: str | None) -> str:
    return IMAGE_CODEC_EXTENSIONS.get(str(image_output_codec or "jpeg_95").strip().lower(), ".jpg")


def build_auto_output_path(source_path: str, process_name: str, ratio_text: str, output_resolution: str, start_seconds: float | None, end_seconds: float | None, output_dir: str | None = None, *, has_outpaint: bool = False, default_container: str = "mp4") -> str:
    source = Path(source_path)
    process_token = get_process_filename_token(process_name)
    resolution_suffix = str(output_resolution or "").strip() or "res"
    start_suffix = format_time_token(start_seconds)
    end_suffix = format_time_token(end_seconds)
    target_dir = source.parent if not output_dir else Path(output_dir)
    output_suffix = _supported_suffix(source.suffix, default_container)
    name_parts = [source.stem, process_token]
    if has_outpaint:
        name_parts.append(str(ratio_text or "").replace(":", "x") or "ratio")
    name_parts.extend([resolution_suffix, start_suffix, end_suffix])
    return str(target_dir / f"{'_'.join(name_parts)}{output_suffix}")


def build_auto_image_output_path(source_path: str, process_name: str, output_dir: str | None = None, *, default_extension: str = ".jpg") -> str:
    source = Path(source_path)
    process_token = get_process_filename_token(process_name)
    target_dir = source.parent if not output_dir else Path(output_dir)
    suffix = default_extension if str(default_extension or "").startswith(".") else f".{default_extension or 'jpg'}"
    return str(target_dir / f"{source.stem}_{process_token}{suffix}")


def make_output_variant(output: Path, *, notify: Callable[[str], None] | None = None) -> str:
    for index in range(2, 10000):
        candidate = output.with_name(f"{output.stem}_{index}{output.suffix}")
        if not candidate.exists():
            if notify is not None:
                notify(f"Output file already exists. Using {candidate}")
            return str(candidate)
    raise gr.Error(f"Unable to find a free output filename for {output}")


def promote_output_file(source_path: str, output_path: str, *, notify: Callable[[str], None] | None = None) -> str:
    source = Path(source_path).resolve()
    output = Path(output_path).resolve()
    if source == output:
        return str(output)
    for index in range(1, 10000):
        candidate = output if index == 1 else output.with_name(f"{output.stem}_{index}{output.suffix}")
        try:
            handle = os.open(str(candidate), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            os.close(handle)
            os.replace(source, candidate)
        except BaseException:
            try:
                if candidate.is_file() and candidate.stat().st_size == 0:
                    candidate.unlink()
            except OSError:
                pass
            raise
        if candidate != output and notify is not None:
            notify(f"Output file became unavailable while processing. Using {candidate}")
        return str(candidate)
    raise gr.Error(f"Unable to find a free output filename for {output}")


def _continuation_marker(segment: Path) -> Path:
    return segment.with_name(segment.name + ".mediaflow-continue")


def _continuation_record(output_path, segment: Path, info) -> bytes:
    # A leftover marker must never claim a replacement video at the same path.
    return json.dumps({
        "base": os.path.normcase(os.path.realpath(output_path)), "segment": segment.name,
        "device": info.st_dev, "inode": info.st_ino, "size": info.st_size, "mtime_ns": info.st_mtime_ns,
    }).encode("utf-8")


def owns_continuation(output_path: str, segment_path: str) -> bool:
    segment = Path(segment_path)
    marker = _continuation_marker(segment)
    try:
        if not stat.S_ISREG(marker.lstat().st_mode):
            return False
        info = segment.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            return False
        expected = _continuation_record(output_path, segment, info)
        with marker.open("rb") as reader:
            return reader.read(len(expected) + 1) == expected
    except OSError:
        return False


def _owned_continuations(output: Path) -> Iterator[tuple[int, Path]]:
    pattern = re.compile(re.escape(output.stem) + r"_continue(?:_([0-9]{1,4}))?" + re.escape(output.suffix))
    for child in output.parent.iterdir():
        match = pattern.fullmatch(child.name)
        if match and owns_continuation(str(output), str(child)):
            yield int(match[1] or 1), child


def list_continuation_output_paths(output_path: str) -> list[str]:
    return [str(path) for _, path in sorted(_owned_continuations(Path(output_path)))]


def _available_continuations(output_path: str) -> Iterator[Path]:
    output = Path(output_path)
    last = max((index for index, _ in _owned_continuations(output)), default=0)
    for index in range(last + 1, 10000):
        suffix = "" if index == 1 else f"_{index}"
        variant = output.with_name(f"{output.stem}_continue{suffix}{output.suffix}")
        if not os.path.lexists(variant) and not os.path.lexists(_continuation_marker(variant)):
            yield variant
    raise gr.Error(f"Unable to find a free continuation filename for {output}")


def make_continuation_output_path(output_path: str) -> str:
    return str(next(_available_continuations(output_path)))


def promote_continuation(source_path: str, output_path: str) -> str:
    """Claim the actual segment only when the muxer has finished writing its working file."""
    source = Path(source_path)
    info = source.lstat()
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise gr.Error(f"Invalid continuation output: {source}")
    for segment in _available_continuations(output_path):
        marker = _continuation_marker(segment)
        try:
            writer = marker.open("xb")
        except FileExistsError:
            continue
        moved = False
        try:
            with writer:
                writer.write(_continuation_record(output_path, segment, info))
            moved = move_file_if_absent(source, segment)
            if moved:
                return str(segment)
        finally:
            if not moved:
                marker.unlink(missing_ok=True)


def remove_continuation(output_path: str, segment_path: str) -> bool:
    if not owns_continuation(output_path, segment_path):
        return False
    os.remove(segment_path)
    marker = _continuation_marker(Path(segment_path))
    try:
        marker.unlink(missing_ok=True)
    except OSError as exc:
        tqdm.write(f"[MediaFlow] Unable to remove continuation marker {marker}: {exc}")
    return True


def build_requested_output_path(source_path: str, output_path: str, process_name: str, ratio_text: str, output_resolution: str, start_seconds: float | None, end_seconds: float | None, *, has_outpaint: bool = False, default_container: str = "mp4") -> Path:
    output_text = str(output_path or "").strip()
    if len(output_text) == 0:
        output = Path(build_auto_output_path(source_path, process_name, ratio_text, output_resolution, start_seconds, end_seconds, has_outpaint=has_outpaint, default_container=default_container))
    elif output_text.endswith(("\\", "/")) or Path(output_text).is_dir():
        output = Path(build_auto_output_path(source_path, process_name, ratio_text, output_resolution, start_seconds, end_seconds, output_dir=output_text, has_outpaint=has_outpaint, default_container=default_container))
    else:
        output = Path(output_text)
    if not output.suffix:
        output = output.with_suffix(_supported_suffix("", default_container))
    elif output.suffix.lstrip(".").lower() not in constants.SUPPORTED_OUTPUT_CONTAINERS:
        supported_text = ", ".join(f".{container}" for container in sorted(constants.SUPPORTED_OUTPUT_CONTAINERS))
        raise gr.Error(f"Output File must use one of these container extensions: {supported_text}.")
    return output


def build_requested_image_output_path(source_path: str, output_path: str, process_name: str, *, default_extension: str = ".jpg") -> Path:
    output_text = str(output_path or "").strip()
    if len(output_text) == 0:
        output = Path(build_auto_image_output_path(source_path, process_name, default_extension=default_extension))
    elif output_text.endswith(("\\", "/")) or Path(output_text).is_dir():
        output = Path(build_auto_image_output_path(source_path, process_name, output_dir=output_text, default_extension=default_extension))
    else:
        output = Path(output_text)
    suffix = default_extension if str(default_extension or "").startswith(".") else f".{default_extension or 'jpg'}"
    return output.with_suffix(suffix)


def resolve_output_path(source_path: str, output_path: str, process_name: str, ratio_text: str, output_resolution: str, start_seconds: float | None, end_seconds: float | None, continue_enabled: bool, *, has_outpaint: bool = False, default_container: str = "mp4", notify: Callable[[str], None] | None = None) -> tuple[str, bool]:
    output = build_requested_output_path(source_path, output_path, process_name, ratio_text, output_resolution, start_seconds, end_seconds, has_outpaint=has_outpaint, default_container=default_container)
    if continue_enabled:
        return str(output), output.exists()
    if output.exists():
        return make_output_variant(output, notify=notify), False
    return str(output), False


def resolve_image_output_path(source_path: str, output_path: str, process_name: str, *, default_extension: str = ".jpg", notify: Callable[[str], None] | None = None) -> str:
    output = build_requested_image_output_path(source_path, output_path, process_name, default_extension=default_extension)
    if output.exists():
        return make_output_variant(output, notify=notify)
    return str(output)
