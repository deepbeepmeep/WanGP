# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Gallery metadata loaded on access, without changing existing list consumers."""
import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from threading import RLock


def has_wangp_settings(value):
    return isinstance(value, dict) and isinstance(value.get("type"), str) and "WanGP" in value["type"]


def read_media_settings(path, kind):
    """Prefer embedded settings, then try the JSON file written by record_file_metadata."""
    if kind == "image":
        from .audio_video import read_image_metadata as read
    elif kind == "video":
        from .video_metadata import read_metadata_from_video as read
    elif kind == "audio":
        from .audio_metadata import read_audio_metadata as read
    elif kind == "3d":
        from .mesh_outputs import read_mesh_metadata as read
    elif kind == "world":
        from .world_outputs import read_world_metadata as read
    elif kind == "app":
        from .app_outputs import read_app_metadata as read
    else:
        return None

    try:
        embedded = read(path)
    except Exception:
        # A damaged or unsupported container can still have a valid settings file.
        embedded = None
    if has_wangp_settings(embedded):
        return embedded
    try:
        with Path(path).with_suffix(".json").open(encoding="utf-8-sig") as reader:
            sidecar = json.load(reader)
    except (OSError, ValueError):
        return embedded
    if has_wangp_settings(sidecar) and Path(path).is_file():
        return {**embedded, **sidecar} if kind == "app" and isinstance(embedded, dict) else sidecar
    return embedded


def media_settings_stamp(path):
    media = Path(path)
    stat = media.stat()
    try:
        sidecar = media.with_suffix(".json").stat()
    except OSError:
        sidecar_stamp = None
    else:
        sidecar_stamp = (sidecar.st_mtime_ns, sidecar.st_size, sidecar.st_ctime_ns)
    return stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, sidecar_stamp


class _Pending:
    def __init__(self, path, read):
        self.path, self.read = path, read


class MediaSettings(list):
    def __init__(self, paths=(), read=None):
        super().__init__(_Pending(path, read) for path in paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        value = super().__getitem__(index)
        if isinstance(value, _Pending):
            try:
                value = value.read(value.path)
            except OSError:
                # The media may disappear between gallery filtering and this lazy read.
                return {}
            self[index] = value
        return value

    def __iter__(self):
        return (self[index] for index in range(len(self)))

    def map_loaded(self, transform):
        """A copy with transform applied to the entries already read; the others stay unread."""
        copy = MediaSettings()
        list.extend(copy, (item if isinstance(item, _Pending) else transform(item) for item in list.__iter__(self)))
        return copy


def peek_settings(settings, index):
    """Inspect already available metadata; identity/catalog scans never probe files."""
    value = list.__getitem__(settings, index)
    return None if isinstance(value, _Pending) else value


class MediaSettingsCache:
    def __init__(self, read):
        self.lock = RLock()
        self.cached = lru_cache(maxsize=1024)(lambda path, stamp: read(path))

    def __call__(self, path):
        stamp = media_settings_stamp(path)
        with self.lock:
            return deepcopy(self.cached(path, stamp))
