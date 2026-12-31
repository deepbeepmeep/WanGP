# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)

"""Spatial paging of immutable degree-zero Gaussian layers in ordinary binary PLY files.

Keep the panorama as a permanent backdrop. Each new view has one disk extent, addressed by
its capture position. The PLY comment directory lets the next job read extents in place.
"""
from collections import defaultdict
from dataclasses import dataclass
import io
import itertools
import json
import math
from pathlib import Path
import tempfile
import threading
import zipfile

import numpy as np
import torch

from .gaussian_shell import Backing, MAX_SCALE, MIN_SURFACE, SKY_SCALE, has_capture_helpers, sky_mask
from .gaussian_fit import FIELDS
from .splats import _header_text, _read_header, ply_to_splats, splat_file_stats, splats_to_ply

_DIRECTORY = "comment wangp_pages "
_STRIDE = 17 * 4


def _archive_header(path):
    """Read the PLY directory in place. The archive's stored payload has the same byte layout as the original file."""
    with path.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        entry = archive.getinfo("scene.ply")
        if entry.compress_type != zipfile.ZIP_STORED or entry.file_size != entry.compress_size or entry.flag_bits & 1:
            raise ValueError("Expected an uncompressed Gaussian scene")
        # ZipFile verifies the local file name and skips the variable-length header (including ZIP64 extras).
        with archive.open(entry) as src:
            offset = stream.tell()
            header = src.read(1 << 20)
            stream.seek(offset)
            if stream.read(len(header)) != header or offset + entry.file_size > path.stat().st_size:
                raise ValueError("Invalid world archive offset")
            return header, offset, entry.file_size


@dataclass(frozen=True)
class Page:
    position: tuple
    count: int
    path: Path
    offset: int
    revision: int = 0

    def rows(self):
        return np.memmap(self.path, mode="r", dtype="<f4", offset=self.offset, shape=(self.count, 17))

    def read(self):
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            body = stream.read(self.count * _STRIDE)
        if len(body) != self.count * _STRIDE:
            raise OSError("Truncated Gaussian world region")
        return body

    def copy_to(self, dst, checkpoint):
        remaining = self.count * _STRIDE
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while remaining:
                if checkpoint:
                    checkpoint()
                block = stream.read(min(remaining, 4 << 20))
                if not block:
                    raise OSError("Truncated Gaussian world region")
                dst.write(block)
                remaining -= len(block)


def _header(count, directory=None):
    properties = ("x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3")
    lines = ["ply", "format binary_little_endian 1.0", "comment sh_degree 0"]
    if directory:
        lines.append(_DIRECTORY + json.dumps(directory, separators=(",", ":"), allow_nan=False))
    lines += [f"element vertex {count}", *("property float " + k for k in properties.split()), "end_header"]
    return ("\n".join(lines) + "\n").encode()


def _open_index(path):
    archived = path.suffix.lower() == ".wgpworld"
    if archived:
        header, start, size = _archive_header(path)
    else:
        header, start, size = _read_header(path), 0, path.stat().st_size
    lines, offset = _header_text(header)
    directory = next((line[len(_DIRECTORY):] for line in lines if line.startswith(_DIRECTORY)), None)
    total = splat_file_stats(header)["gaussians"]
    expected = _header(total).decode().splitlines()
    standard = [line for line in lines if not line.startswith("comment ")] == [line for line in expected if not line.startswith("comment ")]
    if directory is None:
        if total > 6_000_000 or total <= 0:
            raise ValueError("Invalid or oversized base scene")
        # A standard input already has the desired on-disk representation. Use it without
        # another round trip through log scales, normalized rotations and opacity logits.
        if standard and size == offset + total * _STRIDE:
            return Page((0., 0., 0.), total, path, start + offset), []
        if archived:
            raise ValueError("Invalid Gaussian scene in world file")
        return None, []
    if size != offset + total * _STRIDE or total <= 0:
        raise ValueError("Invalid paged PLY size")
    if not standard:
        raise ValueError("Unexpected paged PLY layout")
    entries = json.loads(directory)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Invalid PLY page directory")
    pages = []
    remaining = total
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 4:
            raise ValueError("Invalid PLY page")
        count, *position = entry
        if type(count) is not int or count < 1 or count > 1_048_576 or not all(math.isfinite(x) for x in position):
            raise ValueError("Invalid PLY page bounds")
        remaining -= count
    if not 1 <= remaining <= 6_000_000:
        raise ValueError("Invalid PLY base size")
    offset += start
    root = Page((0., 0., 0.), remaining, path, offset)
    offset += remaining * _STRIDE
    for count, *position in entries:
        pages.append(Page(tuple(position), count, path, offset))
        offset += count * _STRIDE
    return root, pages


class SplatWorld:
    """One writer on the generation thread. HTTP readers only inspect published immutable extents."""
    def __init__(self, path, *, max_pages=16, budget=1_048_576, cache_dir=None):
        self.path = Path(path)
        self.root, self.pages = _open_index(self.path)
        self.max_pages, self.budget = max_pages, budget
        self.lock = threading.RLock()
        self.index = defaultdict(list)
        self.resident = {}
        self.loads = self.evictions = self.peak = 0
        self.cache_dir = cache_dir
        self.base = None
        self.backing = None
        self.sky = None
        self.sky_radius = None
        # Preserve the viewer defaults for ordinary PLY imports, whose opacity
        # has no connection to the radial helpers used by spherical captures.
        self.min_surface, self.max_scale = .45, .004
        self.display_cache = {}

    def __enter__(self):
        self.temp = tempfile.TemporaryDirectory(prefix="wangp-world-", dir=self.cache_dir)
        return self

    def __exit__(self, *exc):
        self.resident.clear()
        self.display_cache.clear()
        self.temp.cleanup()

    def base_source(self):
        if self.root is None or self.root.offset + self.root.count * _STRIDE == self.path.stat().st_size:
            return self.path
        return _header(self.root.count) + self.root.read()

    @property
    def surface_logit(self):
        return math.log(self.min_surface / (1 - self.min_surface))

    def write_base(self, dst):
        """A viewer loads the backdrop once, even if the world contains many more regions."""
        if self.backing is not None:
            rows = self.root.rows()
            keep = rows[:, 9] >= self.surface_logit
            dst.write(_header(int(keep.sum())))
            # Boolean indexing makes a private chunk. Never alter the mapped
            # archive or hold a second whole panorama while staging the PLY.
            for start in range(0, len(rows), 131072):
                part = slice(start, start + 131072)
                data = rows[part][keep[part]]
                xyz = data[:, :3]
                radius = np.sqrt(np.einsum("ij,ij->i", xyz, xyz)).clip(min=.001)
                cap = radius * self.max_scale
                np.minimum(data[:, 10:13], np.log(cap[:, None]), out=data[:, 10:13])
                if self.sky_radius:
                    sky = self.sky[part][keep[part]]
                    xyz[sky] *= (self.sky_radius / radius[sky])[:, None]
                    data[sky, 10:13] = math.log(self.sky_radius * SKY_SCALE)
                dst.write(memoryview(data))
            return
        dst.write(_header(self.root.count))
        self.root.copy_to(dst, None)

    def prepare_backing(self, panorama=None, checkpoint=None):
        # A spherical background needs dense coverage. Leave tiny/sparse PLYs alone.
        n = self.root.count if self.root else len(self.base["means"])
        if n < 8192:
            return
        if self.root and self.backing is None:
            rows = self.root.rows()
            if has_capture_helpers(rows):
                self.min_surface, self.max_scale = MIN_SURFACE, MAX_SCALE
                if hasattr(self, "radius"):
                    self.sky = sky_mask(rows)
                    if self.sky is not None:
                        self.sky_radius = 80 * self.radius
        if self.base is not None:
            radius = self.base["means"].norm(dim=1, keepdim=True).clamp_min(.001)
            self.base["scales"] = self.base["scales"].minimum(radius * self.max_scale)
            opacity = self.base["opacities"]
            self.base["opacities"] = opacity.masked_fill(opacity < self.min_surface, 0)
            if self.sky_radius:
                # Depth completion can place sky in front of trees as the eye moves.
                # Keep the direction, but give it negligible parallax in both renderers.
                sky = torch.as_tensor(self.sky, device=opacity.device)
                self.base["means"] = torch.where(sky[:, None], self.base["means"] * (self.sky_radius / radius),
                                                 self.base["means"])
                self.base["scales"].masked_fill_(sky[:, None], self.sky_radius * SKY_SCALE)
                self.base["sky_radius"] = self.sky_radius
        if self.backing is None:
            self.backing = Backing.load(self, panorama, checkpoint)

    def shell(self, ids):
        with self.lock:
            layer = self.backing
            layer.update(tuple(self.pages[i] for i in ids))
            return layer.revision, layer.visible

    def shell_payload(self, visible):
        rows = self.backing.rows[visible]
        return _header(len(rows)) + rows.tobytes()

    def bind(self, base, distance):
        radius = 1.6 * distance
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Invalid world scale")
        with self.lock:
            self.base = base
            if radius == getattr(self, "radius", None):
                return
            self.radius = radius
            self.index.clear()
            for i, page in enumerate(self.pages):
                self.index[self._cell(page.position)].append(i)

    def _cell(self, position):
        return tuple(math.floor(x / self.radius) for x in position)

    def nearby(self, position, *, before=None):
        """Prioritize the closest capture points. Recent pages win ties. Keep blend order stable."""
        candidates = []
        with self.lock:
            origin = self._cell(position)
            for delta in itertools.product((-1, 0, 1), repeat=3):
                cell = tuple(a + b for a, b in zip(origin, delta))
                for i in self.index.get(cell, ()):
                    if before is not None and i >= before:
                        continue
                    d = math.dist(position, self.pages[i].position)
                    if d <= self.radius:
                        candidates.append((d, -i))
            chosen = []
            remaining = self.budget
            for _, neg in sorted(candidates):
                count = self.pages[-neg].count
                if count <= remaining:
                    chosen.append(-neg)
                    remaining -= count
                if len(chosen) == self.max_pages:
                    break
        return sorted(chosen)

    def _store(self, idx, position, layer, revision):
        count = len(layer["means"])
        if not 0 < count <= self.budget or not all(math.isfinite(x) for x in position):
            raise ValueError("Invalid Gaussian region")
        data = splats_to_ply(*(layer[k] for k in FIELDS))
        _, offset = _header_text(data)
        path = Path(self.temp.name) / f"{idx}-{revision}.bin"
        with path.open("xb") as stream:
            stream.write(memoryview(data)[offset:])
        return Page(tuple(position), count, path, 0, revision)

    def append(self, position, layer):
        idx = len(self.pages)
        page = self._store(idx, position, layer, 0)
        with self.lock:
            self.pages.append(page)
            self.index[self._cell(position)].append(idx)
        return idx

    def replace(self, idx, layer):
        """Publish a complete new version at the same location. Only this session's files can be retired."""
        old = self.pages[idx]
        page = self._store(idx, old.position, layer, old.revision + 1)
        with self.lock:
            self.pages[idx] = page
            self.resident.pop(idx, None)
            if old.path.parent == Path(self.temp.name):
                try:
                    old.path.unlink(missing_ok=True)
                except PermissionError:
                    pass  # Windows may keep the file open until session cleanup.

    def payload(self, idx):
        with self.lock:
            page = self.pages[idx]
            return _header(page.count) + page.read()

    def scene(self, position, checkpoint=None, *, before=None, display=False):
        # A second pass must see the gaps as they were before its own provisional layer.
        ids = self.nearby(position, before=before)
        for i in set(self.resident).difference(ids):
            del self.resident[i]
            self.evictions += 1
        extra = []
        if display and self.backing is not None:
            revision, visible = self.shell(ids)
            if self.display_cache.get("revision") != revision:
                self.display_cache["shell"] = (ply_to_splats(self.shell_payload(visible), device=self.base["means"].device)
                                               if visible.any() else None)
                self.display_cache["revision"] = revision
            if self.display_cache["shell"] is not None:
                extra.append(self.display_cache["shell"])
        if not ids and not extra:
            return self.base
        for i in ids:
            if i not in self.resident:
                if checkpoint:
                    checkpoint()
                page = ply_to_splats(self.payload(i), device=self.base["means"].device)
                if not all(torch.isfinite(page[k]).all() for k in FIELDS):
                    raise ValueError("Non-finite Gaussian region")
                self.resident[i] = page
                self.loads += 1
        self.peak = max(self.peak, sum(self.pages[i].count for i in ids))
        layers = [self.base, *extra] + [self.resident[i] for i in ids]
        return {**{k: torch.cat([layer[k] for layer in layers]) for k in FIELDS}, "sh_rest": None, "sh_degree": 0,
                "sky_radius": self.sky_radius}

    def export(self, checkpoint=None):
        # The gallery contract needs one bytes object. Never materialize the complete scene on the GPU.
        dst = io.BytesIO()
        self.write(dst, checkpoint)
        return dst.getvalue()

    def write(self, dst, checkpoint=None):
        """Stream the scene directly into a PLY or a stored world archive member."""
        n = len(self.base["means"])
        directory = [[p.count, *p.position] for p in self.pages]
        dst.write(_header(n + sum(p.count for p in self.pages), directory))
        if self.root:
            self.root.copy_to(dst, checkpoint)
        else:
            for first in range(0, n, 262144):
                if checkpoint:
                    checkpoint()
                chunk = splats_to_ply(*(self.base[k][first:first+262144] for k in FIELDS))
                dst.write(memoryview(chunk)[_header_text(chunk)[1]:])
        for page in self.pages:
            page.copy_to(dst, checkpoint)
