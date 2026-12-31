# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Temporary background samples for a spherical Gaussian capture, in glTF coordinates.

The far side of a depth edge supplies its colour and distance. These samples
are never observations for depth recovery, training, or the coverage test.
"""
import io
import math
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch

from . import gaussians
from .splats import SH_C0, _header_text, splats_to_ply

HEIGHT = 384
LIMIT = 32768
# At grazing angles a ground texel can span five radial footprints. Clamping
# these thin, tangential disks to a single footprint cuts the ground into rows.
MAX_SCALE = .020
# The source surfel builder encodes depth jumps in the opacity. At steep
# jumps it stretches a needle between foreground and background. Treat those
# as backing, not measured surfaces. Keep sloping ground and water intact.
MIN_SURFACE = .64
# Mundus writes these two opacity markers into the original panorama only.
# Inpainted pages can contain the same alpha and are never classified by it.
SKY_ALPHA = .95
HELPER_ALPHA = .2
SKY_LOGIT = math.log(SKY_ALPHA / (1 - SKY_ALPHA))
SKY_SCALE = .0025


def shell_sources(depth, backend=None):
    if (backend or gaussians.backend_for(depth.device)) == "triton":
        from .gaussian_triton import shell_sources as fused
        return fused(depth)
    h, w = depth.shape
    index = torch.arange(h*w, dtype=torch.int32, device=depth.device).reshape(h, w)
    result = torch.full_like(index, -1)
    best = torch.full_like(depth, float("inf"))
    threshold = depth * 1.15
    for step in (2, 5, 8):
        for axis in (1, 0):
            for shift in (step, -step):
                d = depth.roll(shift, axis)
                if axis == 0:
                    if shift > 0:
                        d[:shift] = 0
                    else:
                        d[shift:] = 0
                take = (depth > 0) & (d > threshold) & (d < best)
                result = torch.where(take, index.roll(shift, axis), result)
                best = torch.where(take, d, best)
    return result.flatten()


def project(points, height):
    x, y, z = points.unbind(-1)
    r = points.norm(dim=-1).clamp_min(.001)
    col = ((torch.atan2(x, -z) / math.pi + 1) * height).long() % (2 * height)
    row = (torch.acos((y / r).clamp(-1, 1)) * (height / math.pi)).long().clamp_max(height - 1)
    return row * (2 * height) + col, r


def build(points, opaque, dc, checkpoint=None):
    # Rasterize once. Resolve ties by source order, including at the panorama seam.
    h, w = HEIGHT, 2 * HEIGHT
    depth = points.new_full((h*w,), float("inf"))
    owner = torch.full((h*w,), len(points), device=points.device, dtype=torch.long)
    for start in range(0, len(points), 262144):
        if checkpoint:
            checkpoint()
        part = slice(start, start + 262144)
        idx, radius = project(points[part], h)
        radius.masked_fill_(~opaque[part], float("inf"))
        previous = depth.clone()
        depth.scatter_reduce_(0, idx, radius, "amin")
        owner.masked_fill_(depth < previous, len(points))
        ids = torch.arange(start, start + len(idx), device=points.device)
        owner.scatter_reduce_(0, idx, torch.where(radius == depth[idx], ids, len(points)), "amin")
    valid = depth.isfinite()
    depth.masked_fill_(~valid, 0.)
    source = shell_sources(depth.view(h, w))
    target = (source >= 0).nonzero().flatten()
    if not len(target):
        return b"", owner.view(h, w), valid.view(h, w)
    if len(target) > LIMIT:
        target = target[torch.arange(LIMIT, device=points.device) * len(target) // LIMIT]
    source = source[target].long()
    yaw = ((target % w).float() + .5) * (math.pi / h) - math.pi
    pitch = ((target // w).float() + .5) * (math.pi / h)
    dirs = torch.stack((yaw.sin()*pitch.sin(), pitch.cos(), -yaw.cos()*pitch.sin()), dim=1)
    r = depth[source, None]
    scales = (.92 * math.pi / h * r).expand(-1, 3)
    rotation = points.new_zeros((len(r), 4))
    rotation[:, 0] = 1.
    color = dc[owner[source]]
    ply = splats_to_ply(dirs * r, scales, rotation, r.new_full((len(r),), .4), color * .9 - .05 / SH_C0)
    return ply[_header_text(ply)[1]:], owner.view(h, w), valid.view(h, w)


def fallback_image(dc, owner, valid):
    # Old worlds have no original image. Fill empty bins by nearest supported colour.
    pixels = ((dc[owner.clamp_max(len(dc)-1)] * SH_C0 + .5).clamp(0, 1)*255).byte().cpu().numpy()
    missing = (~valid).cpu().numpy().astype(np.uint8)
    if missing.any() and not missing.all():
        _, labels = cv2.distanceTransformWithLabels(missing, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        pixels = pixels[missing == 0][labels - 1]
    return Image.fromarray(pixels)


def _bins(points, eye, h=256):
    x, y, z = (points - eye).T
    col = ((np.arctan2(x, -z) / np.pi + 1) * h).astype(np.int32) % (2*h)
    row = ((.5 - np.arctan2(y, np.hypot(x, z)) / np.pi) * h).astype(np.int32).clip(0, h-1)
    return row, col


def has_capture_helpers(rows):
    # Legacy captures end in a block of translucent depth-edge helpers.
    # Don't interpret ordinary .95 opacity in an arbitrary PLY as sky.
    return (np.abs(rows[-32:, 9] - math.log(HELPER_ALPHA / (1 - HELPER_ALPHA))) < 1e-5).all()


def sky_mask(rows):
    """Find sky in the source capture, including colour-matched edge samples."""
    sky = np.abs(rows[:, 9] - SKY_LOGIT) < 1e-5
    if not sky.any():
        return None
    # The depth mask and RGB are sampled differently at silhouette edges.
    # A thin band of sky left on a nearby object grows as the camera passes.
    # Compare against a local sky colour in angular bins, wrapping longitude.
    h, w = HEIGHT, 2 * HEIGHT
    xyz = rows[:, :3]
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid world geometry")
    y, x = _bins(xyz, 0., h)
    idx = y[sky] * w + x[sky]

    def totals(values=None):
        counts = np.bincount(idx, weights=values, minlength=h*w).reshape(h, w).astype(np.float32)
        padded = np.pad(counts, ((0, 0), (3, 3)), mode="wrap")
        return cv2.boxFilter(padded, -1, (7, 7), normalize=False)[:, 3:-3]

    support = totals()
    near = (~sky & (rows[:, 9] > 0) & (support[y, x] >= 8)).nonzero()[0]
    similar = np.ones(len(near), bool)
    for channel in range(6, 9):
        mean = totals(rows[sky, channel]) / support.clip(min=1)
        similar &= np.abs(rows[near, channel] - mean[y[near], x[near]]) < .12 / SH_C0
    sky[near[similar]] = True
    return sky


class Backing:
    """Immutable assets plus a small, revision-aware mask for each resident page."""
    def __init__(self, shell, jpeg):
        self.rows = np.frombuffer(shell, '<f4').reshape(-1, 17)
        if len(self.rows) > LIMIT or not np.isfinite(self.rows).all():
            raise ValueError("Invalid backing geometry")
        self.jpeg = jpeg
        self.hidden = {}
        self.current = ()
        self.visible = np.ones(len(self.rows), bool)
        self.revision = 0

    @classmethod
    def load(cls, world, panorama=None, checkpoint=None):
        if world.path.suffix.lower() == ".wgpworld":
            with zipfile.ZipFile(world.path) as archive:
                if {"shell.bin", "panorama.jpg"} <= set(archive.namelist()):
                    if archive.getinfo("shell.bin").file_size > LIMIT*68 or archive.getinfo("panorama.jpg").file_size > 8 << 20:
                        raise ValueError("Oversized world background")
                    jpeg = archive.read("panorama.jpg")
                    with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as sky:
                        if sky.width != sky.height * 2 or sky.width > 2048:
                            raise ValueError("Invalid world panorama")
                    return cls(archive.read("shell.bin"), jpeg)
        if world.base is None:
            rows = world.root.rows()
            for start in range(0, len(rows), 131072):
                if not np.isfinite(rows[start:start+131072]).all():
                    raise ValueError("Invalid world geometry")
            points = torch.from_numpy(np.ascontiguousarray(rows[:, :3]))
            if world.sky_radius:
                sky = torch.from_numpy(world.sky)
                points[sky] = torch.nn.functional.normalize(points[sky], dim=1) * world.sky_radius
            dc = torch.from_numpy(np.ascontiguousarray(rows[:, 6:9]))
            opaque = torch.from_numpy((rows[:, 9] >= world.surface_logit) & (rows[:, 9] > 0))
        else:
            points = world.base["means"]
            dc = world.base["sh_dc"]
            opaque = world.base["opacities"] > .5
        shell, owner, valid = build(points, opaque, dc, checkpoint)
        if panorama is None:
            panorama = fallback_image(dc, owner, valid)
        image = panorama.convert("RGB")
        image.thumbnail((2048, 1024), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, "JPEG", quality=91)
        return cls(shell, output.getvalue())

    def update(self, pages):
        # Reproject from each capture eye, not the current camera or panorama
        # origin. Reveal backing again on eviction and recompute after refinement.
        if self.current == pages:
            return
        masks = {}
        visible = np.ones(len(self.rows), bool)
        for page in pages:
            if page in self.hidden:
                mask = self.hidden[page]
            else:
                eye = np.asarray(page.position, np.float32)
                points = np.frombuffer(page.read(), '<f4').reshape(-1, 17)[:, :3]
                coverage = np.zeros((256, 512), np.uint8)
                coverage[_bins(points, eye)] = 1
                padded = np.pad(coverage, ((0, 0), (1, 1)), mode="wrap")
                mask = cv2.dilate(padded, np.ones((3, 3), np.uint8))[:, 1:-1][_bins(self.rows[:, :3], eye)].astype(bool)
            masks[page] = mask
            visible &= ~mask
        self.current, self.hidden = pages, masks
        if not np.array_equal(self.visible, visible):
            self.visible = visible
            self.revision += 1
