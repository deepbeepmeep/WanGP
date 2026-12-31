# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)

"""Differentiable 3DGS rendering in WanGP world coordinates. Discrete visibility is held fixed for backward."""
from dataclasses import dataclass
from importlib.util import find_spec

import torch
from torch.nn import functional as F

from .render import _quaternion_matrices, splat_colors


@dataclass
class Render:
    # Front-to-back premultiplied RGB, camera depth and opacity, channels first.
    layers: torch.Tensor
    visible: torch.Tensor
    backend: str

    @property
    def alpha(self):
        return self.layers[4]

    @property
    def rgb(self):
        return (self.layers[:3] / self.alpha.clamp_min(1e-8)).clamp(0, 1)

    @property
    def depth(self):
        return self.layers[3] / self.alpha.clamp_min(1e-8)


def backend_for(device):
    if device.type == "cuda" and find_spec("triton") is not None:
        from shared.kernels import dispatch, kernel_policy
        eligible = dispatch.device_supported(device, torch.float32) and kernel_policy.allow_approximate()
        if dispatch.choose("Gaussian rasterization", owned_triton=eligible):
            return "triton"
    return "torch"


def _project(scene, center, rotation, width, height, focal, max_radius, minimum):
    # Right / up / back camera axes, centres at integer pixel coordinates.
    delta = scene["means"] - center
    xyz = delta @ rotation
    z = -xyz[:, 2]
    selected = (z > .005) & (scene["opacities"] > minimum)
    selected &= xyz[:, 0].abs() < (.5 * width + max_radius) / focal * z
    selected &= xyz[:, 1].abs() < (.5 * height + max_radius) / focal * z
    ids = selected.nonzero().flatten()
    ids = ids[z[ids].argsort(stable=True)]
    z = z[ids]
    x, y = (xyz[ids, :2] / z[:, None]).unbind(1)
    cx, cy = x * focal + (width - 1) / 2, -y * focal + (height - 1) / 2
    axes = rotation.T @ _quaternion_matrices(scene["rotations"][ids])
    axes = axes * scene["scales"][ids, None, :]
    dx = (axes[:, 0] + x[:, None] * axes[:, 2]) * (focal / z)[:, None]
    dy = (axes[:, 1] + y[:, None] * axes[:, 2]) * (-focal / z)[:, None]
    a, b, c = dx.square().sum(1) + .3, (dx * dy).sum(1), dy.square().sum(1) + .3
    det = (a * c - b.square()).clamp_min(1e-8)
    with torch.no_grad():
        eigen = (a + c) * .5 + (((a - c) * .5).square() + b.square()).sqrt()
        radius = (3 * eigen.sqrt()).ceil().clamp_(1, max_radius)
    colors = {"sh_dc": scene["sh_dc"][ids], "sh_rest": None}
    if scene.get("sh_rest") is not None:
        colors["sh_rest"] = scene["sh_rest"][ids]
    rgb = splat_colors(colors, F.normalize(delta[ids], dim=1))
    records = torch.stack((cx, cy, c / det, -b / det, a / det, scene["opacities"][ids],
                           *rgb.unbind(1), z, radius), 1)
    return records, ids


@torch.no_grad()
def _tiles(records, width, height, radius=None):
    cols, rows = (width + 7) // 8, (height + 7) // 8
    center = records[:, :2].round().int()
    r = records[:, 10:11].int()
    lo = (center - r).clamp_min(0) // 8
    hi = center + r
    hi[:, 0].clamp_max_(width - 1)
    hi[:, 1].clamp_max_(height - 1)
    hi = hi // 8
    if radius is not None and radius <= 8:
        # At most nine intersecting 8x8 tiles for the usual six-pixel footprint.
        offsets = torch.arange(1 + (2 * radius + 7) // 8, device=records.device, dtype=torch.int32)
        x = lo[:, 0, None] + offsets
        y = lo[:, 1, None] + offsets
        keep = (x <= hi[:, 0, None])[:, None, :] & (y <= hi[:, 1, None])[:, :, None]
        splat, iy, ix = keep.nonzero(as_tuple=True)
        tile = y[splat, iy] * cols + x[splat, ix]
    else:
        # For large footprints, allocate only actual intersections. Records are already depth sorted.
        lengths = (hi - lo + 1).clamp_min_(0)
        counts = lengths[:, 0] * lengths[:, 1]
        splat = torch.arange(len(counts), device=counts.device, dtype=torch.int32).repeat_interleave(counts)
        offset = torch.arange(len(splat), device=splat.device, dtype=torch.int32) - (counts.cumsum(0, dtype=torch.int32) - counts)[splat]
        span = lengths[splat, 0]
        tile = (lo[splat, 1] + offset // span) * cols + lo[splat, 0] + offset % span
    keys, order = tile.sort(stable=True)
    ends = torch.searchsorted(keys, torch.arange(cols * rows + 1, device=keys.device, dtype=keys.dtype), out_int32=True)
    return splat[order].int(), ends


def _reference(records, indices, ends, w, h, median=None):
    # Bucket tiles by depth complexity. Bound scratch space, including dense sky tiles.
    cols, rows = (w + 7) // 8, (h + 7) // 8
    device = records.device
    lanes = torch.arange(64, device=device)
    counts = ends[1:] - ends[:-1]
    result = records.new_zeros((rows * cols, 64, 5))
    active, batches = [], []
    width = 1
    largest = int(counts.max())
    while width < 2 * largest:
        tiles = ((counts > width // 2) & (counts <= width)).nonzero().flatten()
        for ids in tiles.split(max(1, (1 << 14) // width)):
            if not len(ids):
                continue
            x = ((ids % cols)[:, None] * 8 + lanes % 8).float()
            y = ((ids // cols)[:, None] * 8 + lanes // 8).float()
            accum = records.new_zeros((len(ids), 64, 4))
            trans = records.new_ones((len(ids), 64))
            for start in range(0, width, 8192):
                k = torch.arange(start, min(start + 8192, width), device=device)
                valid = k[None] < counts[ids, None]
                offset = torch.where(valid, ends[ids, None] + k, 0)
                data = records[indices[offset].long()]
                cx, cy, a, b, c, opacity, _, _, _, _, r = data[:, None].unbind(-1)
                u, v = x[:, :, None] - cx, y[:, :, None] - cy
                power = -.5 * (a * u.square() + c * v.square()) - b * u * v
                alpha = opacity * power.exp()
                mask = valid[:, None] & (alpha >= 1 / 255)
                mask &= (x[:, :, None] - cx.round()).abs() <= r
                mask &= (y[:, :, None] - cy.round()).abs() <= r
                alpha = torch.where(mask, alpha.clamp_max(.99), 0.)
                after = (1 - alpha).cumprod(-1)
                if median is not None:
                    hits = (after * trans[:, :, None] <= .5) & (trans[:, :, None] > .5)
                    first = hits.to(torch.int32).argmax(-1)
                    crossed = hits.any(-1) & (x < w) & (y < h)
                    median[y[crossed].long(), x[crossed].long()] = indices[offset.gather(1, first)[crossed]]
                weight = alpha * F.pad(after[:, :, :-1], (1, 0), value=1) * trans[:, :, None]
                accum = accum + weight @ data[:, :, 6:10]
                trans = trans * after[:, :, -1]
            active.append(ids)
            batches.append(torch.cat((accum, 1 - trans[:, :, None]), 2))
        width *= 2
    if active:
        result = result.index_copy(0, torch.cat(active), torch.cat(batches))
    else:
        result = result + records.sum() * 0
    return result.view(rows, cols, 8, 8, 5).permute(4, 0, 2, 1, 3).reshape(5, rows * 8, cols * 8)[:, :h, :w]


def render(scene, center, rotation, size, *, focal=None, max_radius=6, min_opacity=1/255, backend=None):
    """Centred pinhole camera. Pass a square side or (width, height). Default vertical field of view is 90°."""
    width, height = size if isinstance(size, tuple) else (size, size)
    if min(width, height) < 1 or not 1 <= max_radius <= 32 or (focal is not None and focal <= 0):
        raise ValueError("Invalid Gaussian camera or support radius")
    backend = backend or backend_for(scene["means"].device)
    records, ids = _project(scene, center, rotation, width, height, focal or height / 2, max_radius, min_opacity)
    indices, ends = _tiles(records, width, height, max_radius)
    if backend == "triton":
        from .gaussian_triton import Composite
        layers = Composite.apply(records, indices, ends, width, height)
    elif backend == "torch":
        layers = _reference(records, indices, ends, width, height)
    else:
        raise ValueError("Unknown Gaussian rendering backend")
    return Render(layers, ids, backend)
