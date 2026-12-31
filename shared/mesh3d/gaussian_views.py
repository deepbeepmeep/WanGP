# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Calibrated OpenCV cameras, accumulated feature maps and median hits for static scene fitting."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .gaussians import _reference, _tiles, backend_for
from .render import _quaternion_matrices
from .splats import SH_C0
from shared.utils.phase_progress import check_abort


class RenderOutput(NamedTuple):
    colors: torch.Tensor
    alphas: torch.Tensor
    depths: torch.Tensor
    ids: torch.Tensor
    projected: torch.Tensor


def get_sh_degree(splats):
    if splats["shN"].numel():
        raise ValueError("Offline scene fitting requires degree-zero splats.")
    return 0


class FixedGeometry(NamedTuple):
    axes: torch.Tensor
    bounds: torch.Tensor

    @classmethod
    def prepare(cls, quats, scales):
        """Only for repeated renders of the same frozen scene with linear scales."""
        return cls(_quaternion_matrices(quats), 3.33 * scales.amax(-1))


def _camera(means, quats, scales, opacities, view, K, size, near, far, raw, fixed=None, *, backend="torch"):
    rotation = view[:3, :3]
    fast = (backend == "triton" and not K.requires_grad and K.shape == (3, 3)
            and all(t.dtype == torch.float32 for t in (means, quats, scales, opacities, view, K)))
    if fast:
        from .gaussian_projection import Conic, frustum
        K = K.contiguous()
    else:
        fx, fy, ox, oy = K[0, 0], K[1, 1], K[0, 2] - .5, K[1, 2] - .5
    with torch.no_grad():
        xyz = means @ rotation.T + view[:3, 3]
        z = xyz[:, 2]
        if fast:
            inside = frustum(xyz, scales.contiguous(), None if fixed is None else fixed.bounds, K, size, near, far, raw)
        else:
            bound = fixed.bounds if fixed is not None else 3.33 * (scales.amax(-1).exp() if raw else scales.amax(-1))
            inside = (z > near) & (z < far)
            for dim, focal in enumerate((fx, fy)):
                inside &= xyz[:, dim].abs() < (size * .5 + 2.) / focal * z + 2 * bound
        ids = inside.nonzero().flatten()
        ids = ids[z[ids].argsort(stable=True)]
    # Training needs the transform on the autograd tape. Frozen visibility queries
    # already have the exact camera coordinates from frustum culling.
    xyz = xyz[ids] if fixed is not None else means[ids] @ rotation.T + view[:3, 3]
    scale = scales[ids]
    opacity = opacities[ids]
    if raw:
        scale, opacity = scale.exp(), opacity.sigmoid()
    axes = (rotation @ (fixed.axes[ids] if fixed is not None else _quaternion_matrices(quats[ids]))) * scale[:, None, :]
    if fast:
        data, mask = Conic.apply(xyz.contiguous(), axes.contiguous(), opacity.reshape(-1), K, size)
        keep = mask.nonzero().flatten()
        return data[keep], ids[keep]
    z = xyz[:, 2]
    x, y = (xyz[:, :2] / z[:, None]).unbind(1)
    dx = (axes[:, 0] - x[:, None] * axes[:, 2]) * (fx / z)[:, None]
    dy = (axes[:, 1] - y[:, None] * axes[:, 2]) * (fy / z)[:, None]
    a, b, c = dx.square().sum(1) + .3, (dx * dy).sum(1), dy.square().sum(1) + .3
    det = (a * c - b.square()).clamp_min(1e-8)
    cx, cy = x * fx + ox, y * fy + oy
    with torch.no_grad():
        r = (3.33 * torch.maximum(a, c).sqrt()).ceil().clamp_max(size * 2)
        keep = (cx + r >= 0) & (cy + r >= 0) & (cx - r < size) & (cy - r < size)
        keep &= (opacity >= 1/255) & torch.isfinite(det)
        keep = keep.nonzero().flatten()
    data = torch.stack((cx, cy, c/det, -b/det, a/det, opacity, z, r), 1)
    return data[keep], ids[keep]


def _view_tiles(records, size, backend):
    if backend == "triton" and records.dtype == torch.float32 and records.is_contiguous():
        from .gaussian_projection import tile_rows
        return tile_rows(records, size)
    return _tiles(records, size, size)


def _draw(records, ids, ends, size, median, backend):
    if backend == "triton":
        from .gaussian_triton import Composite, composite_median
        if median:
            return composite_median(records, ids, ends, size)
        return Composite.apply(records, ids, ends, size, size), None
    hit = ids.new_full((size, size), -1) if median else None
    return _reference(records, ids, ends, size, size, hit), hit


def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, *,
                  render_mode="RGB", near_plane=.01, far_plane=1.e10, sh_degree=None, packed=False,
                  rasterize_mode="classic", backgrounds=None, median=False, raw=False, fixed=None):
    """Render square calibrated views. Only the visible subset enters autograd."""
    if width != height or sh_degree not in (0, None) or rasterize_mode != "classic":
        raise ValueError("Expected square pinhole cameras and degree-zero Gaussians.")
    backend = backend_for(means.device)
    frames, alphas, hits, visible = [], [], [], []
    for i, (view, k) in enumerate(zip(viewmats, Ks)):
        check_abort()
        data, rows = _camera(means, quats, scales, opacities, view, k, width, near_plane, far_plane, raw, fixed, backend=backend)
        if render_mode == "ED":
            features = data.new_zeros((len(rows), 3))
        elif sh_degree == 0:
            features = (colors[rows, 0] * SH_C0 + .5).clamp_min(0.)
        else:
            features = (colors[i] if colors.ndim == 3 else colors)[rows]
        planes = []
        for j in range(0, features.shape[1], 3):
            values = features[:, j:j+3]
            rgb = values if values.shape[1] == 3 else F.pad(values, (0, 3-values.shape[1]))
            records = torch.cat((data[:, :6], rgb, data[:, 6:]), 1)
            if not j:
                indices, ends = _view_tiles(records, width, backend)
            layers, hit = _draw(records, indices, ends, width, median and not j, backend)
            planes.append(layers[:values.shape[1]])
            if hit is not None:
                index = hit.long()
                ok = index >= 0
                depth = records[:, 9][index] if len(rows) else torch.zeros_like(index, dtype=means.dtype)
                selected = rows[index] if len(rows) else index
                hits.append((depth.masked_fill(~ok, 0), selected.masked_fill(~ok, -1)))
        alpha = layers[4:]
        if render_mode == "ED":
            channels = layers[3:4] / alpha.clamp_min(1e-10)
        else:
            channels = planes[0] if len(planes) == 1 else torch.cat(planes)
            if backgrounds is not None:
                channels = channels + (1 - alpha) * backgrounds[i, :, None, None]
            if render_mode == "RGB+ED":
                channels = torch.cat((channels, layers[3:4] / alpha.clamp_min(1e-10)))
        frames.append(channels.permute(1, 2, 0))
        alphas.append(alpha.permute(1, 2, 0))
        if raw:
            data.retain_grad()
            visible.append((rows, data))
    return torch.stack(frames), torch.stack(alphas), {"hits": hits, "visible": visible}


def median_depth(meta):
    depths, indices = zip(*meta["hits"])
    return torch.stack(depths), torch.stack(indices)


@torch.no_grad()
def visibility_depths(means, quats, scales, opacities, viewmats, intrinsics, size, fixed, near=.01, far=1.e10):
    """Only the first half-opacity depth, without colour, expected depth or row maps."""
    backend = backend_for(means.device)
    if backend == "triton":
        from .gaussian_triton import composite_depth
    images = []
    for view, k in zip(viewmats, intrinsics):
        check_abort()
        data, _ = _camera(means, quats, scales, opacities, view, k, size, near, far, False, fixed, backend=backend)
        records = torch.cat((data[:, :6], data.new_zeros((len(data), 3)), data[:, 6:]), 1)
        ids, ends = _view_tiles(records, size, backend)
        if backend == "triton":
            depth = composite_depth(records, ids, ends, size)
        else:
            _, hit = _draw(records, ids, ends, size, True, backend)
            depth = records[:, 9][hit.long()].masked_fill_(hit < 0, 0.) if len(records) else data.new_zeros(hit.shape)
        images.append(depth)
    return torch.stack(images)


@torch.no_grad()
def in_front_of_surfaces(centers, viewmats, intrinsics, surfaces, ratio, near):
    """Mark each center closer than a fraction of the surface depth in any view."""
    hit = centers.new_zeros(len(centers), dtype=torch.bool)
    height, width = surfaces.shape[-2:]
    fast = (height == width and backend_for(centers.device) == "triton" and surfaces.is_contiguous()
            and intrinsics.shape[-2:] == (3, 3)
            and all(t.dtype == torch.float32 for t in (centers, viewmats, intrinsics, surfaces)))
    if fast:
        from .gaussian_projection import mark_ahead_
    for view, k, surface in zip(viewmats, intrinsics, surfaces):
        check_abort()
        camera = centers @ view[:3, :3].T + view[:3, 3]
        if fast:
            mark_ahead_(hit, camera, k.contiguous(), surface, ratio, near)
            continue
        z = camera[:, 2]
        u = torch.floor(k[0, 0] * camera[:, 0] / z.clamp_min(1e-6) + k[0, 2]).long()
        v = torch.floor(k[1, 1] * camera[:, 1] / z.clamp_min(1e-6) + k[1, 2]).long()
        inside = (z > near) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        seen = surface[v.clamp(0, height - 1), u.clamp(0, width - 1)]
        hit |= inside & (seen > 0) & (z < ratio * seen)
    return hit


def training_view(splats, camera, intrinsics, size):
    image, alpha, meta = rasterization(splats["means"], splats["quats"], splats["scales"], splats["opacities"],
                                       splats["sh0"], camera[None], intrinsics[None], size, size,
                                       render_mode="RGB+ED", sh_degree=0, raw=True)
    return RenderOutput(image[..., :3], alpha, image[..., 3:], *meta["visible"][0])
