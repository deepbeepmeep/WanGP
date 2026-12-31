# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""How dense the splats must be: small where the picture has detail, large where it is smooth."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from shared.utils.phase_progress import check_abort

if TYPE_CHECKING:
    from models.mundus.dev.train.corpus import View

COLOR_TOLERANCE = 0.01
DEPTH_TOLERANCE = 0.01
LEVELS = 4
SUPPORT_PX = 4.0
SEEN_MARGIN = 0.03
CHUNK = 1 << 23


@torch.no_grad()
def keep_probability(
    points: torch.Tensor,
    spacing: torch.Tensor,
    views: list[View],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return how likely each point is to be kept, and the spacing its surroundings need."""
    need = needed_spacing(points, views)
    keep = torch.where(torch.isfinite(need), (spacing / need).square().clamp(max=1.0), torch.ones_like(spacing))
    return keep, need


@torch.no_grad()
def needed_spacing(points: torch.Tensor, views: list[View]) -> torch.Tensor:
    """Return the largest spacing that still shows what every view sees around each point."""
    need = torch.full((len(points),), float("inf"), device=points.device)
    for view in views:
        check_abort()
        depth = view.depth.to(points.device)
        scale = _view_scale(view, depth)
        focal = float(view.K[0, 0])
        for start in range(0, len(points), CHUNK):
            u, v, z, inside = view.project(points[start : start + CHUNK])
            index = torch.nonzero(inside)[:, 0]
            u, v, z = u[index], v[index], z[index]
            seen = depth[v, u]
            agree = (seen > 0) & ((z - seen).abs() <= SEEN_MARGIN * seen)
            footprint = scale[v[agree], u[agree]] * z[agree] / focal
            need[start : start + CHUNK].scatter_reduce_(0, index[agree], SUPPORT_PX * footprint, "amin")
    return need


def smooth_scale(pixels: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """Return the size of the largest block around each pixel where colour and depth are smooth."""
    image = pixels.permute(2, 0, 1)[None].float() / 255
    valid = depth > 0
    log_depth = torch.where(valid, depth.clamp_min(1e-6).log(), torch.zeros_like(depth))[None, None]
    height, width = depth.shape
    scale = torch.ones_like(depth)
    smooth = torch.ones_like(valid)
    for level in range(1, LEVELS + 1):
        size = 2**level
        if height % size or width % size:
            break
        smooth &= (_residual(image, size) < COLOR_TOLERANCE) & (_residual(log_depth, size) < DEPTH_TOLERANCE)
        scale[smooth] = size
    return torch.where(valid, scale, torch.zeros_like(scale))


_SCALES: dict[int, torch.Tensor] = {}


def _view_scale(view: View, depth: torch.Tensor) -> torch.Tensor:
    scale = _SCALES.get(id(view))
    if scale is None:
        scale = _SCALES[id(view)] = smooth_scale(view.pixels.to(depth.device), depth).to(torch.uint8).cpu()
        weakref.finalize(view, _SCALES.pop, id(view), None)
    return scale.to(depth.device).float()


def _residual(x: torch.Tensor, size: int) -> torch.Tensor:
    blurred = F.interpolate(F.avg_pool2d(x, size), size=x.shape[-2:], mode="bilinear", align_corners=False)
    error = (x - blurred).abs().amax(1, keepdim=True)
    # A square maximum separates exactly. At the coarsest level, each
    # pixel now needs two 33-element windows instead of a 33 x 33 window.
    span = 2 * size + 1
    rows = F.max_pool2d(error, (1, span), stride=1, padding=(0, size))
    return F.max_pool2d(rows, (span, 1), stride=1, padding=(size, 0))[0, 0]
