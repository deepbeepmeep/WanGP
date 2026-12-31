# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The size splats start with."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from models.mundus.dev.found.geometry import FounderGeometry

SCALE_CAP = 4.0
SKY_DEPTH_SHARE = 0.5


@torch.no_grad()
def cap_birth_scales(splats: torch.nn.ParameterDict, need: torch.Tensor, founder: FounderGeometry) -> int:
    """Shrink splats that would start much larger than the rest, except where the picture is smooth or shows sky."""
    scales = splats["scales"]
    largest = scales.max(dim=1).values
    cap = largest.median() + math.log(SCALE_CAP)
    need = need.to(largest.device)
    reach = torch.where(torch.isfinite(need), need.log(), torch.full_like(need, -float("inf")))
    excess = (largest - torch.maximum(torch.full_like(largest, float(cap)), reach)).clamp(min=0)
    if founder.has_sky:
        excess[sky_splats(splats["means"].detach(), founder)] = 0
    scales.sub_(excess[:, None])
    return int((excess > 0).sum())


def sky_splats(means: torch.Tensor, founder: FounderGeometry) -> torch.Tensor:
    """Return which splats belong to the sky."""
    radius = means.norm(dim=1).clamp_min(1e-6)
    row, col = founder.pixels(means / radius[:, None])
    sky_depth = founder.radial[row, col].to(radius.device)
    return founder.sky[row, col].to(means.device) & (radius > SKY_DEPTH_SHARE * sky_depth)
