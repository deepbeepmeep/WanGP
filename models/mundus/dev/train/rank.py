# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Which points come from the first panorama, and which are replaced by a move."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from shared.utils.phase_progress import check_abort

from models.mundus.dev.train import constants

if TYPE_CHECKING:
    from models.mundus.dev.found.geometry import FounderGeometry
    from models.mundus.dev.train.layers import FaceLayers
    from models.mundus.dev.train.reservoir import PointReservoir


def point_rank(positions: torch.Tensor, founder: FounderGeometry, chunk: int = 8_000_000) -> torch.Tensor:
    """Return which points lie on a surface the first panorama shows."""
    observed = torch.zeros(len(positions), dtype=torch.bool, device=founder.device)
    for start in range(0, len(positions), chunk):
        check_abort()
        points = positions[start : start + chunk].to(founder.device, torch.float32)
        radius = points.norm(dim=1).clamp(min=1e-6)
        row, col = founder.pixels(points / radius[:, None])
        ratio = radius / founder.radial[row, col].clamp(min=1e-6)
        on_surface = (ratio >= 1.0 / constants.OBSERVED_PIXEL_BAND) & (ratio <= constants.OBSERVED_RANK_BAND)
        observed[start : start + len(points)] = ~founder.sky[row, col] & on_surface
    return observed


def retire_replaced(
    reservoir: PointReservoir,
    layers: list[FaceLayers],
    founder: FounderGeometry,
    chunk: int = 8_000_000,
) -> int:
    """Remove the points a move saw better or contradicts; return how many."""
    if reservoir.size == 0:
        return 0
    device = founder.device
    faces = []
    for layer in layers:
        if not bool(layer.replaced.any()):
            continue
        h, w = layer.depth.shape
        depth = layer.depth.to(device)
        mesh = torch.from_numpy(founder.depth(layer.c2w, layer.K, h, w)).to(device)
        within_band = (depth / mesh).log().abs() <= np.log(constants.OBSERVED_PIXEL_BAND)
        agrees = torch.isfinite(mesh) & (depth > 0) & within_band
        faces.append(
            (
                torch.from_numpy(np.linalg.inv(layer.c2w.astype(np.float64))).to(device, torch.float32),
                torch.from_numpy(np.asarray(layer.K, dtype=np.float32)).to(device),
                depth.reshape(-1),
                layer.replaced.to(device).reshape(-1),
                agrees.reshape(-1),
                layer.island.to(device).reshape(-1),
                h,
                w,
            )
        )
    if not faces:
        return 0
    keep = torch.ones(reservoir.size, dtype=torch.bool, device=device)
    for start in range(0, reservoir.size, chunk):
        check_abort()
        stop = min(start + chunk, reservoir.size)
        positions = reservoir.positions[start:stop].to(device)
        grazing = reservoir.incidence[start:stop].to(device) < constants.BIRTH_GRAZING_COS
        hypothesis = ~reservoir.observed[start:stop].to(device) | grazing
        kill = torch.zeros(len(positions), dtype=torch.bool, device=device)
        for w2c, intrinsics, depth, replaced, agrees, island, h, w in faces:
            cam = positions @ w2c[:3, :3].T + w2c[:3, 3]
            z = cam[:, 2]
            front = z > 1e-6
            safe_z = torch.where(front, z, torch.ones_like(z))
            u = torch.floor(cam[:, 0] / safe_z * intrinsics[0, 0] + intrinsics[0, 2]).long()
            v = torch.floor(cam[:, 1] / safe_z * intrinsics[1, 1] + intrinsics[1, 2]).long()
            inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            index = v.clamp(0, h - 1) * w + u.clamp(0, w - 1)
            hit = inside & replaced[index]
            same = hit & ((z - depth[index]).abs() <= constants.REPLACE_DEPTH_TOL * depth[index])
            in_front = hit & (z < depth[index] * (1.0 - constants.REPLACE_DEPTH_TOL))
            kill |= (
                ((same | in_front) & island[index]) | (same & hypothesis) | (in_front & (agrees[index] | hypothesis))
            )
        keep[start:stop] = ~kill
    retired = int((~keep).sum())
    if retired:
        reservoir.retire(keep)
    return retired
