# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Surface normals of points on a panorama's distance map."""

from typing_extensions import override

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from models.mundus.dev.render.erp import directions_to_uv
from models.mundus.dev.errors import ReconstructionError


class InvalidRadialDepthError(ReconstructionError):
    """The distance map is not two-dimensional."""

    @override
    def __str__(self) -> str:
        return "founder normals require a two-dimensional radial depth map"


def surface_normals(
    radial_depth: Tensor | np.ndarray,
    points_world: np.ndarray,
    tolerance: float = 0.15,
    batch_size: int = 2_000_000,
) -> np.ndarray:
    """Return the normal of the surface under each point, or zero for a point that is not on it."""
    radial = torch.as_tensor(radial_depth, dtype=torch.float32)
    if radial.ndim != 2:
        raise InvalidRadialDepthError
    output = np.empty(points_world.shape, dtype=np.float32)
    for start in range(0, len(points_world), batch_size):
        batch = slice(start, start + batch_size)
        points = torch.as_tensor(points_world[batch], dtype=torch.float32, device=radial.device)
        output[batch] = _radial_normals(radial, points, tolerance).cpu().numpy()
    return output


def _radial_normals(radial: Tensor, points: Tensor, tolerance: float) -> Tensor:
    height, width = radial.shape
    radius = points.norm(dim=-1).clamp_min(1e-12)
    direction = points / radius[:, None]
    longitude, latitude = directions_to_uv(direction)
    sampled = _sample_radial(radial, longitude, latitude).clamp_min(1e-12)
    on_surface = (torch.log(radius) - torch.log(sampled)).abs() < tolerance

    def surface(horizontal: Tensor, vertical: Tensor) -> Tensor:
        wrapped = horizontal % 1.0
        clamped = vertical.clamp(1e-6, 1 - 1e-6)
        yaw = (wrapped - 0.5) * (2 * torch.pi)
        pitch = (clamped - 0.5) * torch.pi
        directions = torch.stack(
            (torch.sin(yaw) * torch.cos(pitch), torch.sin(pitch), torch.cos(yaw) * torch.cos(pitch)),
            dim=-1,
        )
        col = (wrapped * width - 0.5).round().long() % width
        row = (clamped * height - 0.5).round().long().clamp(0, height - 1)
        return directions * radial[row, col].clamp_min(1e-8)[:, None]

    tangent_u = surface(longitude + 1 / width, latitude) - surface(longitude - 1 / width, latitude)
    tangent_v = surface(longitude, latitude + 1 / height) - surface(longitude, latitude - 1 / height)
    normals = F.normalize(torch.cross(tangent_u, tangent_v, dim=-1), dim=-1, eps=1e-9)
    normals = torch.where(((normals * direction).sum(-1) > 0)[:, None], -normals, normals)
    good = on_surface & torch.isfinite(normals).all(-1) & (normals.norm(dim=-1) > 0.5)
    return torch.where(good[:, None], normals, torch.zeros_like(normals))


def _sample_radial(radial: Tensor, longitude: Tensor, latitude: Tensor) -> Tensor:
    height, width = radial.shape
    col = longitude * width - 0.5
    row = (latitude * height - 0.5).clamp(0, height - 1)
    left = torch.floor(col)
    above = torch.floor(row)
    horizontal = col - left
    vertical = row - above
    x0 = left.long() % width
    x1 = (left.long() + 1) % width
    y0 = above.long().clamp(0, height - 1)
    y1 = (above.long() + 1).clamp(0, height - 1)
    top = radial[y0, x0] * (1 - horizontal) + radial[y0, x1] * horizontal
    bottom = radial[y1, x0] * (1 - horizontal) + radial[y1, x1] * horizontal
    return top * (1 - vertical) + bottom * vertical
