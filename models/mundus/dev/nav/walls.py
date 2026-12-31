# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""How far the camera can go before it touches a wall."""

import math

import torch

from models.mundus.dev.nav import constants
from models.mundus.dev.nav.geom import NavGeometry
from models.mundus.dev.nav.parallax import camera_height
from models.mundus.dev.render.erp import sample_erp_bilinear

_WORLD_UP = (0.0, 1.0, 0.0)


def body_clearance(radial_erp: torch.Tensor) -> tuple[float, float]:
    """Return the width of the camera's body and its margin, from its height above the floor."""
    height = camera_height(radial_erp)
    return constants.BODY_RADIUS_RATIO * height, constants.WALL_MARGIN_RATIO * height


def free_distance(
    radial_erp: torch.Tensor,
    geo: NavGeometry,
    camera_center: torch.Tensor,
    direction: torch.Tensor,
    *,
    body_radius: float,
    margin: float,
) -> float:
    """Return how far a body can move in a direction before it meets a surface."""
    device = radial_erp.device
    direction = direction.to(device)
    direction = direction / direction.norm().clamp_min(1e-12)
    camera_center = camera_center.to(device)
    t_min = max(0.5 * float(geo["min_radius"]), 1e-3)
    t_max = max(float(geo["search_radius"]), t_min)
    ts = torch.logspace(
        math.log10(t_min),
        math.log10(t_max),
        constants.TUBE_N_SHELLS,
        device=device,
    )
    horizontal = _horizontal_perp(direction)
    offsets = torch.linspace(-1.0, 1.0, constants.TUBE_N_RING, device=device)

    def hits(distance: float) -> bool:
        fan = direction.unsqueeze(0) + (offsets * body_radius / max(distance, 1e-6)).unsqueeze(
            1
        ) * horizontal.unsqueeze(0)
        fan = fan / fan.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        points = camera_center.unsqueeze(0) + distance * fan
        radius = points.norm(dim=-1)
        surface = sample_erp_bilinear(
            radial_erp,
            points / radius.unsqueeze(-1).clamp_min(1e-12),
        )
        valid = torch.isfinite(surface) & (surface > 1e-4)
        return bool((valid & (radius >= surface)).any())

    previous = float(ts[0])
    bracket = None
    for value in ts:
        distance = float(value)
        if hits(distance):
            bracket = previous, distance
            break
        previous = distance
    if bracket is None:
        return max(t_max - margin, 0.0)
    low, high = bracket
    for _ in range(constants.TUBE_N_BISECT):
        middle = 0.5 * (low + high)
        if hits(middle):
            high = middle
        else:
            low = middle
    return max(high - margin, 0.0)


def _horizontal_perp(direction: torch.Tensor) -> torch.Tensor:
    up = torch.tensor(_WORLD_UP, dtype=direction.dtype, device=direction.device)
    value = torch.cross(up, direction, dim=0)
    if value.norm() < 1e-6:
        value = torch.cross(
            torch.tensor([1.0, 0.0, 0.0], dtype=direction.dtype, device=direction.device),
            direction,
            dim=0,
        )
    return value / value.norm().clamp_min(1e-12)
