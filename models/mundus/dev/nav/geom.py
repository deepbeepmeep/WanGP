# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Directions and offsets of the walk in the scene."""

from dataclasses import dataclass
from typing import TypedDict
from typing_extensions import override

import numpy as np
import torch

from models.mundus.dev.render.frame import DIRECTIONS, WalkDirection, WalkFrame
from models.mundus.dev.errors import ReconstructionError

__all__ = [
    "InvalidNavigationError",
    "NavGeometry",
    "WalkDirection",
    "nav_geometry",
    "walk_translation",
    "world_dir_vec",
]


@dataclass(slots=True)
class InvalidNavigationError(ReconstructionError):
    """The panorama's geometry gives the walk nothing to rely on."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


class NavGeometry(TypedDict):
    """The nearest distance of the scene and how far to search for obstacles."""

    search_radius: float
    min_radius: float


def walk_translation(direction: WalkDirection, tz: float, frame: WalkFrame) -> list[float]:
    """Return the offset of a move from the first point of view."""
    if direction not in DIRECTIONS:
        raise InvalidNavigationError(f"Unknown walk_direction {direction!r}; expected one of {sorted(DIRECTIONS)}")
    return frame.translation(direction, tz)


def nav_geometry(radial: np.ndarray) -> NavGeometry:
    """Measure the nearest and the farthest distances of the scene."""
    if radial.ndim != 2 or radial.shape[1] != 2 * radial.shape[0]:
        raise InvalidNavigationError(f"nav radial depth must be a 2:1 scalar ERP, got {radial.shape}")
    valid = np.isfinite(radial) & (radial > 1e-4)
    if valid.mean() < 0.5:
        raise InvalidNavigationError(f"nav radial depth has insufficient support: {valid.mean():.1%}")
    values = radial[valid]
    return {
        "search_radius": float(np.quantile(values, 0.99) * 1.3),
        "min_radius": float(values.min()),
    }


def world_dir_vec(base_c2w: torch.Tensor, direction: WalkDirection, frame: WalkFrame) -> torch.Tensor:
    """Return a walking direction as a vector of the scene."""
    axis = torch.tensor(frame.axis(direction), dtype=base_c2w.dtype, device=base_c2w.device)
    value = base_c2w[:3, :3] @ axis
    return value / value.norm().clamp_min(1e-12)
