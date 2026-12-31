# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The six faces of the cube around the camera."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Face:
    """A face: its name and where it looks, in degrees."""

    name: str
    pitch: float
    yaw: float


CUBE_FACES: tuple[Face, ...] = (
    Face("front", 0.0, 0.0),
    Face("right", 0.0, 90.0),
    Face("back", 0.0, 180.0),
    Face("left", 0.0, -90.0),
    Face("up", 90.0, 0.0),
    Face("down", -90.0, 0.0),
)


def euler_rotation(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> torch.Tensor:
    """Return the rotation of a pitch, a yaw and a roll in degrees."""
    ax, ay, az = (a * math.pi / 180.0 for a in (pitch_deg, yaw_deg, roll_deg))
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float32)
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float32)
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float32)
    return rx @ ry @ rz
