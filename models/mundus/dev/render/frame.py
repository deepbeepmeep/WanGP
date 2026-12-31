# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The axes of the walk."""

import math
from dataclasses import dataclass
from typing import Literal

import torch

WalkDirection = Literal["POS_Z", "NEG_Z", "POS_X", "NEG_X"]
DIRECTIONS: tuple[WalkDirection, ...] = ("POS_Z", "NEG_Z", "POS_X", "NEG_X")
DIRECTION_YAW_DEG: dict[str, float] = {"POS_Z": 0.0, "POS_X": 90.0, "NEG_Z": 180.0, "NEG_X": -90.0}


def yaw_rotation(yaw_deg: float) -> torch.Tensor:
    """Return the rotation of a turn around the vertical axis."""
    angle = math.radians(yaw_deg)
    cos, sin = math.cos(angle), math.sin(angle)
    return torch.tensor([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]], dtype=torch.float32)


@dataclass(frozen=True, slots=True)
class WalkFrame:
    """The heading of the walk: the angle between the panorama's front and the path."""

    yaw_deg: float = 0.0

    @classmethod
    def identity(cls) -> "WalkFrame":
        """Return the frame that follows the panorama's front."""
        return cls(0.0)

    def rig_yaw_deg(self, direction: WalkDirection) -> float:
        """Return the heading of a direction, in degrees."""
        return DIRECTION_YAW_DEG[direction] + self.yaw_deg

    def rig_rotation(self, direction: WalkDirection) -> torch.Tensor:
        """Return the rotation of a direction."""
        return yaw_rotation(self.rig_yaw_deg(direction))

    def axis(self, direction: WalkDirection) -> tuple[float, float, float]:
        """Return a direction as a unit vector."""
        angle = math.radians(self.rig_yaw_deg(direction))
        return (math.sin(angle), 0.0, math.cos(angle))

    def translation(self, direction: WalkDirection, tz: float) -> list[float]:
        """Return the offset of a move of length `tz`."""
        return [component * tz for component in self.axis(direction)]

    def roll_px(self, width: int) -> int:
        """Return the heading as a number of columns of a panorama."""
        return round(self.yaw_deg / 360.0 * width)
