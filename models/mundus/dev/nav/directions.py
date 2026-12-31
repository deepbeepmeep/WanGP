# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Choosing the heading of the walk, and how free each direction is."""

from typing import NotRequired, Protocol, TypedDict
from typing_extensions import override

import numpy as np
import torch

from models.mundus.dev.nav import constants
from models.mundus.dev.nav.geom import NavGeometry, world_dir_vec
from models.mundus.dev.nav.walls import body_clearance, free_distance
from models.mundus.dev.render.frame import DIRECTIONS, WalkDirection, WalkFrame
from models.mundus.dev.errors import ReconstructionError


class NoViableDirectionError(ReconstructionError):
    """The camera is walled in: no direction is free."""

    @override
    def __str__(self) -> str:
        return f"All directions have less than {constants.DIR_FREE_CUTOFF} free distance"


class OpenHeading(TypedDict):
    """The heading of the walk and why it was chosen."""

    current_axis_deg: float
    current_axis_free: float
    open_axis_deg: float
    open_axis_free: float
    open_yaw_deg: float
    open_reason: str
    open_reason_note: NotRequired[str]
    sense_free: NotRequired[list[float]]


def eval_directions(
    base_c2w: torch.Tensor,
    radial: torch.Tensor,
    geo: NavGeometry,
    frame: WalkFrame,
) -> tuple[dict[WalkDirection, float], list[WalkDirection]]:
    """Return how far the camera can go in each direction, and the directions worth walking."""
    body_radius, margin = body_clearance(radial)
    center = base_c2w[:3, 3]
    free: dict[WalkDirection, float] = {
        direction: free_distance(
            radial,
            geo,
            center,
            world_dir_vec(base_c2w, direction, frame),
            body_radius=body_radius,
            margin=margin,
        )
        for direction in DIRECTIONS
    }
    viable: list[WalkDirection] = [
        direction for direction in DIRECTIONS if free[direction] >= constants.DIR_FREE_CUTOFF
    ]
    if not viable:
        raise NoViableDirectionError
    return free, viable


def open_heading(
    radial: torch.Tensor,
    geo: NavGeometry,
    structural_yaw_deg: float,
    structural: bool,
    walkable: "_Walkable",
) -> OpenHeading:
    """Turn the walk towards the most open axis when it is much freer than the structural one."""
    body_radius, margin = body_clearance(radial)
    center = torch.zeros(3, dtype=torch.float32, device=radial.device)

    def clearance(yaw: float) -> float:
        direction = torch.tensor([np.sin(np.radians(yaw)), 0.0, np.cos(np.radians(yaw))], dtype=torch.float32)
        return free_distance(radial, geo, center, direction, body_radius=body_radius, margin=margin)

    step = constants.OPEN_SWEEP_STEP_DEG
    yaws = np.arange(0.0, 360.0, step)
    free = np.array([clearance(yaw) for yaw in yaws])
    half = len(yaws) // 2
    axes = np.maximum(free[:half], free[half:])
    radius = round(constants.OPEN_SMOOTH_DEG / step)
    kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
    smooth = np.convolve(np.concatenate([axes[-radius:], axes, axes[:radius]]), kernel, mode="valid")
    current = round((structural_yaw_deg % 180.0) / step) % half
    record: OpenHeading = {
        "current_axis_deg": float(structural_yaw_deg % 180.0),
        "current_axis_free": float(smooth[current]),
        "open_axis_deg": float(yaws[current]),
        "open_axis_free": float(smooth[current]),
        "open_yaw_deg": float(structural_yaw_deg),
        "open_reason": "structure_kept",
    }
    peaks = [i for i in range(half) if smooth[i] >= smooth[(i - 1) % half] and smooth[i] >= smooth[(i + 1) % half]]
    for index in sorted(peaks, key=lambda i: -smooth[i]):
        if smooth[index] < constants.OPEN_AXIS_RATIO * smooth[current]:
            break
        axis = float(yaws[index])
        reason = "open_axis"
        if structural:
            gap = (axis - structural_yaw_deg + 45.0) % 90.0 - 45.0
            if abs(gap) <= constants.OPEN_SNAP_DEG:
                axis -= gap
                reason = "open_axis_snapped"
        senses = sorted((axis, axis + 180.0), key=lambda yaw: -free[round((yaw % 360.0) / step) % len(yaws)])
        for heading in senses:
            if walkable.admissible(heading % 360.0, terrain=True):
                return {
                    **record,
                    "open_axis_deg": float(yaws[index]),
                    "open_axis_free": float(smooth[index]),
                    "open_yaw_deg": (heading + 180.0) % 360.0 - 180.0,
                    "open_reason": reason,
                }
        if "open_reason_note" not in record:
            record["open_axis_deg"] = float(yaws[index])
            record["open_axis_free"] = float(smooth[index])
            record["open_reason_note"] = "open axis not walkable"
    forward, backward = clearance(structural_yaw_deg), clearance(structural_yaw_deg + 180.0)
    record["sense_free"] = [forward, backward]
    if backward >= constants.OPEN_SENSE_RATIO * forward and walkable.admissible(
        (structural_yaw_deg + 180.0) % 360.0,
        terrain=True,
    ):
        record["open_yaw_deg"] = float(structural_yaw_deg % 360.0 - 180.0)
        record["open_reason"] = "open_sense"
    return record


class _Walkable(Protocol):
    def admissible(self, yaw_deg: float, terrain: bool = False) -> bool: ...
