# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Positions and headings around the walk."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from models.mundus.dev.render.faces import CUBE_FACES, euler_rotation
from models.mundus.dev.train.corpus import ITERATION_VIEW_PREFIX

if TYPE_CHECKING:
    from models.mundus.dev.train.corpus import View

STEP = 0.3
HEIGHTS = (-0.3, 0.0, 0.35)
HEADING_WEIGHT = 0.6


def walked_path(views: list[View]) -> tuple[list[np.ndarray], np.ndarray]:
    """Return the positions of the walk and its orientation."""
    fronts = sorted(
        (view for view in views if view.name.startswith(ITERATION_VIEW_PREFIX) and view.name.endswith("_front.png")),
        key=lambda view: view.name,
    )
    poses = [np.asarray(view.c2w, dtype=np.float64) for view in fronts]
    walk = [np.zeros(3), *(pose[:3, 3] for pose in poses)]
    return walk, poses[0][:3, :3] if poses else np.eye(3)


def walk_positions(views: list[View]) -> np.ndarray:
    """Return the distinct positions of some views."""
    positions = [np.asarray(view.c2w, dtype=np.float64)[:3, 3] for view in views]
    return np.unique(np.round(positions, 4), axis=0)


def walk_grid(walk: list[np.ndarray], rotation: np.ndarray, camera_height: float) -> np.ndarray:
    """Return positions along the walk at several heights."""
    path: list[np.ndarray] = []
    for start, end in pairwise(walk):
        steps = max(1, round(float(np.linalg.norm(end - start)) / STEP))
        path.extend(start + (end - start) * fraction for fraction in np.linspace(0, 1, steps, endpoint=False))
    path.append(walk[-1])
    offsets = [rotation @ np.array([0.0, height * camera_height, 0.0]) for height in HEIGHTS]
    return np.array([center + offset for center in path for offset in offsets])


def cube_poses(place: Tensor) -> list[Tensor]:
    """Return the six cameras of a cube at a place."""
    return [_pose(euler_rotation(face.pitch, face.yaw).to(place), place) for face in CUBE_FACES]


def oriented_poses(points: Tensor, frame: Tensor, angles: Sequence[tuple[int, int]]) -> Tensor:
    """Return a camera for each point and each heading."""
    rotations = torch.stack([frame @ _rotation(yaw, pitch).to(frame) for yaw, pitch in angles])
    poses = torch.eye(4, device=frame.device).repeat(len(points), len(angles), 1, 1)
    poses[:, :, :3, :3] = rotations
    poses[:, :, :3, 3] = points[:, None]
    return poses.flatten(0, 1)


def spread_headings(poses: Tensor, count: int) -> list[Tensor]:
    """Choose cameras that are as far from each other as possible, in place and heading."""
    if not len(poses):
        return []
    matrices = poses.cpu().numpy()
    keys = np.concatenate([matrices[:, :3, 3], HEADING_WEIGHT * matrices[:, :3, 2]], axis=1)
    chosen = [0]
    distance = np.linalg.norm(keys - keys[0], axis=1)
    while len(chosen) < min(count, len(keys)):
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(keys - keys[chosen[-1]], axis=1))
    return [poses[index] for index in chosen]


def _rotation(yaw: float, pitch: float) -> Tensor:
    azimuth, elevation = math.radians(yaw), math.radians(pitch)
    cosine, sine = math.cos(azimuth), math.sin(azimuth)
    yawed = torch.tensor([[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]], dtype=torch.float32)
    cosine, sine = math.cos(elevation), math.sin(elevation)
    pitched = torch.tensor([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]], dtype=torch.float32)
    return yawed @ pitched


def _pose(rotation: Tensor, center: Tensor) -> Tensor:
    pose = torch.eye(4, device=rotation.device)
    pose[:3, :3] = rotation
    pose[:3, 3] = center
    return pose
