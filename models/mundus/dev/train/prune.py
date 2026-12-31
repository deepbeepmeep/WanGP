# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Removing splats that float in front of the scene."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm import tqdm
from shared.utils.phase_progress import PhaseProgress, check_abort

from models.mundus.dev.render.batching import run_microbatched
from models.mundus.dev.render.median import median_depths
from shared.mesh3d.gaussian_views import FixedGeometry, in_front_of_surfaces
from models.mundus.dev.train.corpus import ITERATION_VIEW_PREFIX
from models.mundus.dev.train.sweep import SWEEP_VIEW_PREFIX

if TYPE_CHECKING:
    from models.mundus.dev.train.corpus import View

AHEAD = 0.95
SOLID_OPACITY = 0.3
SHOWN_OPACITY = 0.1
VIEW_RES = 1024
FAN_RES = 512
FAN_JITTER = 0.25
FAN_YAWS = tuple(range(0, 360, 45))
FAN_PITCHES = (-20, 0, 25)
OFF_OPACITY = -30.0
OFF_SCALE = math.log(1e-7)


@dataclass(frozen=True, slots=True)
class Camera:
    """A camera to look for them from."""

    c2w: np.ndarray
    K: np.ndarray
    width: int
    height: int


@torch.no_grad()
def prune_in_front(splats: torch.nn.ParameterDict, views: list[View], newest_only: bool = False) -> int:
    """Hide the splats that float in front of the surfaces; return how many."""
    dropped = floating_in_front(splats, views, newest_only=newest_only)
    splats["opacities"][dropped] = OFF_OPACITY
    splats["scales"][dropped] = OFF_SCALE
    return int(dropped.sum())


@torch.no_grad()
def floating_in_front(splats: torch.nn.ParameterDict, views: list[View], newest_only: bool = False) -> torch.Tensor:
    """Return which solid splats lie well before the surface some camera sees."""
    opacity = torch.sigmoid(splats["opacities"]).reshape(-1)
    shown = torch.nonzero(opacity >= SHOWN_OPACITY)[:, 0]
    solid = torch.nonzero(opacity > SOLID_OPACITY)[:, 0]
    scene = (splats["means"][shown], splats["quats"][shown], torch.exp(splats["scales"][shown]), opacity[shown])
    fixed = FixedGeometry.prepare(scene[1], scene[2])
    centers = splats["means"][solid]
    ahead = torch.zeros(len(solid), dtype=torch.bool, device=centers.device)
    groups = _camera_groups(views, newest_only)
    total = sum(len(cameras) for cameras in groups)
    title = "Checking Surface Visibility"
    with PhaseProgress(total, title, "views") as progress, tqdm(total=total, desc=title, unit="view") as bar:
        for cameras in groups:
            def step(start: int, end: int, cameras: list[Camera] = cameras) -> None:
                check_abort()
                ahead.logical_or_(_in_front(scene, centers, cameras[start:end], fixed))
                bar.update(end - start)
                progress.advance(end - start)

            run_microbatched(len(cameras), None, step)
    dropped = torch.zeros_like(opacity, dtype=torch.bool)
    dropped[solid[ahead]] = True
    return dropped


def _in_front(scene: tuple[torch.Tensor, ...], centers: torch.Tensor, cameras: list[Camera], fixed=None) -> torch.Tensor:
    means, quats, scales, opacities = scene
    scale = min(1.0, VIEW_RES / max(cameras[0].width, cameras[0].height))
    width, height = max(1, round(cameras[0].width * scale)), max(1, round(cameras[0].height * scale))
    intrinsics = torch.from_numpy(np.stack([cam.K for cam in cameras], dtype=np.float32)).to(means.device)
    intrinsics[:, :2] *= scale
    poses = torch.from_numpy(np.stack([cam.c2w for cam in cameras], dtype=np.float32)).to(means.device)
    viewmats = torch.linalg.inv(poses)
    surfaces = median_depths(means, quats, scales, opacities, viewmats, intrinsics, width, height, fixed)
    return in_front_of_surfaces(centers, viewmats, intrinsics, surfaces, ratio=AHEAD, near=.05)


def _camera_groups(views: list[View], newest_only: bool) -> list[list[Camera]]:
    groups: dict[tuple[int, int], list[Camera]] = {}
    for camera in [Camera(view.c2w, view.K, view.width, view.height) for view in views] + _fan(views, newest_only):
        groups.setdefault((camera.width, camera.height), []).append(camera)
    return list(groups.values())


def _fan(views: list[View], newest_only: bool) -> list[Camera]:
    shifts = (
        np.array(
            [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
        * FAN_JITTER
    )
    walked_views = [view for view in views if not view.name.startswith(SWEEP_VIEW_PREFIX)]
    if newest_only:
        newest = max(_iteration(view.name) for view in walked_views)
        walked_views = [view for view in walked_views if _iteration(view.name) == newest]
    walked = np.stack([np.asarray(view.c2w)[:3, 3] for view in walked_views])
    swept = [np.asarray(view.c2w)[:3, 3] for view in views if view.name.startswith(SWEEP_VIEW_PREFIX)]
    groups = [np.unique(np.round(walked, 2), axis=0)]
    if swept:
        groups.append(np.unique(np.round(np.stack(swept), 2), axis=0))
    centers = np.concatenate([(group[:, None, :] + shifts[None]).reshape(-1, 3) for group in groups])
    half = FAN_RES / 2
    intrinsics = np.array([[half, 0, half], [0, half, half], [0, 0, 1]], dtype=np.float64)
    return [
        Camera(_pose(center, yaw, pitch), intrinsics, FAN_RES, FAN_RES)
        for center in centers
        for yaw in FAN_YAWS
        for pitch in FAN_PITCHES
    ]


def _iteration(name: str) -> int:
    match = re.match(rf"{ITERATION_VIEW_PREFIX}iter(\d+)_", name)
    return int(match.group(1)) if match else 0


def _pose(center: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    a, b = math.radians(yaw), math.radians(pitch)
    c2w = np.eye(4)
    yawed = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    pitched = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    c2w[:3, :3] = yawed @ pitched
    c2w[:3, 3] = center
    return c2w
