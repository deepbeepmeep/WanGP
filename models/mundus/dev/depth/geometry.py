# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The views the depth of a panorama is predicted on, and how they are put together."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from models.mundus.dev.depth import constants
from models.mundus.dev.depth.types import DepthEstimationError
from models.mundus.dev.render.faces import CUBE_FACES
from models.mundus.dev.render.pinhole import project

ViewSpec = tuple[str, np.ndarray, float]


def normalize(value: np.ndarray) -> np.ndarray:
    """Return a vector of length one."""
    return value / (np.linalg.norm(value) + 1e-9)


def view_specs() -> list[ViewSpec]:
    """Return the name, rotation and field of view of the 21 overlapping views."""
    down = np.array([0.0, 1.0, 0.0], np.float64)
    views: list[ViewSpec] = []
    for pitch_deg in (-35.0, 0.0, 35.0):
        pitch = np.deg2rad(pitch_deg)
        for yaw_deg in np.linspace(0, 360, 5, endpoint=False):
            yaw = np.deg2rad(yaw_deg)
            forward = normalize(
                np.array(
                    [
                        np.sin(yaw) * np.cos(pitch),
                        np.sin(pitch),
                        np.cos(yaw) * np.cos(pitch),
                    ]
                )
            )
            right = normalize(np.cross(down, forward))
            camera_down = np.cross(forward, right)
            rotation = np.stack([right, camera_down, forward]).astype(np.float32)
            views.append((f"ring_{len(views):03d}", rotation, 90.0))
    for face in CUBE_FACES:
        pitch, yaw = np.deg2rad([face.pitch, face.yaw])
        rx = np.array(
            [
                [1, 0, 0],
                [0, np.cos(pitch), -np.sin(pitch)],
                [0, np.sin(pitch), np.cos(pitch)],
            ],
            np.float32,
        )
        ry = np.array(
            [
                [np.cos(yaw), 0, np.sin(yaw)],
                [0, 1, 0],
                [-np.sin(yaw), 0, np.cos(yaw)],
            ],
            np.float32,
        )
        views.append((f"tilted100_{face.name}", (rx @ ry).T, 100.0))
    return views


def camera_rays_tensor(size: int, fov_deg: float, device: torch.device) -> Tensor:
    """Return the unit ray of each pixel of a square view."""
    coords = torch.arange(size, device=device, dtype=torch.float32) + 0.5 - size / 2
    focal = size / (2 * math.tan(math.radians(fov_deg) / 2))
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rays = torch.stack([xx / focal, yy / focal, torch.ones_like(xx)], dim=-1)
    return rays / rays.norm(dim=-1, keepdim=True)


def panorama_rays(height: int, width: int, device: torch.device | str) -> Tensor:
    """Return the unit ray of each pixel of a panorama."""
    pitch = ((torch.arange(height, dtype=torch.float64, device=device) + 0.5) / height - 0.5) * math.pi
    yaw = ((torch.arange(width, dtype=torch.float64, device=device) + 0.5) / width - 0.5) * 2 * math.pi
    sp, cp = torch.sin(pitch)[:, None], torch.cos(pitch)[:, None]
    sy, cy = torch.sin(yaw)[None, :], torch.cos(yaw)[None, :]
    return torch.stack([sy * cp, sp.expand(height, width), cy * cp], dim=-1).float()


def stitch_faces(
    values: Tensor,
    valid: Tensor,
    c2w: Tensor,
    intrinsics: Tensor,
    output_size: tuple[int, int],
) -> tuple[Tensor, Tensor]:
    """Put the distances of the cube faces on a panorama, and return where they are valid."""
    device = values.device
    height, width = output_size
    directions = panorama_rays(height, width, device)
    condition = torch.zeros((height, width), device=device)
    best_score = torch.full((height, width), -1.0, device=device)
    for radial, support_mask, pose, calibration in zip(values, valid, c2w, intrinsics, strict=True):
        rotation = pose.float()[:3, :3].to(device)
        camera = torch.einsum("hwj,jk->hwk", directions, rotation)
        forward = camera[..., 2]
        face_height, face_width = radial.shape
        pixel_x, pixel_y = project(camera, calibration.float().to(device))
        grid, visible = _sampling_grid(pixel_x, pixel_y, forward, face_height, face_width)
        support = F.grid_sample(support_mask.float()[None, None], grid, mode="bilinear", align_corners=True)[0, 0]
        sampled = F.grid_sample(
            torch.where(support_mask, radial, torch.zeros_like(radial))[None, None],
            grid,
            mode="bilinear",
            align_corners=True,
        )[0, 0] / support.clamp_min(1e-8)
        choose = visible & (support > 0.999) & torch.isfinite(sampled) & (sampled > 1e-4)
        choose &= forward > best_score
        condition = torch.where(choose, sampled, condition)
        best_score = torch.where(choose, forward, best_score)
    return condition, best_score >= 0


def project_and_fuse(
    prediction_z: Tensor | np.ndarray,
    views: list[ViewSpec],
    shape: tuple[int, int],
    device: torch.device,
    normals_world: Tensor | None = None,
) -> tuple[Tensor, ...]:
    """Fuse the depth of the views on a panorama by a weighted mean of its logarithm."""
    height, width = shape
    world_rays = panorama_rays(height, width, device)
    size = prediction_z.shape[-1]
    prediction = torch.as_tensor(prediction_z).to(device)
    rays_z_by_fov = {fov: camera_rays_tensor(size, fov, device)[..., 2] for fov in {view[2] for view in views}}
    if normals_world is not None:
        normals_world = normals_world.to(device, torch.float32)
    per_row = len(views) * width * 4 * 5
    rows = max(1, min(height, constants.FUSION_BAND_BYTES // per_row))
    parts = [
        _fuse_band(prediction, views, rays_z_by_fov, world_rays[start : start + rows], normals_world)
        for start in range(0, height, rows)
    ]
    return tuple(torch.cat(field) for field in zip(*parts, strict=True))


def _sampling_grid(
    pixel_x: Tensor,
    pixel_y: Tensor,
    forward: Tensor,
    height: int,
    width: int,
) -> tuple[Tensor, Tensor]:
    grid = torch.stack(
        [
            ((pixel_x - 0.5) / (width - 1) * 2 - 1).clamp(-1, 1),
            ((pixel_y - 0.5) / (height - 1) * 2 - 1).clamp(-1, 1),
        ],
        -1,
    )[None]
    visible = (forward > 0) & (pixel_x >= 0.5) & (pixel_x <= width - 0.5) & (pixel_y >= 0.5) & (pixel_y <= height - 0.5)
    return grid, visible


def _fuse_band(
    prediction: Tensor,
    views: list[ViewSpec],
    rays_z_by_fov: dict[float, Tensor],
    world_rays: Tensor,
    normals_world: Tensor | None,
) -> tuple[Tensor, ...]:
    height, width = world_rays.shape[:2]
    device = world_rays.device
    size = prediction.shape[-1]
    normal_sum = None
    if normals_world is not None:
        normal_sum = torch.zeros((height, width, 3), dtype=torch.float32, device=device)
    valid_stack = torch.full((len(views), height, width), torch.nan, dtype=torch.float32, device=device)
    weight_stack = torch.zeros_like(valid_stack)
    for index, (_, rotation, fov_deg) in enumerate(views):
        radial = (prediction[index] / rays_z_by_fov[fov_deg].clamp(min=1e-6)).to(torch.float32)
        camera = torch.einsum("hwj,jk->hwk", world_rays, torch.from_numpy(rotation.T).to(device))
        forward = camera[..., 2]
        focal = size / (2 * np.tan(np.deg2rad(fov_deg) / 2))
        pixel_x = focal * camera[..., 0] / forward.clamp(min=1e-6) + size / 2
        pixel_y = focal * camera[..., 1] / forward.clamp(min=1e-6) + size / 2
        grid, inside = _sampling_grid(pixel_x, pixel_y, forward, size, size)
        depth = F.grid_sample(radial[None, None], grid, align_corners=True)[0, 0]
        trusted = inside & torch.isfinite(depth) & (depth > 1e-5)
        valid_stack[index] = torch.where(trusted, depth, torch.nan)
        weight_stack[index] = torch.where(trusted, forward.clamp(0, 1).to(torch.float32) ** constants.FUSION_Z_POWER, 0)
        if normal_sum is not None and normals_world is not None:
            sampled = F.grid_sample(
                normals_world[index].permute(2, 0, 1)[None],
                grid,
                align_corners=True,
            )[0].permute(1, 2, 0)
            weight = weight_stack[index].clamp(min=constants.FUSION_WEIGHT_FLOOR)
            normal_sum += torch.where(trusted[..., None], sampled * weight[..., None], 0)
    finite = torch.isfinite(valid_stack)
    count = finite.sum(dim=0, dtype=torch.uint8)
    if bool((count == 0).any()):
        raise DepthEstimationError("ERP fusion has uncovered pixels")
    logs = valid_stack.log()
    weights = torch.where(finite, weight_stack.clamp(min=constants.FUSION_WEIGHT_FLOOR), 0)
    weight_sum = weights.sum(dim=0)
    if bool((weight_sum <= 0).any()):
        raise DepthEstimationError("ERP fusion has zero total weight")
    fused = torch.exp(torch.where(finite, logs * weights, 0).sum(dim=0) / weight_sum)
    center = _nanmedian_dim0(logs, finite)
    mad = _nanmedian_dim0((logs - center.unsqueeze(0)).abs(), finite)
    if normal_sum is None:
        return fused.float(), mad.float(), count
    return fused.float(), mad.float(), count, F.normalize(normal_sum, dim=-1)


def _nanmedian_dim0(values: Tensor, finite: Tensor) -> Tensor:
    ranked = torch.where(finite, values, torch.inf).sort(dim=0).values
    count = finite.sum(dim=0, dtype=torch.long)
    low = ranked.gather(0, ((count - 1) // 2).unsqueeze(0)).squeeze(0)
    high = ranked.gather(0, (count // 2).unsqueeze(0)).squeeze(0)
    return (low + high) / 2
