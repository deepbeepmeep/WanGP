# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Predicting depth on overlapping views of a panorama and fusing them into one map."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from mmgp import runtime
from shared.utils.phase_progress import check_abort
import torch.nn.functional as F
from torch import Tensor

from models.mundus.dev.depth import constants
from models.mundus.dev.depth.geometry import camera_rays_tensor, project_and_fuse, view_specs
from models.mundus.dev.depth.types import DepthEstimationError, DepthInputError
from models.mundus.dev.render.erp import sample_erp_bilinear

if TYPE_CHECKING:
    from models.mundus.dev.depth.geometry import ViewSpec
    from models.mundus.dev.depth.stage import DepthStage


def estimate_radial_erp(
    generated_erp: Tensor,
    condition_radial: Tensor,
    condition_valid: Tensor,
    sky_mask: Tensor,
    stage: DepthStage,
    *,
    device: torch.device | str,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return the distance along each ray, how much the views disagree, how many cover it, and the surface normals."""
    device = torch.device(device)
    _validate_inputs(generated_erp, condition_radial, condition_valid, sky_mask)
    views = view_specs()
    view_size = generated_erp.shape[1]
    rgb_erp = generated_erp.to(device).clamp(0, 1).mul(255).round().permute(1, 2, 0)
    condition = condition_radial.to(device, torch.float32)
    fit = (condition_valid & ~sky_mask).to(device, torch.float32)
    radius = max(1, round(view_size * constants.CONDITION_EROSION_RADIUS_RATIO))
    minimum_support = max(1, round(view_size**2 * constants.MIN_VIEW_SUPPORT_RATIO))
    storage = _storage_device(device, len(views), view_size)
    rgb = torch.empty((len(views), 3, view_size, view_size), dtype=torch.float16, device=storage)
    shape = (len(views), view_size, view_size)
    depth = torch.zeros(shape, dtype=torch.float32, device=storage)
    mask = torch.zeros(shape, dtype=torch.bool, device=storage)
    rays_by_fov = {fov: camera_rays_tensor(view_size, fov, device) for fov in {view[2] for view in views}}
    for index, (_, rotation, fov_deg) in enumerate(views):
        check_abort()
        rays = rays_by_fov[fov_deg]
        directions = rays @ torch.as_tensor(rotation, device=device, dtype=torch.float32)
        image = sample_erp_bilinear(rgb_erp, directions)
        radial = sample_erp_bilinear(condition, directions)
        depth_z = radial * rays[..., 2]
        valid = _view_support(fit, directions, radial, depth_z, radius)
        if int(valid.sum()) < minimum_support:
            valid = _view_support(condition_valid.to(device, torch.float32), directions, radial, depth_z, radius)
            count = int(valid.sum())
            if count < minimum_support:
                raise DepthEstimationError(
                    f"view {index} has only {count} condition pixels; requires {minimum_support}",
                )
        rgb[index] = image.permute(2, 0, 1).div(255).to(rgb.dtype)
        depth[index] = torch.where(valid, depth_z, torch.zeros_like(depth_z))
        mask[index] = valid
        del rays, directions, image, radial, depth_z, valid

    del rgb_erp, condition, fit
    prediction = stage.run(rgb, depth, mask, [fov for _, _, fov in views]).to(device)
    normals = stage.last_normals
    stage.last_normals = None
    del rgb, depth, mask
    if tuple(prediction.shape) != shape:
        raise DepthEstimationError(f"depth output must have shape {shape}, got {tuple(prediction.shape)}")
    if not torch.isfinite(prediction).all() or bool((prediction <= 0).any()):
        raise DepthEstimationError("depth stage produced invalid depth")
    if normals is None or tuple(normals.shape) != (*shape, 3):
        raise DepthEstimationError(f"normals must have shape {(*shape, 3)}")
    normals_world = _rotate_normals(normals.to(device), views, rays_by_fov)
    del normals, rays_by_fov
    fused, overlap_mad, view_count, normal_erp = project_and_fuse(
        prediction,
        views,
        (condition_radial.shape[0], condition_radial.shape[1]),
        device,
        normals_world=normals_world,
    )
    del prediction, normals_world
    if not torch.isfinite(fused).all() or bool((fused <= 0).any()) or bool((view_count == 0).any()):
        raise DepthEstimationError("ERP fusion is incomplete")
    return fused, overlap_mad, view_count, normal_erp


def _rotate_normals(normals: Tensor, views: list[ViewSpec], rays_by_fov: Mapping[float, Tensor]) -> Tensor:
    normals_world = torch.empty_like(normals)
    for index, (_, rotation, fov_deg) in enumerate(views):
        rays = rays_by_fov[fov_deg]
        facing = (normals[index] * rays).sum(-1, keepdim=True) > 0
        oriented = torch.where(facing, -normals[index], normals[index])
        normals_world[index] = oriented @ torch.as_tensor(rotation, device=normals.device, dtype=torch.float32)
        del facing, oriented
    return normals_world


def _validate_inputs(
    generated_erp: Tensor,
    condition_radial: Tensor,
    condition_valid: Tensor,
    sky_mask: Tensor,
) -> None:
    if generated_erp.ndim != 3 or generated_erp.shape[0] != 3:
        raise DepthInputError(f"generated_erp must be (3, H, W), got {generated_erp.shape}")
    if generated_erp.shape[2] != 2 * generated_erp.shape[1]:
        raise DepthInputError("generated_erp must be a 2:1 ERP")
    if condition_radial.ndim != 2 or condition_radial.shape[1] != 2 * condition_radial.shape[0]:
        raise DepthInputError("condition_radial must be a 2:1 ERP")
    if condition_valid.shape != condition_radial.shape or sky_mask.shape != condition_radial.shape:
        raise DepthInputError("condition_valid and sky_mask must match condition_radial")


def _view_support(fit: Tensor, directions: Tensor, radial: Tensor, depth_z: Tensor, radius: int) -> Tensor:
    support = sample_erp_bilinear(fit, directions)
    valid = _erode((support > 0.999) & torch.isfinite(radial) & (radial > 1e-5), radius)
    return valid & torch.isfinite(depth_z) & (depth_z > 1e-5)


def _storage_device(device: torch.device, view_count: int, view_size: int) -> torch.device:
    if device.type != "cuda":
        return device
    needed = view_count * view_size**2 * (3 * 2 + 4 + 1)
    free = runtime.free_vram()
    return device if free >= needed + constants.DEPTH_RESIDENT_MARGIN_GIB * 2**30 else torch.device("cpu")


def _erode(valid: Tensor, radius: int) -> Tensor:
    invalid = (~valid).to(torch.float32)[None, None]
    grown = F.max_pool2d(invalid, 2 * radius + 1, stride=1, padding=radius)
    return grown[0, 0] <= 0
