# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Depth of a completed panorama: known where it was seen, predicted where it was painted, extended over the sky."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from models.mundus.dev.found.projection import depth_edges
from torch import Tensor

from models.mundus.dev.depth import constants
from models.mundus.dev.depth.fusion import estimate_radial_erp
from models.mundus.dev.depth.geometry import stitch_faces
from models.mundus.dev.depth.sky.edge import edge_sky_depth
from models.mundus.dev.depth.types import (
    MIN_DEPTH,
    DepthEstimationError,
    DepthInputError,
    DepthResult,
    RouteMasks,
    TrustedFaces,
)
from models.mundus.dev.render.erp import sample_erp_nearest
from models.mundus.dev.render.pinhole import pixel_rays

if TYPE_CHECKING:
    from models.mundus.dev.depth.stage import DepthStage


def estimate_depth(
    generated_erp: Tensor,
    sky_mask: Tensor,
    generated_mask: Tensor,
    trusted: TrustedFaces,
    stage: DepthStage,
    *,
    device: torch.device | str = "cuda",
) -> DepthResult:
    """Return the depth of a completed panorama on the six cube faces, and where each pixel's depth comes from."""
    device = torch.device(device)
    generated_erp = generated_erp.to(device=device, dtype=torch.float32)
    sky_mask = sky_mask.to(device=device, dtype=torch.bool)
    generated_mask = generated_mask.to(device=device, dtype=torch.bool)
    trusted = TrustedFaces(
        trusted.z_depth.to(device=device, dtype=torch.float32),
        trusted.anchor_depth.to(device=device, dtype=torch.float32),
        trusted.valid.to(device=device, dtype=torch.bool),
        trusted.c2w.to(device=device, dtype=torch.float32),
        trusted.intrinsics.to(device=device, dtype=torch.float32),
    )
    _validate_inputs(generated_erp, generated_mask, trusted)
    if sky_mask.shape != generated_erp.shape[-2:]:
        raise DepthInputError("sky_mask must match generated_erp spatial shape")
    erp_shape = (generated_erp.shape[1], generated_erp.shape[2])
    radial_faces, directions, ray_norms = _face_rays(trusted)
    stitched, stitched_valid = stitch_faces(radial_faces, trusted.valid, trusted.c2w, trusted.intrinsics, erp_shape)
    generated_mask_erp = stitch_faces(
        torch.ones_like(radial_faces),
        generated_mask,
        trusted.c2w,
        trusted.intrinsics,
        erp_shape,
    )[1]
    condition_valid = _erp_condition_valid(stitched_valid, generated_mask_erp)
    condition = torch.where(condition_valid, stitched, torch.zeros_like(stitched))
    radial_erp, overlap_mad, view_count, normal_erp = estimate_radial_erp(
        generated_erp,
        condition,
        condition_valid,
        sky_mask,
        stage,
        device=device,
    )
    edges = depth_edges(radial_erp)
    face_sky = torch.stack([sample_erp_nearest(sky_mask, direction) for direction in directions])
    sky_route = generated_mask & face_sky
    sky_erp = None
    if bool(sky_route.any()):
        existing_sky = sky_mask & ~generated_mask_erp & stitched_valid
        sky_erp = edge_sky_depth(radial_erp, ~sky_mask, stitched, existing_sky)

    composed = torch.full_like(trusted.z_depth, float("nan"))
    proposal_normal = torch.zeros((*trusted.z_depth.shape, 3), dtype=torch.float32, device=device)
    observed_route = trusted.valid & ~generated_mask
    proposal_route = torch.zeros_like(trusted.valid)
    for index, direction in enumerate(directions):
        proposal = sample_erp_nearest(radial_erp, direction)
        observed = observed_route[index]
        surface = generated_mask[index] & ~face_sky[index] & ~sample_erp_nearest(edges, direction)
        if bool((surface & (~torch.isfinite(proposal) | (proposal <= MIN_DEPTH))).any()):
            raise DepthEstimationError(f"face {index} has invalid generated surface proposals")
        composed[index, observed] = trusted.z_depth[index, observed]
        composed[index, surface] = proposal[surface] / ray_norms[index][surface]
        proposal_normal[index][surface] = sample_erp_nearest(normal_erp, direction)[surface]
        proposal_route[index] = surface
        generated_sky = sky_route[index]
        if sky_erp is not None and bool(generated_sky.any()):
            radial = sample_erp_nearest(sky_erp, direction)
            composed[index, generated_sky] = radial[generated_sky] / ray_norms[index][generated_sky]
    return DepthResult(
        composed_z_depth=composed,
        routes=RouteMasks(observed_route, proposal_route, sky_route),
        sky_mask=sky_mask,
        generated_mask=generated_mask,
        generated_mask_erp=generated_mask_erp,
        radial_erp=radial_erp,
        proposal_normal_world=proposal_normal,
        overlap_mad=overlap_mad,
        view_count=view_count,
    )


def _face_rays(trusted: TrustedFaces) -> tuple[Tensor, Tensor, list[Tensor]]:
    height, width = trusted.z_depth.shape[-2:]
    radial_faces, directions, ray_norms = [], [], []
    for index in range(len(trusted.z_depth)):
        rays = pixel_rays(trusted.intrinsics[index], height, width)
        ray_norm = rays.norm(dim=-1)
        ray_norms.append(ray_norm)
        radial_faces.append(trusted.anchor_depth[index] * ray_norm)
        world = torch.einsum("ij,hwj->hwi", trusted.c2w[index, :3, :3], rays)
        directions.append(world / world.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    return torch.stack(radial_faces), torch.stack(directions), ray_norms


def _erp_condition_valid(valid: Tensor, generated: Tensor) -> Tensor:
    clearance = max(1, round(generated.shape[0] * constants.CONDITION_CLEARANCE_RATIO))
    offsets = torch.arange(1 - clearance, clearance, device=generated.device)
    disk = (offsets[:, None] ** 2 + offsets[None, :] ** 2 < clearance**2).float()
    near = F.conv2d(generated.float()[None, None], disk[None, None], padding=clearance - 1)[0, 0] > 0.5
    return valid & ~generated & ~near


def _validate_inputs(generated_erp: Tensor, generated_mask: Tensor, trusted: TrustedFaces) -> None:
    if generated_erp.ndim != 3 or generated_erp.shape[0] != 3:
        raise DepthInputError(f"generated_erp must be (3, H, W), got {generated_erp.shape}")
    if generated_erp.shape[2] != 2 * generated_erp.shape[1]:
        raise DepthInputError("generated_erp must be a 2:1 ERP")
    if trusted.z_depth.ndim != 3:
        raise DepthInputError("trusted.z_depth must be (B, H, W)")
    if generated_mask.shape != trusted.z_depth.shape or trusted.valid.shape != trusted.z_depth.shape:
        raise DepthInputError("generated_mask and trusted.valid must match trusted.z_depth")
    if trusted.anchor_depth.shape != trusted.z_depth.shape:
        raise DepthInputError("trusted.anchor_depth must match trusted.z_depth")
    _validate_cameras(trusted)
    for depth in (trusted.z_depth, trusted.anchor_depth):
        if bool((trusted.valid & ~(torch.isfinite(depth) & (depth > MIN_DEPTH))).any()):
            raise DepthInputError("trusted.valid includes invalid depth")


def _validate_cameras(trusted: TrustedFaces) -> None:
    batch = trusted.z_depth.shape[0]
    intrinsics = trusted.intrinsics
    if trusted.c2w.shape != (batch, 4, 4) or intrinsics.shape != (batch, 3, 3):
        raise DepthInputError("trusted cameras must be (B, 4, 4) and intrinsics (B, 3, 3)")
    if not torch.isfinite(trusted.c2w).all() or not torch.isfinite(intrinsics).all():
        raise DepthInputError("trusted cameras must be finite")
    if bool((intrinsics[:, 0, 0] <= 0).any() or (intrinsics[:, 1, 1] <= 0).any()):
        raise DepthInputError("trusted camera focal lengths must be positive")
    expected = torch.zeros_like(intrinsics)
    expected[:, 0, 0] = intrinsics[:, 0, 0]
    expected[:, 1, 1] = intrinsics[:, 1, 1]
    expected[:, 0, 2] = intrinsics[:, 0, 2]
    expected[:, 1, 2] = intrinsics[:, 1, 2]
    expected[:, 2, 2] = 1
    if not torch.equal(intrinsics, expected):
        raise DepthInputError("trusted intrinsics must be exact PINHOLE matrices")
    rotations = trusted.c2w[:, :3, :3]
    identity = torch.eye(3, device=rotations.device).expand(batch, 3, 3)
    if not torch.allclose(rotations.transpose(1, 2) @ rotations, identity, atol=1e-4, rtol=0):
        raise DepthInputError("trusted camera rotations must be orthonormal")
    if not torch.allclose(torch.linalg.det(rotations), torch.ones(batch, device=rotations.device), atol=1e-4, rtol=0):
        raise DepthInputError("trusted camera rotations must be proper")
    centers = trusted.c2w[:, :3, 3].float()
    if not torch.allclose(centers, centers[:1].expand_as(centers), atol=1e-5, rtol=0):
        raise DepthInputError("trusted faces must share one camera center")
