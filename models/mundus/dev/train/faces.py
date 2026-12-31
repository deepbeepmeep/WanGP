# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Checking and preparing the cube faces of a move."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from models.mundus.dev.train.layers import FacePaths, InvalidEmissionError, PreparedFace

if TYPE_CHECKING:
    from models.mundus.dev.depth.types import DepthResult


def smooth_by_route(depth: np.ndarray, routes: tuple[np.ndarray, ...], sigma: float) -> np.ndarray:
    """Blur a depth map inside each region, without mixing regions."""
    if sigma <= 0:
        return depth
    smoothed = depth.copy()
    for route in routes:
        if not route.any():
            continue
        weight = route.astype(np.float32)
        numerator = cv2.GaussianBlur(depth * weight, (0, 0), sigma)
        denominator = cv2.GaussianBlur(weight, (0, 0), sigma)
        inside = route & (denominator > 1e-3)
        smoothed[inside] = (numerator / np.maximum(denominator, 1e-6))[inside]
    return smoothed


def camera_ray_directions(h: int, w: int, intrinsics: np.ndarray) -> np.ndarray:
    """Return the unit ray of each pixel."""
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32) + 0.5, np.arange(w, dtype=np.float32) + 0.5, indexing="ij")
    rays = np.stack(
        [
            (xs - intrinsics[0, 2]) / intrinsics[0, 0],
            (ys - intrinsics[1, 2]) / intrinsics[1, 1],
            np.ones_like(xs),
        ],
        axis=-1,
    )
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def prepare_face(paths: FacePaths, name: str, device: torch.device) -> PreparedFace:
    """Check a face and move it to the card."""
    current = paths.bundle
    h, w = current.depth.shape
    generated = paths.generated.detach().clamp(0, 1)
    if tuple(generated.shape) != (3, h, w):
        raise InvalidEmissionError(f"{name}: generated must have shape (3, {h}, {w})")
    composed = np.asarray(paths.composed_mask)
    if composed.shape != (h, w) or composed.dtype != np.bool_:
        raise InvalidEmissionError(f"{name}: composed_mask must be bool ({h}, {w})")
    current_depth = np.asarray(current.depth, dtype=np.float32)
    if current_depth.shape != (h, w) or current.alpha.shape != (h, w):
        raise InvalidEmissionError(f"{name}: render bundle must match current resolution")
    return PreparedFace(
        name=name,
        K=np.asarray(current.K, dtype=np.float64),
        c2w=np.asarray(current.c2w, dtype=np.float64),
        current_depth=torch.from_numpy(current_depth).to(device),
        generated=generated.mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous().to(device),
        composed_mask=torch.from_numpy(composed).to(device),
        island=torch.from_numpy(np.asarray(paths.island)).to(device),
    )


def prepare_depth_result(
    result: DepthResult,
    faces: list[PreparedFace],
    h: int,
    w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Check the depth of the faces against what was generated."""
    tensors = (
        result.composed_z_depth,
        result.routes.observed,
        result.routes.proposal,
        result.routes.sky,
        result.generated_mask,
    )
    if any(tuple(t.shape) != (6, h, w) for t in tensors):
        raise InvalidEmissionError(f"depth result tensors must have shape (6, {h}, {w})")
    depth, observed, proposal, sky, generated = (tensor.detach() for tensor in tensors)
    if depth.dtype != torch.float32:
        raise InvalidEmissionError(f"composed_z_depth must be float32, got {depth.dtype}")
    if any(mask.dtype != torch.bool for mask in (observed, proposal, sky, generated)):
        raise InvalidEmissionError("depth route and generated masks must be bool")
    if not torch.equal(generated, torch.stack([face.composed_mask for face in faces]).to(generated.device)):
        raise InvalidEmissionError("DepthResult.generated_mask must equal the exact composed masks")
    return depth, observed, proposal, sky


def validate_pinhole(intrinsics: np.ndarray) -> None:
    """Refuse a calibration that is not a plain pinhole camera."""
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise InvalidEmissionError("face intrinsics must be a finite 3x3 matrix")
    expected = np.array(
        [
            [intrinsics[0, 0], 0, intrinsics[0, 2]],
            [0, intrinsics[1, 1], intrinsics[1, 2]],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    if not np.array_equal(intrinsics, expected) or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0:
        raise InvalidEmissionError("face intrinsics must be an exact PINHOLE matrix")
