# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Pinhole cameras: rays, projection and normals."""

import numpy as np
import torch


def pixel_rays(intrinsics: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Return the ray of each pixel, with depth one."""
    ys, xs = torch.meshgrid(
        torch.arange(height, device=intrinsics.device, dtype=torch.float32) + 0.5,
        torch.arange(width, device=intrinsics.device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    return torch.stack(
        [
            (xs - intrinsics[0, 2]) / intrinsics[0, 0],
            (ys - intrinsics[1, 2]) / intrinsics[1, 1],
            torch.ones_like(xs),
        ],
        -1,
    )


def project(camera: torch.Tensor, intrinsics: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the pixel each point of camera space falls on."""
    z = camera[..., 2].clamp_min(1e-6)
    return (
        intrinsics[0, 0] * camera[..., 0] / z + intrinsics[0, 2],
        intrinsics[1, 1] * camera[..., 1] / z + intrinsics[1, 2],
    )


def ray_lengths(intrinsics: np.ndarray, height: int, width: int) -> np.ndarray:
    """Return the length of the ray of each pixel at depth one."""
    ys, xs = np.meshgrid(
        np.arange(height, dtype=np.float64) + 0.5,
        np.arange(width, dtype=np.float64) + 0.5,
        indexing="ij",
    )
    horizontal = (xs - intrinsics[0, 2]) / intrinsics[0, 0]
    vertical = (ys - intrinsics[1, 2]) / intrinsics[1, 1]
    return np.sqrt(1.0 + horizontal**2 + vertical**2)


def depth_normals(z_depth: np.ndarray | torch.Tensor, intrinsics: np.ndarray) -> torch.Tensor:
    """Return the surface normals of a depth map, facing the camera."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = z_depth.shape
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float64, device=device) + 0.5,
        torch.arange(w, dtype=torch.float64, device=device) + 0.5,
        indexing="ij",
    )
    depth = np.ascontiguousarray(z_depth) if isinstance(z_depth, np.ndarray) else z_depth
    z = torch.as_tensor(depth).to(device, torch.float64)
    valid = torch.isfinite(z) & (z > 0)
    points = torch.stack(
        (
            (xs - float(intrinsics[0, 2])) * z / float(intrinsics[0, 0]),
            (ys - float(intrinsics[1, 2])) * z / float(intrinsics[1, 1]),
            z,
        ),
        dim=-1,
    )

    dx = torch.zeros_like(points)
    dy = torch.zeros_like(points)
    x_pair = (valid[:, :-1] & valid[:, 1:]).unsqueeze(-1)
    y_pair = (valid[:-1] & valid[1:]).unsqueeze(-1)
    dx[:, :-1] = torch.where(x_pair, points[:, 1:] - points[:, :-1], 0)
    dx[:, -1] = torch.where(x_pair[:, -1], dx[:, -2], dx[:, -1])
    dy[:-1] = torch.where(y_pair, points[1:] - points[:-1], 0)
    dy[-1] = torch.where(y_pair[-1], dy[-2], dy[-1])

    normals = torch.cross(dx, dy, dim=-1)
    norm = torch.linalg.norm(normals, dim=-1)
    good = valid & torch.isfinite(norm) & (norm > 1e-8)
    normals = torch.where(good.unsqueeze(-1), normals / norm.unsqueeze(-1), 0)
    away = (normals * points).sum(dim=-1) > 0
    normals = torch.where(away.unsqueeze(-1), -normals, normals)
    return normals.to(torch.float32)
