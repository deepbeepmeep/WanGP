# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Directions and pixels of equirectangular panoramas."""

import torch
import torch.nn.functional as F

from models.mundus.dev.render.pinhole import project
from models.mundus.dev.render.types import InvalidRenderError


def erp_directions(height: int, width: int, device: torch.device | str) -> torch.Tensor:
    """Return the direction of each pixel."""
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) / width
    pitch = (ys - 0.5) * torch.pi
    yaw = (xs - 0.5) * 2 * torch.pi
    sp, cp = torch.sin(pitch)[:, None], torch.cos(pitch)[:, None]
    sy, cy = torch.sin(yaw)[None, :], torch.cos(yaw)[None, :]
    return torch.stack([sy * cp, sp.expand(height, width), cy * cp], dim=-1)


def directions_to_uv(directions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return where directions fall on a panorama, from 0 to 1."""
    yaw = torch.atan2(directions[..., 0], directions[..., 2])
    pitch = torch.asin(directions[..., 1].clamp(-1, 1))
    return yaw / (2 * torch.pi) + 0.5, pitch / torch.pi + 0.5


def erp_pixels(directions: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the row and column directions fall on."""
    u, v = directions_to_uv(directions)
    return torch.floor(v * height).long().clamp(0, height - 1), torch.floor(u * width).long().remainder(width)


def sample_erp_nearest(erp: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Read a panorama along directions, without interpolation."""
    y, x = erp_pixels(directions, *erp.shape[:2])
    return erp[y, x]


def sample_erp_bilinear(erp: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Read a panorama along directions, with interpolation across its seam."""
    u, v = directions_to_uv(directions)
    height, width = erp.shape[:2]
    x = u * width - 0.5
    y = (v * height - 0.5).clamp(0, height - 1)
    x0 = torch.floor(x).long().remainder(width)
    x1 = (x0 + 1).remainder(width)
    y0 = torch.floor(y).long()
    y1 = (y0 + 1).clamp_max(height - 1)
    wx = x - torch.floor(x)
    wy = y - torch.floor(y)
    if erp.ndim == 3:
        wx, wy = wx.unsqueeze(-1), wy.unsqueeze(-1)
    return (
        erp[y0, x0] * (1 - wx) * (1 - wy)
        + erp[y0, x1] * wx * (1 - wy)
        + erp[y1, x0] * (1 - wx) * wy
        + erp[y1, x1] * wx * wy
    )


def stitch_cubemap_fields(
    fields: tuple[torch.Tensor, ...],
    modes: tuple[str, ...],
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    erp_height: int,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Put maps of cube faces on a panorama, and return which pixels a face covers."""
    if not fields or len(fields) != len(modes):
        raise InvalidRenderError("fields and modes must be non-empty and have equal length")
    normalized = tuple(field[:, None] if field.ndim == 3 else field for field in fields)
    if any(field.ndim != 4 for field in normalized):
        raise InvalidRenderError("fields must have shape [F,H,W] or [F,C,H,W]")
    faces, _, face_height, face_width = normalized[0].shape
    if any(field.shape[0] != faces or field.shape[-2:] != (face_height, face_width) for field in normalized):
        raise InvalidRenderError("all fields must share face count and spatial shape")
    if c2w.shape != (faces, 4, 4) or intrinsics.shape != (faces, 3, 3):
        raise InvalidRenderError("camera tensors do not match field faces")

    device = normalized[0].device
    height = int(erp_height)
    width = 2 * height
    directions = erp_directions(height, width, device)

    c2w = c2w.to(device=device, dtype=torch.float32)
    intrinsics = intrinsics.to(device=device, dtype=torch.float32)
    outputs = tuple(
        torch.zeros((field.shape[1], height, width), device=device, dtype=field.dtype) for field in normalized
    )
    best = torch.full((height, width), -1.0, device=device)
    for index in range(faces):
        camera_dirs = torch.einsum("hwj,jk->hwk", directions, c2w[index, :3, :3])
        z = camera_dirs[..., 2]
        u, v = project(camera_dirs, intrinsics[index])
        valid = (z > 0) & (u >= -1) & (u <= face_width) & (v >= -1) & (v <= face_height) & (z > best)
        grid = torch.stack(
            [
                (u / (face_width - 1) * 2 - 1).clamp(-1, 1),
                (v / (face_height - 1) * 2 - 1).clamp(-1, 1),
            ],
            dim=-1,
        )[None]
        sampled = tuple(
            F.grid_sample(
                field[index : index + 1],
                grid,
                mode=mode,
                align_corners=True,
            )[0]
            for field, mode in zip(normalized, modes, strict=True)
        )
        outputs = tuple(torch.where(valid[None], value, output) for output, value in zip(outputs, sampled, strict=True))
        best = torch.where(valid, z, best)
    return outputs, best >= 0
