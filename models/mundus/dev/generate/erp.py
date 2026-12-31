# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Operations on completed panoramas: closing the seam, mixing the sky, reading perspective faces."""

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..render.pinhole import pixel_rays
from ..render.types import InvalidRenderError, RenderBundle

SEAM_BAND_RATIO = 16 / 2048
SEAM_SMOOTH_RATIO = 8 / 2048
SKY_FEATHER_RATIO = 2 / 2048


def close_seam(erp: torch.Tensor) -> torch.Tensor:
    """Remove the step between the left and right edges of a panorama."""
    width = erp.shape[-1]
    band = max(2, round(SEAM_BAND_RATIO * width))
    sigma = max(1.0, SEAM_SMOOTH_RATIO * width)
    strip = torch.cat([erp[:, :, width - band :], erp[:, :, :band]], dim=-1)
    radius = math.ceil(3 * sigma)
    kernel = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, device=erp.device, dtype=erp.dtype) / sigma) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1, 1)
    profile = F.conv2d(F.pad(strip[:, None], (0, 0, radius, radius), mode="replicate"), kernel)[:, 0]
    weight = torch.arange(2 * band, device=erp.device, dtype=erp.dtype) / (2 * band - 1)
    line = profile[:, :, :1] * (1 - weight) + profile[:, :, -1:] * weight
    strip = strip - (profile - line)
    out = erp.clone()
    out[:, :, width - band :], out[:, :, :band] = strip[:, :, :band], strip[:, :, band:]
    return out.clamp(0, 1)


def compose_sky(guided: torch.Tensor, clean: torch.Tensor, sky: torch.Tensor) -> torch.Tensor:
    """Take the sky from one picture and everything else from another, with a soft border."""
    radius = max(1, round(SKY_FEATHER_RATIO * guided.shape[-1]))
    keep = sky.float()[None, None]
    keep = F.pad(F.pad(keep, (radius, radius, 0, 0), mode="circular"), (0, 0, radius, radius), mode="replicate")
    keep = -F.max_pool2d(-keep, 2 * radius + 1, 1)
    kernel = torch.exp(-2 * torch.linspace(-2, 2, 4 * radius + 1, device=guided.device) ** 2)
    kernel = kernel / kernel.sum()
    keep = F.conv2d(F.pad(keep, (2 * radius, 2 * radius, 0, 0), mode="circular"), kernel.view(1, 1, 1, -1))
    keep = F.conv2d(F.pad(keep, (0, 0, 2 * radius, 2 * radius), mode="replicate"), kernel.view(1, 1, -1, 1))[0]
    return keep * clean + (1 - keep) * guided


def sample_erp_wrap(pano: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Read a panorama along directions, across its seam."""
    if pano.ndim != 3 or pano.shape[0] != 3:
        raise InvalidRenderError("pano must have shape (3, H, W)")
    _, height, width = pano.shape
    pad = 2
    extended = torch.cat([pano[..., -pad:], pano, pano[..., :pad]], dim=-1)
    ext_width = width + 2 * pad
    yaw = torch.atan2(directions[..., 0], directions[..., 2])
    pitch = torch.asin(directions[..., 1].clamp(-1, 1))
    x = (yaw / (2 * torch.pi) + 0.5) * width + pad
    grid = torch.stack(
        [
            2 * x / ext_width - 1,
            (2 * pitch / torch.pi).clamp(-1 + 1 / height, 1 - 1 / height),
        ],
        dim=-1,
    )[None]
    return F.grid_sample(
        extended[None].float(),
        grid,
        mode="bilinear",
        align_corners=False,
    )[0]


def roll_for_fill(erp: torch.Tensor, hole: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Turn a panorama so that its seam falls where there is least to fill."""
    height, width = hole.shape
    column_holes = hole.float().sum(0)
    radius = max(width // 32, 8)
    band = F.conv1d(
        torch.cat([column_holes[-radius:], column_holes, column_holes[:radius]]).view(1, 1, -1),
        torch.ones(1, 1, 2 * radius + 1, device=hole.device) / (2 * radius + 1),
    )[0, 0]
    roll_px = int(torch.argmin(band))
    if float(band[0]) < 0.05 * height:
        roll_px = 0
    if roll_px:
        erp = torch.roll(erp, -roll_px, dims=1)
        hole = torch.roll(hole, -roll_px, dims=1)
    return erp, hole, roll_px


def erp_to_faces(bundles: list[RenderBundle], panorama: torch.Tensor) -> torch.Tensor:
    """Read the cube faces of a panorama."""
    outputs = []
    for bundle in bundles:
        height, width = bundle.rgb.shape[:2]
        intrinsics = torch.from_numpy(np.asarray(bundle.K)).float().to(panorama.device)
        rotation = torch.from_numpy(np.asarray(bundle.c2w)[:3, :3]).float().to(panorama.device)
        camera_dirs = pixel_rays(intrinsics, height, width)
        world_dirs = F.normalize(camera_dirs @ rotation.T, dim=-1)
        sampled = sample_erp_wrap(panorama, world_dirs)
        outputs.append(sampled)
    return torch.stack(outputs).to(torch.bfloat16)
