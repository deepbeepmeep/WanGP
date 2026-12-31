# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Orb projections for the original twelve training cameras."""
import cv2
import torch
import torch.nn.functional as F
from typing import NamedTuple
from models.mundus.views import icosphere_rig, erp_pixel_grids, sample_panorama, pixel_centers, Rig
from shared.utils.phase_progress import check_abort

JPEG_PARAMS = (cv2.IMWRITE_JPEG_QUALITY, 95)


class RenderedView(NamedTuple):
    rgb: torch.Tensor
    depth: torch.Tensor


def depth_edges(distance, rtol=.1):
    padded = torch.cat([distance[:, -1:], distance, distance[:, :1]], dim=1)[None, None]
    high = F.max_pool2d(padded, 3, stride=1, padding=(1, 0))[0, 0]
    low = -F.max_pool2d(-padded, 3, stride=1, padding=(1, 0))[0, 0]
    return (high - low) / distance.clamp_min(1e-6) > rtol


def rgb_bytes(rgb):
    return (rgb.clamp(0, 1) * 255).round().to(torch.uint8)[..., [2, 1, 0]].cpu().numpy()


def render_views(source, count, fov):
    device = source.rgb.device
    rig = icosphere_rig(count, fov).to(device)
    size = max(64, (round(source.width * fov / 360) // 16) * 16)
    uv = pixel_centers(size, size, device)
    rho = (1 + ((uv - .5) / rig.intrinsics[0, 0, 0]).square().sum(-1)).sqrt()
    images = []
    for i in range(len(rig)):
        check_abort()
        camera = Rig(rig.extrinsics[i:i+1], rig.intrinsics[i:i+1], fov)
        grids = erp_pixel_grids(camera, size, source.height, source.width)
        rgb = sample_panorama(source.rgb.permute(2, 0, 1), grids)[0].permute(1, 2, 0)
        x, y = (grids[0] - .5).round().long().unbind(-1)
        z = source.distance[y.clamp_(0, source.height - 1), x.remainder_(source.width)] / rho
        images.append(RenderedView(rgb, z))
    return rig, images
