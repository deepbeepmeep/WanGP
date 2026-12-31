# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Turning the geometry of the first panorama into the first training views and points."""

from typing import Final

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from models.mundus.surface import Geometry as OrbOutput
from models.mundus.dev.found.projection import depth_edges, render_views
from models.mundus.dev.found.projection import JPEG_PARAMS, rgb_bytes
from torch import Tensor
from models.mundus.views import erp_directions

from models.mundus.dev.depth.sky.edge import edge_sky_depth
from models.mundus.dev.found.geometry import FounderGeometry
from models.mundus.dev.render.pinhole import ray_lengths
from models.mundus.dev.train.corpus import TrainingCorpus, View, make_view
from models.mundus.dev.train.reservoir import founder_reservoir
from models.mundus.dev.errors import NoSurfaceError, ReconstructionError
from models.mundus.surface import Geometry

FOUNDER_VIEWS: Final = 12
FOUNDER_FOV_DEG: Final = 100.0
ORB_TO_SCENE: Final = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
SKY_PRESENT_RATIO: Final = 0.001


@torch.inference_mode(False)
@torch.no_grad()
def found_scene(geometry: Geometry) -> TrainingCorpus:
    """Return the training data of the first panorama: twelve views, a set of points and the surface they lie on.

    The scene is scaled so that the median distance is about one; the scale is kept to give metres back at the end.
    """
    sky = geometry.sky_mask
    has_sky = float(sky.float().mean()) > SKY_PRESENT_RATIO
    valid = geometry.valid & torch.isfinite(geometry.distance) & (geometry.distance > 0)
    if not valid.any():
        raise NoSurfaceError
    distance = torch.where(valid, geometry.distance.float(), 0.0)
    if has_sky:
        distance = torch.where(sky, edge_sky_depth(geometry.distance, valid), distance)
    source = OrbOutput(rgb=geometry.rgb, mask=valid, distance=distance, sky_mask=sky)
    keep = valid & ~depth_edges(distance)
    if has_sky:
        keep |= sky
    keep &= _uniform_sampling(source.height, source.width, distance.device)
    positions, scale = _normalized_positions(source, keep)
    views = _founder_views(source, scale)
    founder = FounderGeometry(source, scale, has_sky)
    colors = (source.rgb[keep].clamp(0, 1) * 255).round().to(torch.uint8)
    return TrainingCorpus(views, founder_reservoir(founder.radial, positions, colors), founder)


def _uniform_sampling(height: int, width: int, device: torch.device) -> Tensor:
    pitch = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) / height * torch.pi - torch.pi / 2
    stride = torch.round(1.0 / torch.cos(pitch).clamp_min(1e-3)).clamp_min(1).long()
    return (torch.arange(width, device=device)[None, :] % stride[:, None]) == 0


def _normalized_positions(source: OrbOutput, keep: Tensor) -> tuple[np.ndarray, float]:
    points = erp_directions(source.width, source.height, keep.device)[keep] * source.distance[keep][:, None]
    if not len(points):
        raise NoSurfaceError
    positions = points.cpu().numpy() @ ORB_TO_SCENE.T
    median = float(np.median(np.linalg.norm(positions, axis=1)))
    scale = 1.0 if abs(median - 1.0) <= 0.10 else 1.0 / median
    positions *= scale
    return positions.astype(np.float32), scale


def _founder_views(source: OrbOutput, scale: float) -> list[View]:
    rig, rendered = render_views(source, FOUNDER_VIEWS, FOUNDER_FOV_DEG)
    size = rendered[0].depth.shape[0]
    intrinsics = rig.intrinsics[0].cpu().numpy().copy()
    intrinsics[:2] *= size
    lengths = ray_lengths(intrinsics, size, size)
    left, _, right = np.linalg.svd(rig.rotations.cpu().numpy().astype(np.float64))
    views: list[View] = []
    for index, (view, rotation) in enumerate(zip(rendered, left @ right, strict=True)):
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = ORB_TO_SCENE @ rotation.T
        depth = _depth_target(view.depth, lengths, scale)
        views.append(make_view(f"{index:03d}.jpg", c2w, intrinsics, _jpeg_pixels(view.rgb), depth))
    return views


def _depth_target(z_depth: Tensor, lengths: np.ndarray, scale: float) -> np.ndarray:
    padded = F.pad(z_depth[None, None], (1, 1, 1, 1), mode="replicate")
    high = F.max_pool2d(padded, 3, stride=1)[0, 0]
    low = -F.max_pool2d(-padded, 3, stride=1)[0, 0]
    edges = (high - low) / z_depth.clamp_min(1e-6) > 0.1
    radial = z_depth.masked_fill(edges, 0).cpu().numpy() * lengths.astype(np.float32)
    return (radial * np.float32(scale) / lengths).astype(np.float32)


def _jpeg_pixels(rgb: Tensor) -> np.ndarray:
    encoded, buffer = cv2.imencode(".jpg", rgb_bytes(rgb), JPEG_PARAMS)
    if not encoded:
        raise ReconstructionError("could not encode a view of the panorama")
    pixels = cv2.imdecode(buffer, cv2.IMREAD_COLOR_RGB)
    if pixels is None:
        raise ReconstructionError("could not decode a view of the panorama")
    return pixels
