# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Turning a completed panorama into training views and points."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from models.mundus.dev.depth.types import DepthResult
from models.mundus.dev.render.faces import CUBE_FACES
from models.mundus.dev.render.pinhole import depth_normals
from models.mundus.dev.train import constants
from models.mundus.dev.train.corpus import ITERATION_VIEW_PREFIX, View
from models.mundus.dev.train.faces import (
    camera_ray_directions,
    prepare_depth_result,
    prepare_face,
    smooth_by_route,
    validate_pinhole,
)
from models.mundus.dev.train.layers import (
    AugmentResult,
    FaceLayers,
    FacePaths,
    InvalidEmissionError,
    IterationViews,
    PreparedFace,
    RoutedDepth,
    route_depth,
)
from models.mundus.dev.train.rigid import rotate_rows, unproject_pixels

FACE_ORDER = tuple(face.name for face in CUBE_FACES)


@dataclass(frozen=True, slots=True)
class EmittedFace:
    """The points and the view of one cube face."""

    points: torch.Tensor
    colors: torch.Tensor
    normals: torch.Tensor
    incidence: torch.Tensor
    layer: FaceLayers
    result: AugmentResult


@torch.no_grad()
def build_iteration_views(
    face_paths: dict[str, FacePaths],
    depth_result: DepthResult,
    iter_tag: str,
) -> IterationViews:
    """Return the views and points of the six faces of a move."""
    if tuple(face_paths) != FACE_ORDER:
        raise InvalidEmissionError(f"face_paths must have order {FACE_ORDER}")
    device = depth_result.composed_z_depth.device
    faces = [prepare_face(face_paths[name], name, device) for name in FACE_ORDER]
    h, w = faces[0].current_depth.shape
    if h != w:
        raise InvalidEmissionError(f"cube faces must be square, got {h}x{w}")
    intrinsics = faces[0].K
    for face in faces[1:]:
        if face.current_depth.shape != (h, w) or not np.array_equal(face.K, intrinsics):
            raise InvalidEmissionError("all cube faces must have identical resolution and intrinsics")
    validate_pinhole(intrinsics)
    depth, observed, proposal, sky = prepare_depth_result(depth_result, faces, h, w)
    proposal_normal = depth_result.proposal_normal_world.detach()
    if tuple(proposal_normal.shape) != (6, h, w, 3):
        raise InvalidEmissionError(f"proposal normals must have shape (6, {h}, {w}, 3)")
    ray_unit = _rays(h, w, intrinsics.tobytes()).to(device)
    layers = [
        route_depth(face, depth[index], observed[index], proposal[index], sky[index])
        for index, face in enumerate(faces)
    ]
    with ThreadPoolExecutor(max_workers=len(layers)) as pool:
        smoothed = list(pool.map(_smoothed, layers))
    emitted = [
        _emit_face(face, layer, smooth, proposal_normal[index], ray_unit, iter_tag=iter_tag)
        for index, (face, layer, smooth) in enumerate(zip(faces, layers, smoothed, strict=True))
    ]
    face_layers = [face.layer for face in emitted]
    return IterationViews(
        faces=[face.result for face in emitted],
        views=_host_views(face_layers),
        layers=face_layers,
        positions=torch.cat([face.points for face in emitted]),
        colors=torch.cat([face.colors for face in emitted]),
        normals=torch.cat([face.normals for face in emitted]),
        incidence=torch.cat([face.incidence for face in emitted]),
    )


@lru_cache(maxsize=1)
def _rays(h: int, w: int, matrix: bytes) -> torch.Tensor:
    intrinsics = np.frombuffer(matrix, dtype=np.float64).reshape(3, 3)
    return torch.from_numpy(camera_ray_directions(h, w, intrinsics))


def _smoothed(layer: RoutedDepth) -> np.ndarray:
    routes = (layer.generated_valid.cpu().numpy(), layer.support.cpu().numpy())
    return smooth_by_route(layer.depth.cpu().numpy(), routes, constants.EMIT_NORMAL_SMOOTH_PX)


def _emit_face(
    face: PreparedFace,
    layer: RoutedDepth,
    smoothed: np.ndarray,
    estimated: torch.Tensor,
    ray_unit: torch.Tensor,
    *,
    iter_tag: str,
) -> EmittedFace:
    rotation = face.c2w[:3, :3]
    derived_camera = depth_normals(smoothed, face.K).to(ray_unit.device)
    normal_world = rotate_rows(derived_camera, rotation)
    square = estimated * estimated
    use_estimated = layer.generated_valid & (((square[..., 0] + square[..., 1]) + square[..., 2]).sqrt() > 0.5)
    normal_world = torch.where(use_estimated[..., None], estimated.double(), normal_world)
    valid = layer.generated
    image_name = f"{ITERATION_VIEW_PREFIX}{iter_tag}_{face.name}.png"
    values = layer.depth[valid]
    depth_range = (float(values.min()), float(values.max())) if values.numel() else (0.0, 0.0)
    product = derived_camera * ray_unit
    return EmittedFace(
        points=unproject_pixels(layer.depth, valid, face.K, face.c2w),
        colors=face.generated[valid],
        normals=normal_world[valid].float(),
        incidence=((product[..., 0] + product[..., 1]) + product[..., 2]).abs()[valid].float(),
        layer=FaceLayers(
            image_name,
            face.c2w,
            face.K,
            face.generated,
            layer.depth,
            valid,
            face.island,
        ),
        result=AugmentResult(face.name, depth_range),
    )


def _host_views(layers: list[FaceLayers]) -> list[View]:
    device = layers[0].generated.device
    on_gpu = device.type == "cuda"
    pixels = torch.empty((len(layers), *layers[0].generated.shape), dtype=torch.uint8, device="cpu")
    depths = torch.empty((len(layers), *layers[0].depth.shape), dtype=torch.float32, device="cpu")
    for index, layer in enumerate(layers):
        pixels[index].copy_(layer.generated, non_blocking=True)
        depths[index].copy_(layer.depth, non_blocking=True)
    if on_gpu:
        torch.cuda.current_stream(device).synchronize()
    return [
        View(
            layer.image_name,
            np.asarray(layer.c2w, dtype=np.float32),
            np.asarray(layer.K, dtype=np.float32),
            pixels[index],
            depths[index],
        )
        for index, layer in enumerate(layers)
    ]
