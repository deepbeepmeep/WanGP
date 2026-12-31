# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""How much a move would uncover, measured on the splats before it is made."""

from typing import TypedDict

import numpy as np
import torch
from scipy import ndimage

from models.mundus.dev.generate.erp import roll_for_fill
from models.mundus.dev.mask.stitch import stitch_fill_mask
from models.mundus.dev.nav import constants
from models.mundus.dev.nav.clearance import blocked_stretches, crossing, land
from models.mundus.dev.render.batching import MAX_BATCH, run_microbatched
from models.mundus.dev.render.cubemap import CubemapRenderer
from models.mundus.dev.render.erp import stitch_cubemap_fields
from models.mundus.dev.render.faces import CUBE_FACES, euler_rotation
from models.mundus.dev.render.frame import WalkDirection
from models.mundus.dev.render.types import RenderBundle

__all__ = [
    "Risks",
    "blocked_stretches",
    "camera_height",
    "candidate_increments",
    "land",
    "parallax_risks",
    "parallax_step",
]


class Risks(TypedDict):
    """What limits a move: the holes it opens and what it bumps into."""

    parallax_risk: float
    mass_risk: float
    clearance_risk: float
    clearance_step: float
    clearance_blocked: list[tuple[float, float]]


def candidate_increments() -> list[float]:
    """Return the lengths of move that are tried."""
    count = round(constants.NOMINAL_STEP / constants.PARALLAX_GRID)
    return [round(constants.PARALLAX_GRID * k, 2) for k in range(1, count + 1)]


def camera_height(radial_erp: torch.Tensor) -> float:
    """Return the height of the camera above what is below it."""
    radial = radial_erp[0] if radial_erp.ndim == 3 else radial_erp
    rows = max(4, radial.shape[0] // 64)
    return float(radial[-rows:, :].float().median())


def parallax_risks(
    renderer: CubemapRenderer,
    direction: WalkDirection,
    accumulated_tz: float,
    deltas: list[float],
    anchor: list[float] | None = None,
    *,
    res: int = constants.PARALLAX_RENDER_RES,
    camera_height_value: float = 1.0,
) -> tuple[list[float], list[float], list[float]]:
    """Return, for each length, the largest hole, all the holes, and how much of the view is inside something."""
    device = renderer.device
    deltas = [0.0, *deltas]
    c2w = _cameras(renderer, direction, accumulated_tz, deltas, anchor)
    intrinsics = renderer._scale_intrinsics(res, res).to(device).unsqueeze(0).expand(len(c2w), -1, -1).contiguous()
    renders: list[torch.Tensor] = []
    coverages: list[torch.Tensor] = []

    def step(start: int, end: int) -> None:
        rendered, alpha, _ = renderer._rasterize(c2w[start:end], intrinsics[start:end], res, res, render_mode="RGB+ED")
        renders.append(rendered)
        coverages.append(alpha[..., 0])

    with torch.no_grad():
        run_microbatched(len(c2w), None, step, limit=renderer._safe_face_batch(None, MAX_BATCH))
    rendered = torch.cat(renders)
    alphas = torch.cat(coverages)
    faces = len(CUBE_FACES)
    principal, total, embedded = [], [], []
    pitch = (0.5 - (np.arange(res) + 0.5) / res) * np.pi
    sin_down = np.sin(-pitch)[:, None]
    cos_pitch = np.cos(pitch)[:, None]
    looking_down = np.broadcast_to(pitch[:, None] < 0, (res, 2 * res))
    head = constants.CLEARANCE_BODY_RATIO * camera_height_value
    leg_height = constants.CLEARANCE_LEG_HEIGHT_RATIO * camera_height_value
    leg_reach = constants.CLEARANCE_LEG_REACH_RATIO * camera_height_value
    for k, delta in enumerate(deltas):
        block = slice(k * faces, (k + 1) * faces)
        with torch.no_grad():
            (depth_erp, alpha_erp), _ = stitch_cubemap_fields(
                (rendered[block, ..., 3:4].permute(0, 3, 1, 2), alphas[block][:, None]),
                ("bilinear", "bilinear"),
                c2w[block],
                intrinsics[block],
                res,
            )
        bundles = [
            RenderBundle(
                rgb=rendered[i, ..., :3].cpu().numpy(),
                alpha=alphas[i].cpu().numpy(),
                depth=rendered[i, ..., 3].double().cpu().numpy(),
                c2w=c2w[i].cpu().numpy().astype(np.float64),
                K=intrinsics[i].cpu().numpy().astype(np.float64),
            )
            for i in range(block.start, block.stop)
        ]
        hole, _, _ = stitch_fill_mask(bundles, res, device=device)
        _, rolled_hole, roll_px = roll_for_fill(torch.zeros((*hole.shape, 3), device=device), hole)
        mask = rolled_hole.cpu().numpy().astype(bool)
        depth = np.roll(depth_erp[0].cpu().numpy(), -roll_px, axis=1)
        alpha = np.roll(alpha_erp[0].cpu().numpy(), -roll_px, axis=1)
        valid = ~mask & (alpha >= constants.PARALLAX_ALPHA_VALID) & np.isfinite(depth) & (depth > 1e-4)
        opaque = (alpha > 0.5) & np.isfinite(depth) & (depth > 0)
        legs = looking_down & (depth * cos_pitch < leg_reach) & (camera_height_value - depth * sin_down > leg_height)
        embedded.append(float(np.mean(opaque & ((depth < head) | legs))))
        if not mask.any() or not valid.any():
            principal.append(0.0)
            total.append(0.0)
            continue
        nearest = np.clip(_nearest_support_depth(valid, depth), 1e-4, None)
        parallax = np.clip(delta / nearest, 0.0, constants.PARALLAX_CLIP)
        principal.append(float(np.mean(_largest_component(mask) * parallax)))
        total.append(float(np.mean(mask * parallax)))
    baseline = embedded[0]
    return principal[1:], total[1:], [max(value - baseline, 0.0) for value in embedded[1:]]


def parallax_step(
    renderer: CubemapRenderer,
    direction: WalkDirection,
    accumulated_tz: float,
    anchor: list[float] | None = None,
    camera_height_value: float | None = None,
) -> tuple[float, float, Risks]:
    """Return the longest step the holes allow, the longest the obstacles allow, and the risks."""
    deltas = candidate_increments()
    principal, total, embedded = parallax_risks(
        renderer,
        direction,
        accumulated_tz,
        deltas,
        anchor,
        camera_height_value=camera_height_value or 1.0,
    )
    step_principal, risk_principal = crossing(deltas, principal, constants.PARALLAX_LIMIT)
    step_total, risk_total = crossing(deltas, total, constants.PARALLAX_MASS_LIMIT)
    blocked = blocked_stretches(deltas, embedded)
    step_clear = land(deltas[-1], blocked)
    risk_clear = max(embedded) / constants.CLEARANCE_MAX_FRACTION
    return (
        min(step_principal, step_total),
        step_clear,
        {
            "parallax_risk": risk_principal,
            "mass_risk": risk_total,
            "clearance_risk": risk_clear,
            "clearance_step": step_clear,
            "clearance_blocked": blocked,
        },
    )


def _cameras(
    renderer: CubemapRenderer,
    direction: WalkDirection,
    accumulated_tz: float,
    deltas: list[float],
    anchor: list[float] | None,
) -> torch.Tensor:
    walk_yaw = renderer.frame.rig_rotation(direction)
    cameras = []
    for delta in deltas:
        translation = torch.tensor(renderer.frame.translation(direction, accumulated_tz + delta), dtype=torch.float32)
        if anchor is not None:
            translation = translation + torch.as_tensor(anchor, dtype=torch.float32)
        for face in CUBE_FACES:
            pose = torch.eye(4)
            pose[:3, :3] = walk_yaw @ euler_rotation(face.pitch, face.yaw, 0.0)
            pose[:3, 3] = translation
            cameras.append(renderer.base_c2w @ pose)
    return torch.stack(cameras).to(renderer.device)


def _nearest_support_depth(valid: np.ndarray, depth: np.ndarray) -> np.ndarray:
    width = valid.shape[1]
    tiled_valid = np.concatenate([valid, valid, valid], axis=1)
    tiled_depth = np.concatenate([depth, depth, depth], axis=1)
    indices = np.empty((2, *tiled_valid.shape), dtype=np.int32)
    ndimage.distance_transform_edt(~tiled_valid, return_distances=False, return_indices=True, indices=indices)
    return tiled_depth[indices[0], indices[1]][:, width : 2 * width]


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels = np.empty(mask.shape, dtype=np.int32)
    ndimage.label(mask, output=labels)
    sizes = np.bincount(labels.ravel())[1:]
    if not sizes.size:
        return np.zeros_like(mask)
    return labels == int(np.argmax(sizes)) + 1
