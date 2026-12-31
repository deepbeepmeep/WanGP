# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Side passages: how open the scene is to the left and right of the path."""

import torch

from models.mundus.dev.nav import constants
from models.mundus.dev.render.batching import MAX_BATCH, run_microbatched
from models.mundus.dev.render.cubemap import CubemapRenderer
from models.mundus.dev.render.frame import WalkDirection

Anchor = tuple[WalkDirection, float]


def lateral_anchors(reach: dict[WalkDirection, float]) -> list[Anchor]:
    """Return the points of the path a side move may start from."""
    anchors: list[Anchor] = [("POS_Z", 0.0)]
    for trunk, walked in reach.items():
        count = int(walked * constants.LATERAL_ANCHOR_SHARE / constants.LATERAL_SPACING + 1e-6)
        for index in range(1, count + 1):
            anchors.append((trunk, round(constants.LATERAL_SPACING * index, 6)))
    return anchors


def lateral_openings(
    renderer: CubemapRenderer,
    directions: list[WalkDirection],
    centres: list[list[float]],
    body_radius: float,
    margin: float,
    *,
    res: int = constants.LATERAL_PROBE_RES,
) -> torch.Tensor:
    """Return how far the camera could go in each direction from each point."""
    device = renderer.device
    cameras = []
    for direction in directions:
        rotation = renderer.frame.rig_rotation(direction)
        for centre in centres:
            pose = torch.eye(4)
            pose[:3, :3] = rotation
            pose[:3, 3] = torch.as_tensor(centre, dtype=torch.float32)
            cameras.append(renderer.base_c2w @ pose)
    c2w = torch.stack(cameras).to(device)
    intrinsics = renderer._scale_intrinsics(res, res).to(device)
    matrices = intrinsics.unsqueeze(0).expand(len(c2w), -1, -1).contiguous()
    depths: list[torch.Tensor] = []

    def step(start: int, end: int) -> None:
        rendered, alpha, _ = renderer._rasterize(c2w[start:end], matrices[start:end], res, res, render_mode="RGB+ED")
        band = slice(res // 2 - 2, res // 2 + 3)
        depth = rendered[:, band, :, 3]
        depths.append(torch.where(alpha[:, band, :, 0] >= 0.5, depth, torch.full_like(depth, float("inf"))))

    with torch.no_grad():
        run_microbatched(len(c2w), None, step, limit=renderer._safe_face_batch(None, MAX_BATCH))
    depth = torch.cat(depths)
    tangent = (torch.arange(res, device=device) + 0.5 - intrinsics[0, 2]) / intrinsics[0, 0]
    inside = (depth * tangent.abs()).le(body_radius) & torch.isfinite(depth)
    hit = torch.where(inside, depth, torch.full_like(depth, float("inf"))).flatten(1).amin(1)
    free = torch.where(torch.isfinite(hit), (hit - margin).clamp_min(0.0), torch.full_like(hit, constants.LATERAL_FAR))
    return free.reshape(len(directions), len(centres)).cpu()
