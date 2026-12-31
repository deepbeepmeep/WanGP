# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The depth of flat splats, which are discs on the surfaces of the scene."""

import torch

DISC_CHUNK = 1 << 22
DISC_FLATNESS = 0.5
PLANE_COVERAGE = 0.5


def disc_depth(
    splats: torch.nn.ParameterDict,
    ids: torch.Tensor,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return where the ray of each pixel meets the disc it sees, and whether it does."""
    disc = torch.zeros(ids.shape, device=ids.device)
    hit = torch.zeros(ids.shape, dtype=torch.bool, device=ids.device)
    camera, row, col = torch.nonzero(ids >= 0, as_tuple=True)
    for start in range(0, len(camera), DISC_CHUNK):
        block = slice(start, start + DISC_CHUNK)
        view, rows, cols = camera[block], row[block], col[block]
        index = ids[view, rows, cols].long()
        means = splats["means"][index]
        axes, sigmas = _sorted_axes(splats, index)
        normal = axes[..., 0]
        camera_k = intrinsics[view]
        ray = torch.stack(
            [
                (cols + 0.5 - camera_k[:, 0, 2]) / camera_k[:, 0, 0],
                (rows + 0.5 - camera_k[:, 1, 2]) / camera_k[:, 1, 1],
                torch.ones_like(camera_k[:, 0, 0]),
            ],
            -1,
        )
        ray = (c2w[view, :3, :3] @ ray[..., None])[..., 0]
        origin = c2w[view, :3, 3]
        depth = ((means - origin) * normal).sum(-1) / (ray * normal).sum(-1)
        offset = origin + depth[:, None] * ray - means
        radius_sq = ((offset * axes[..., 1]).sum(-1) / sigmas[:, 1]) ** 2
        radius_sq = radius_sq + ((offset * axes[..., 2]).sum(-1) / sigmas[:, 2]) ** 2
        flat = sigmas[:, 0] < DISC_FLATNESS * sigmas[:, 1]
        valid = flat & (radius_sq <= 9.0) & (depth > 0) & torch.isfinite(depth)
        disc[view[valid], rows[valid], cols[valid]] = depth[valid]
        hit[view[valid], rows[valid], cols[valid]] = True
    return disc, hit


def plane_features(splats: torch.nn.ParameterDict, c2w: torch.Tensor) -> torch.Tensor:
    """Return the plane of each disc in camera space, to be blended like a colour."""
    axes, sigmas = _sorted_axes(splats, slice(None))
    normal = axes[..., 0]
    disc = (sigmas[:, 0] < DISC_FLATNESS * sigmas[:, 1]).float()
    rotation, origin = c2w[:, :3, :3], c2w[:, :3, 3]
    camera_normal = torch.einsum("nk,ckj->cnj", normal, rotation)
    offset = (normal * splats["means"]).sum(-1)[None] - origin @ normal.T
    facing = torch.where(offset > 0, -1.0, 1.0) * disc
    return torch.cat(
        [
            camera_normal * facing[..., None],
            (offset * facing)[..., None],
            disc.expand_as(offset)[..., None],
        ],
        -1,
    )


def plane_depth(blended: torch.Tensor, intrinsics: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the depth of the blended plane of each pixel, and how much of the pixel discs cover."""
    height, width = blended.shape[1:3]
    v, u = torch.meshgrid(
        torch.arange(height, device=blended.device),
        torch.arange(width, device=blended.device),
        indexing="ij",
    )
    x = (u[None] + 0.5 - intrinsics[:, 0, 2, None, None]) / intrinsics[:, 0, 0, None, None]
    y = (v[None] + 0.5 - intrinsics[:, 1, 2, None, None]) / intrinsics[:, 1, 1, None, None]
    along = blended[..., 0] * x + blended[..., 1] * y + blended[..., 2]
    return blended[..., 3] / along, blended[..., 4]


def _sorted_axes(splats: torch.nn.ParameterDict, index: torch.Tensor | slice) -> tuple[torch.Tensor, torch.Tensor]:
    scales = torch.exp(splats["scales"][index])
    w, x, y, z = torch.nn.functional.normalize(splats["quats"][index], dim=-1).unbind(-1)
    rotation = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).view(-1, 3, 3)
    order = scales.argsort(dim=1)
    return torch.gather(rotation, 2, order[:, None, :].expand(-1, 3, -1)), torch.gather(scales, 1, order)
