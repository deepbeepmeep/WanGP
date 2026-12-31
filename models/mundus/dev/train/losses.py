# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""What a fit minimizes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from models.mundus.dev.train import constants

if TYPE_CHECKING:
    from shared.mesh3d.gaussian_views import RenderOutput


def view_loss(
    out: RenderOutput,
    pixels: Tensor,
    depth_target: Tensor,
    unknown: Tensor | None,
    coverage_lambda: float,
) -> Tensor:
    """Return the loss of a view: its picture, its depth and, in the last fit, its coverage."""
    from shared.mesh3d.gaussian_training import photo_loss

    targets = pixels
    if unknown is not None:
        targets = torch.where(unknown[..., None], out.colors.detach(), pixels)
    loss = photo_loss(out.colors, targets)
    if coverage_lambda > 0:
        alphas = out.alphas
        alphas = alphas.reshape(depth_target.shape) if alphas.numel() == depth_target.numel() else alphas[..., 0]
        loss = loss + coverage_lambda * opaque_alpha_loss(alphas, depth_target > 1e-4)
    return loss + constants.FORNAX_DENSE_DEPTH_LAMBDA * dense_depth_loss(out.depths, depth_target, pixels)


def opaque_alpha_loss(alphas: Tensor, where: Tensor) -> Tensor:
    """Return how transparent the splats are where there should be a surface."""
    return _masked_mean(1.0 - alphas, where)


def _masked_mean(values: Tensor, valid: Tensor) -> Tensor:
    # Keep both the count and the reduction on the device. An empty view has
    # zero loss and zero gradients, including at the first fitting step.
    return values.masked_fill(~valid, 0).sum() / valid.sum(dtype=values.dtype).clamp_min(1)


def surface_loss(
    splats: torch.nn.ParameterDict,
    ids: Tensor,
    birth_means: Tensor,
    birth_normals: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return how thick the splats are, how far they left their surface, and how much they turned from it."""
    normals = birth_normals[ids]
    quats = splats["quats"][ids]
    quats = quats * quats.square().sum(-1, keepdim=True).rsqrt()
    w, u = quats[:, :1], -quats[:, 1:]
    turn = 2.0 * torch.linalg.cross(u, normals)
    local = normals + w * turn + torch.linalg.cross(u, turn)
    thinnest, axis = splats["scales"][ids].min(dim=-1)
    along = local.gather(1, axis[:, None])[:, 0]
    flat = thinnest.exp().mean()
    drift = ((splats["means"][ids] - birth_means[ids]) * normals).sum(-1).abs().mean()
    orient = 1.0 - along.abs().mean()
    return flat, drift, orient


def dense_depth_loss(depths: Tensor, targets: Tensor, pixels: Tensor) -> Tensor:
    """Return the error of the depth in logarithm, lower across edges of the picture."""
    valid = targets > 1e-4
    grad_x = (pixels[:, :, 1:, :] - pixels[:, :, :-1, :]).abs().mean(-1)
    grad_y = (pixels[:, 1:, :, :] - pixels[:, :-1, :, :]).abs().mean(-1)
    grad = F.pad(grad_x, (0, 1)) + F.pad(grad_y, (0, 0, 0, 1))
    weight = torch.exp(-10.0 * grad)
    err = (torch.log(1.0 + depths.squeeze(-1)) - torch.log(1.0 + targets)).abs()
    return _masked_mean(weight * err, valid)
