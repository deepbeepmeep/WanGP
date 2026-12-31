# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fading splats that hang in front of the surface the views agree on."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from shared.utils.phase_progress import check_abort

if TYPE_CHECKING:
    from models.mundus.dev.train.corpus import View

MARGIN = 0.03
CELL = 4


@torch.no_grad()
def soft_carve(splats: torch.nn.ParameterDict, views: list[View]) -> int:
    """Fade the splats in front of the known depth, more when fewer views support them; return how many changed."""
    means = splats["means"].detach()
    count, device = len(means), means.device
    support = torch.zeros(count, dtype=torch.float32, device=device)
    for view in views:
        check_abort()
        depth = torch.as_tensor(view.depth, dtype=torch.float32, device=device)
        u, v, z, inside = view.project(means)
        seen = torch.zeros_like(z)
        seen[inside] = depth[v[inside], u[inside]]
        support += (inside & (seen > 0) & ((z - seen).abs() <= MARGIN * seen)).float()
    weight = 1.0 + support
    alpha = torch.sigmoid(splats["opacities"].detach().reshape(-1).float())
    faded = torch.zeros(count, dtype=torch.bool, device=device)
    for view in views:
        check_abort()
        depth = view.depth.to(device)
        height, width = depth.shape
        rows, cols = (height + CELL - 1) // CELL, (width + CELL - 1) // CELL
        u, v, z, inside = view.project(means)
        index = torch.nonzero(inside)[:, 0]
        if len(index) == 0:
            continue
        cell = (v[index] // CELL) * cols + (u[index] // CELL)
        z, w = z[index], weight[index]
        nearest = torch.full((rows * cols,), float("inf"), device=device).scatter_reduce(0, cell, z, "amin")
        padded = F.pad(
            torch.where(depth > 0, depth, torch.full_like(depth, float("inf")))[None, None],
            (0, cols * CELL - width, 0, rows * CELL - height),
            value=float("inf"),
        )
        layer = (-F.max_pool2d(-padded, CELL, CELL))[0, 0].reshape(-1)
        ahead = torch.isfinite(layer) & torch.isfinite(nearest) & (nearest < (1 - MARGIN) * layer)
        cell_nearest, cell_layer = nearest[cell], layer[cell]
        near_candidate = (z - cell_nearest).abs() < MARGIN * cell_nearest
        near_layer = torch.isfinite(cell_layer) & ((z - cell_layer).abs() < MARGIN * cell_layer)
        front = torch.zeros(rows * cols, device=device).scatter_add(0, cell[near_candidate], w[near_candidate])
        back = torch.zeros(rows * cols, device=device).scatter_add(0, cell[near_layer], w[near_layer])
        ratio = torch.where((front + back) > 0, front / (front + back).clamp_min(1e-9), torch.ones_like(front))
        candidate = ahead[cell] & (z <= cell_nearest) & (ratio[cell] < 1)
        selected = index[candidate]
        alpha[selected] = alpha[selected] * ratio[cell[candidate]]
        faded[selected] = True
    alpha = alpha.clamp(1e-6, 1 - 1e-6)
    opacities = splats["opacities"]
    opacities.copy_(torch.log(alpha / (1 - alpha)).reshape(opacities.shape).to(opacities.dtype))
    return int(faded.sum())
