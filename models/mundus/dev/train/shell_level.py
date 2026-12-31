# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Choosing the cells that need backing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor
from shared.utils.phase_progress import check_abort

from models.mundus.dev.train.shell_grid import GRID_CHUNK, SHELL_DEPTH, Grid, Level, occupied, seen_empty

if TYPE_CHECKING:
    from models.mundus.dev.train.shell import Sight
    from models.mundus.dev.train.sweep import World

COLOUR_BLEND = 2
SMOOTHING = 8


def shell_level(world: World, sight: Sight, grid: Grid) -> Level:
    """Return the cells just behind the surfaces, and the ground that continues under them."""
    seen = seen_empty(sight, grid)
    solid = occupied(world, sight, grid)
    fillable = ~seen & ~solid
    band = _dilate(~fillable) & fillable
    height, floor, ground = _ground(sight, grid, fillable)
    rows = torch.arange(grid.shape[1], device=grid.lo.device)[None, :, None]
    surface = grid.ground_row(height)[:, None, :]
    roof = band & ~_dilate(solid) & ground.any(1, keepdim=True) & (rows < surface)
    cells = torch.nonzero((band & ~roof) | ground)
    background = _blend(_background(sight, grid, cells), grid, cells)
    return Level(grid, cells, ground[cells.unbind(-1)], background, seen, height, floor)


def _dilate(mask: Tensor) -> Tensor:
    return F.max_pool3d(mask.float()[None, None], 2 * SHELL_DEPTH + 1, 1, SHELL_DEPTH)[0, 0] > 0


def _mean_at(weighted: Tensor, cells: Tensor) -> Tensor:
    width, height, depth = cells.unbind(-1)
    return (weighted[:3, width, height, depth] / weighted[-1, width, height, depth].clamp_min(1e-6)).T


def _background(sight: Sight, grid: Grid, cells: Tensor) -> Tensor:
    weighted = torch.zeros((4, *grid.shape), device=cells.device)
    for edges, colours in sight.edge_batches():
        grid.scatter(edges, colours, count=True, out=weighted)
    while bool((weighted[-1][cells.unbind(-1)] == 0).any()):
        check_abort()
        spread = F.avg_pool3d(weighted[None], 3, 1, 1)[0]
        grown = (weighted[-1] == 0) & (spread[-1] > 0)
        if not bool(grown.any()):
            break
        weighted[:, grown] = spread[:, grown] / spread[-1:, grown].clamp_min(1e-12)
    return _mean_at(weighted, cells)


def _blend(colours: Tensor, grid: Grid, cells: Tensor) -> Tensor:
    weighted = grid.weighted(grid.centres(cells), colours)
    pooled = F.avg_pool3d(weighted[None], 2 * COLOUR_BLEND + 1, 1, COLOUR_BLEND)[0]
    return _mean_at(pooled, cells)


def _ground(sight: Sight, grid: Grid, fillable: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    width, height, depth = grid.shape
    lowest = torch.full((width * depth,), -torch.inf, device=grid.lo.device)
    for points in sight.surfaces.split(GRID_CHUNK):
        check_abort()
        points = points.to(grid.lo.device)
        flat, inside = grid.flat(points)
        elevations = points[inside, 1]
        below = elevations > 0
        column = flat // (height * depth) * depth + flat % depth
        lowest.scatter_reduce_(0, column[below], elevations[below], "amax")
    seen = torch.isfinite(lowest).view(width, depth)
    values = torch.where(seen, lowest.view(seen.shape), torch.zeros_like(seen, dtype=torch.float32))
    surface = _relax(values[None], seen, torch.ones_like(seen))[0]
    row = grid.ground_row(surface)
    across, along = torch.nonzero((row >= 0) & (row < height), as_tuple=True)
    ground = torch.zeros_like(fillable)
    index = across, row[across, along], along
    ground[index] = fillable[index]
    return surface, seen, ground


def _relax(values: Tensor, known: Tensor, domain: Tensor) -> Tensor:
    dims = domain.dim()
    pool, convolve = (F.avg_pool3d, F.conv3d) if dims == 3 else (F.avg_pool2d, F.conv2d)
    if min(domain.shape) <= 2:
        mean = (values * known).flatten(1).sum(-1) / known.sum().clamp_min(1)
        guess = mean.view(-1, *([1] * dims)).expand_as(values)
    else:
        padding = [side for size in reversed(domain.shape) for side in (0, size % 2)]
        weight = pool(F.pad(known.float()[None], padding), 2)[0]
        coarse = pool(F.pad(values * known, padding), 2) / weight.clamp_min(1e-6)
        relaxed = _relax(coarse, weight > 0, pool(F.pad(domain.float()[None], padding), 2)[0] > 0)
        mode = "trilinear" if dims == 3 else "bilinear"
        guess = F.interpolate(relaxed[None], scale_factor=2, mode=mode, align_corners=False)[0]
        guess = guess[:, *(slice(0, size) for size in domain.shape)]
    colours = torch.where(known, values, guess)
    mask = domain.float()[None, None]
    kernel = torch.zeros((1, 1) + (3,) * dims, device=values.device)
    for axis in range(dims):
        for end in (0, 2):
            kernel[0, 0, *(end if index == axis else 1 for index in range(dims))] = 1
    count = convolve(mask, kernel, padding=1)[0]
    free = domain & ~known & (count[0] > 0)
    for _ in range(SMOOTHING):
        total = convolve((colours * mask[0])[:, None], kernel, padding=1)[:, 0]
        colours = torch.where(free, total / count.clamp_min(1), colours)
    return colours
