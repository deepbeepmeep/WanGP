# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A grid of cells over the scene, and which cells were seen empty."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor
from shared.utils.phase_progress import check_abort

from models.mundus.dev.render.median import NEAR

if TYPE_CHECKING:
    from models.mundus.dev.train.shell import Sight
    from models.mundus.dev.train.sweep import World

SHELL_DEPTH = 2
SEEN = 0.5
GRID_CHUNK = 4_000_000


@dataclass(frozen=True, slots=True)
class Grid:
    """Cubic cells over a box."""

    lo: Tensor
    cell: float
    shape: tuple[int, int, int]

    @classmethod
    def around(cls, points: Tensor, cell: float) -> Grid:
        """Return a grid that holds some points, with room for the backing."""
        lo = points.amin(dim=0) - (SHELL_DEPTH + 1) * cell
        hi = points.amax(dim=0) + (SHELL_DEPTH + 1) * cell
        width, height, depth = ((hi - lo) / cell).ceil().long().add(1).tolist()
        return cls(lo, cell, (width, height, depth))

    @property
    def hi(self) -> Tensor:
        """The far corner of the box."""
        return self.lo + torch.tensor(self.shape, device=self.lo.device) * self.cell

    def contains(self, points: Tensor) -> Tensor:
        """Return which points are inside."""
        return ((points >= self.lo) & (points <= self.hi)).all(-1)

    def centres(self, cells: Tensor | None = None) -> Tensor:
        """Return the centres of cells, all of them by default."""
        if cells is None:
            cells = self.indices(torch.arange(math.prod(self.shape), device=self.lo.device))
        return cells.float() * self.cell + self.lo

    def indices(self, flat: Tensor) -> Tensor:
        """Return the three indices of flat ones."""
        _, height, depth = self.shape
        return torch.stack([flat // (height * depth), flat // depth % height, flat % depth], -1)

    def flat(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """Return the flat index of the cell of each point, and which points are inside."""
        index = ((points - self.lo) / self.cell).round().long()
        inside = ((index >= 0) & (index < torch.tensor(self.shape, device=points.device))).all(-1)
        return self.linear(index[inside]), inside

    def linear(self, cells: Tensor) -> Tensor:
        """Return the flat index of cells."""
        return (cells[:, 0] * self.shape[1] + cells[:, 1]) * self.shape[2] + cells[:, 2]

    def scatter(self, points: Tensor, values: Tensor, *, count: bool = False, out: Tensor | None = None) -> Tensor:
        """Add the values of points into their cells, with a count of points when asked."""
        channels = values.shape[1] + int(count)
        total = torch.zeros((channels, math.prod(self.shape)), device=values.device) if out is None else out.view(channels, -1)
        for chunk, weights in zip(points.split(GRID_CHUNK), values.split(GRID_CHUNK), strict=True):
            flat, inside = self.flat(chunk)
            samples = weights[inside].T
            if count:
                samples = torch.cat([samples, torch.ones((1, len(flat)), device=values.device)])
            total.index_add_(1, flat, samples)
        return total.view(channels, *self.shape)

    def weighted(self, points: Tensor, colours: Tensor) -> Tensor:
        """Add colours into cells with their count."""
        return self.scatter(points, colours, count=True)

    def ground_row(self, height: Tensor) -> Tensor:
        """Return the row of a height."""
        return ((height - self.lo[1]) / self.cell).round().long()


@dataclass(frozen=True, slots=True)
class Level:
    """The cells of a grid that need backing, with what is behind them and the ground below."""

    grid: Grid
    cells: Tensor
    ground: Tensor
    background: Tensor
    seen: Tensor
    height: Tensor
    floor: Tensor


def occupied(world: World, sight: Sight, grid: Grid) -> Tensor:
    """Return the cells on or beside a surface."""
    marks = torch.zeros(math.prod(grid.shape), device=grid.lo.device)
    for points in (world.means, sight.surfaces):
        for chunk in points.split(GRID_CHUNK):
            check_abort()
            flat, _ = grid.flat(chunk.to(grid.lo.device))
            marks[flat] = 1
    return F.max_pool3d(marks.view(1, 1, *grid.shape), 3, 1, 1)[0, 0] > 0


def seen_empty(sight: Sight, grid: Grid) -> Tensor:
    """Return the cells some camera of the walk saw through."""
    count = math.prod(grid.shape)
    seen = torch.zeros(count, dtype=torch.bool, device=grid.lo.device)
    for start in range(0, count, GRID_CHUNK):
        flat = torch.arange(start, min(start + GRID_CHUNK, count), device=grid.lo.device)
        points = grid.centres(grid.indices(flat))
        for pose, (_, depth, alpha) in zip(sight.faces, sight.renders, strict=True):
            check_abort()
            rows, cols, distance, inside = _project(points, pose, sight.K, depth.shape)
            index = torch.nonzero(inside)[:, 0]
            pixel = rows[index], cols[index]
            through = (alpha[pixel] <= SEEN) | (depth[pixel] > distance[index])
            seen[start + index[through]] = True
    return seen.view(grid.shape)


def _project(
    points: Tensor,
    pose: Tensor,
    intrinsics: Tensor,
    shape: torch.Size,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    distance = camera[:, 2]
    col = torch.floor(camera[:, 0] / distance.clamp_min(1e-6) * intrinsics[0, 0] + intrinsics[0, 2]).long()
    row = torch.floor(camera[:, 1] / distance.clamp_min(1e-6) * intrinsics[1, 1] + intrinsics[1, 2]).long()
    inside = (distance > NEAR) & (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    return row, col, distance, inside
