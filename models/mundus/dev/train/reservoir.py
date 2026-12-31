# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A bounded set of points, each as likely to stay as any other."""

from dataclasses import dataclass
from typing_extensions import override

import numpy as np
import torch
from torch import Tensor

from models.mundus.dev.found.normals import surface_normals
from models.mundus.dev.train import constants
from models.mundus.dev.errors import ReconstructionError

_Array = Tensor | np.ndarray


@dataclass(slots=True)
class InvalidReservoirRowsError(ReconstructionError):
    """The columns of the points have different lengths."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


class PointReservoir:
    """Points with colour, normal, whether the first panorama shows them, and the angle they were seen at.

    Once it is full, a new point takes the place of a random one.
    """

    def __init__(self, capacity: int, seed: int, device: torch.device | str | None = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.capacity = capacity
        self.seen = 0
        self.size = 0
        self.positions = torch.empty((0, 3), dtype=torch.float32, device=device)
        self.colors = torch.empty((0, 3), dtype=torch.uint8, device=device)
        self.normals = torch.empty((0, 3), dtype=torch.float32, device=device)
        self.observed = torch.zeros((0,), dtype=torch.bool, device=device)
        self.incidence = torch.ones((0,), dtype=torch.float32, device=device)
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    @property
    def device(self) -> torch.device:
        """The device the points are on."""
        return self.positions.device

    def park(self) -> None:
        """Move the points to host memory."""
        if not self.positions.is_cuda:
            return
        self.positions, self.colors, self.normals, self.observed, self.incidence = (
            row[:self.size].cpu() for row in self._rows()
        )

    def unpark(self, device: torch.device | str) -> None:
        """Bring the points back to the card."""
        self.positions, self.colors, self.normals, self.observed, self.incidence = (
            row.to(device, non_blocking=True) for row in self._rows()
        )

    def add(
        self,
        positions: _Array,
        colors: _Array,
        normals: _Array,
        observed: _Array,
        incidence: _Array,
    ) -> None:
        """Add points."""
        rows = [torch.as_tensor(row, device=self.device) for row in (positions, colors, normals, observed, incidence)]
        count = len(rows[0])
        if [tuple(row.shape) for row in rows] != [(count, 3)] * 3 + [(count,)] * 2:
            raise InvalidReservoirRowsError("reservoir rows must align")
        fill = min(self.capacity - self.size, count)
        if fill > 0:
            stop = self.size + fill
            for dest, row in zip(self._rows(), rows, strict=True):
                if len(dest) < stop:
                    dest.resize_(min(self.capacity, max(stop, len(dest) * 3 // 2)), *dest.shape[1:])
                dest[self.size : stop] = row[:fill]
            self.size = stop
            self.seen += fill
        rest = count - fill
        if rest == 0:
            return
        ranks = torch.arange(self.seen + 1, self.seen + rest + 1, dtype=torch.float64, device="cpu")
        draws = torch.rand(rest, generator=self.generator, dtype=torch.float64, device="cpu")
        slots = torch.floor(draws * ranks).long()
        keep = slots < self.capacity
        source = (torch.nonzero(keep)[:, 0] + fill).to(self.device)
        target = slots[keep].to(self.device)
        order = torch.arange(len(target), device=self.device)
        last = torch.full((self.capacity,), -1, dtype=torch.long, device=self.device)
        last.scatter_reduce_(0, target, order, "amax")
        wins = last[target] == order
        source, target = source[wins], target[wins]
        for dest, row in zip(self._rows(), rows, strict=True):
            dest[target] = row[source]
        self.seen += rest

    def retire(self, keep: Tensor) -> None:
        """Keep only the points marked in `keep`."""
        if keep.shape != (self.size,):
            raise InvalidReservoirRowsError("keep must have one entry per stored point")
        index = torch.nonzero(keep.to(self.device))[:, 0]
        for row in self._rows():
            row[: len(index)] = row[index]
        self.size = len(index)

    def sample(self, keep: Tensor, seed: int) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor]]:
        """Draw points with a probability each; return their indices and columns."""
        if keep.shape != (self.size,):
            raise InvalidReservoirRowsError("expected one probability per stored point")
        draws = torch.from_numpy(np.random.default_rng(seed).random(self.size)).to(self.device)
        kept = torch.nonzero(draws < keep.to(self.device).double())[:, 0]
        return kept, (self.positions[kept], self.colors[kept], self.normals[kept])

    def _rows(self) -> tuple[Tensor, ...]:
        return self.positions, self.colors, self.normals, self.observed, self.incidence


def founder_reservoir(radial: Tensor, positions: np.ndarray, colors: Tensor) -> PointReservoir:
    """Return the points of the first panorama."""
    normals = surface_normals(radial, positions)
    radius = np.linalg.norm(positions, axis=1).astype(np.float32)
    incidence = np.abs((normals * (positions / np.maximum(radius, 1e-9)[:, None])).sum(axis=1)).astype(np.float32)
    reservoir = PointReservoir(constants.RESERVOIR_CAPACITY, constants.FORNAX_SEED, radial.device)
    reservoir.add(positions, colors, normals, np.ones(len(positions), dtype=bool), incidence)
    return reservoir
