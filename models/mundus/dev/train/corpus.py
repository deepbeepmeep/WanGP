# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The training data of a walk: its views and the points its splats start from."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from typing_extensions import override

import numpy as np
import torch
from torch import Tensor

from models.mundus.dev.render.median import NEAR
from models.mundus.dev.train import constants
from models.mundus.dev.train.detail import keep_probability
from models.mundus.dev.train.reservoir import PointReservoir
from models.mundus.dev.train.splats import neighbour_spacing
from models.mundus.dev.errors import ReconstructionError

if TYPE_CHECKING:

    from models.mundus.dev.found.geometry import FounderGeometry
    from models.mundus.dev.train.layers import IterationViews

ITERATION_VIEW_PREFIX: Final = "cube_"
COLOR_SCALE: Final = torch.arange(256, dtype=torch.uint8, device="cpu").float().div_(255.0)


@dataclass(slots=True)
class InvalidViewError(ReconstructionError):
    """A view's picture and depth do not fit together."""

    name: str
    reason: str

    @override
    def __str__(self) -> str:
        return f"{self.name}: {self.reason}"


@dataclass(frozen=True, slots=True, weakref_slot=True)
class View:
    """A training picture with its camera and its depth, in host memory."""

    name: str
    c2w: np.ndarray
    K: np.ndarray
    pixels: Tensor
    depth: Tensor

    @property
    def height(self) -> int:
        """Height in pixels."""
        return int(self.pixels.shape[0])

    @property
    def width(self) -> int:
        """Width in pixels."""
        return int(self.pixels.shape[1])

    def project(self, points: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return the column, row and depth of points in the view, and which fall inside it."""
        w2c = torch.linalg.inv(torch.as_tensor(self.c2w, dtype=torch.float32, device=points.device))
        camera = points @ w2c[:3, :3].T + w2c[:3, 3]
        depth = camera[:, 2]
        col = torch.floor(camera[:, 0] / depth.clamp_min(1e-6) * float(self.K[0, 0]) + float(self.K[0, 2])).long()
        row = torch.floor(camera[:, 1] / depth.clamp_min(1e-6) * float(self.K[1, 1]) + float(self.K[1, 2])).long()
        inside = (depth > NEAR) & (col >= 0) & (col < self.width) & (row >= 0) & (row < self.height)
        return col, row, depth, inside


@dataclass(frozen=True, slots=True)
class TrainingSample:
    """The points a fit starts from, and the spacing the views need around each."""

    positions: Tensor
    colors: Tensor
    normals: Tensor
    need: Tensor


class TrainingCorpus:
    """Every view and point gathered so far. Each move of the walk adds to it."""

    def __init__(self, views: list[View], reservoir: PointReservoir, founder: FounderGeometry) -> None:
        self.views = views
        self.reservoir = reservoir
        self.founder = founder
        self._sample: TrainingSample | None = None

    def add(self, iteration: IterationViews) -> None:
        """Add the views and points of a move, and retire the points it replaces."""
        from models.mundus.dev.train.rank import point_rank, retire_replaced

        retire_replaced(self.reservoir, iteration.layers, self.founder)
        self.extend(iteration.views)
        observed = point_rank(iteration.positions, self.founder)
        self.reservoir.add(iteration.positions, iteration.colors, iteration.normals, observed, iteration.incidence)

    def scene_scale(self) -> float:
        """Return how far apart the cameras are."""
        locations = np.stack([view.c2w[:3, 3] for view in self.views]).astype(np.float64)
        return float(np.linalg.norm(locations - locations.mean(axis=0), axis=1).max())

    def extend(self, views: list[View]) -> None:
        """Add views without points."""
        self.views.extend(views)
        self._sample = None

    def training_sample(self) -> TrainingSample:
        """Return the points of the next fit, fewer where the picture is smooth; kept until data is added."""
        if self._sample is not None:
            return self._sample
        points = self.reservoir.positions[: self.reservoir.size]
        keep, need = keep_probability(points, neighbour_spacing(points), self.views)
        kept, (positions, colors, normals) = self.reservoir.sample(keep, constants.FORNAX_SEED)
        self._sample = TrainingSample(positions, COLOR_SCALE.to(colors.device)[colors.long()], normals, need[kept])
        return self._sample

    @property
    def on_gpu(self) -> bool:
        """Whether the points are on the card."""
        return self.reservoir.device.type == "cuda"

    def park(self) -> None:
        """Move the points to host memory."""
        # The next set of views invalidates this sample. Keep just the original points.
        self._sample = None
        self.reservoir.park()

    def unpark(self, device: torch.device | str) -> None:
        self.reservoir.unpark(device)


def make_view(name: str, c2w: np.ndarray, intrinsics: np.ndarray, pixels: np.ndarray, depth: np.ndarray) -> View:
    """Make a view from arrays."""
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise InvalidViewError(name, "pixels must be uint8 (H, W, 3)")
    if depth.shape != pixels.shape[:2]:
        raise InvalidViewError(name, "depth must match the image size")
    image = torch.from_numpy(np.ascontiguousarray(pixels))
    target = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32))
    return View(name, np.asarray(c2w, dtype=np.float32), np.asarray(intrinsics, dtype=np.float32), image, target)
