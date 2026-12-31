# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The cube faces of a move, from the picture to the points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from models.mundus.dev.errors import ReconstructionError

if TYPE_CHECKING:
    from models.mundus.dev.render.types import RenderBundle
    from models.mundus.dev.train.corpus import View


class InvalidEmissionError(ReconstructionError):
    """The faces of a move do not fit together."""


@dataclass(frozen=True, slots=True)
class FacePaths:
    """A face as it was rendered and as it was completed."""

    bundle: RenderBundle
    generated: torch.Tensor
    composed_mask: np.ndarray
    island: np.ndarray


@dataclass(frozen=True, slots=True)
class PreparedFace:
    """A face on the card, ready to give points."""

    name: str
    K: np.ndarray
    c2w: np.ndarray
    current_depth: torch.Tensor
    generated: torch.Tensor
    composed_mask: torch.Tensor
    island: torch.Tensor


@dataclass(frozen=True, slots=True)
class RoutedDepth:
    """The depth of a face, and which pixels were generated or seen."""

    depth: torch.Tensor
    generated_valid: torch.Tensor
    support: torch.Tensor
    generated: torch.Tensor


@dataclass(frozen=True, slots=True)
class AugmentResult:
    """The range of depth a face added."""

    face: str
    depth_range: tuple[float, float]


@dataclass(frozen=True, slots=True)
class FaceLayers:
    """What a face replaces in the scene."""

    image_name: str
    c2w: np.ndarray
    K: np.ndarray
    generated: torch.Tensor
    depth: torch.Tensor
    replaced: torch.Tensor
    island: torch.Tensor


@dataclass(frozen=True, slots=True)
class IterationViews:
    """The views, points and replacements of a move."""

    faces: list[AugmentResult]
    views: list[View]
    layers: list[FaceLayers]
    positions: torch.Tensor
    colors: torch.Tensor
    normals: torch.Tensor
    incidence: torch.Tensor


def route_depth(
    face: PreparedFace,
    z_routed: torch.Tensor,
    observed: torch.Tensor,
    proposal: torch.Tensor,
    sky: torch.Tensor,
) -> RoutedDepth:
    """Put the depth of a face together from what was seen and what was generated, and check every pixel."""
    composed, current = face.composed_mask, face.current_depth
    generated_valid = proposal | sky
    routed = observed | generated_valid
    layer_depth = torch.where(routed, z_routed, current)
    invalid = ~torch.isfinite(layer_depth) | (layer_depth <= 0)
    unknown = composed & ~routed
    layer_depth = torch.where(unknown, 0.0, layer_depth)
    routed_valid = routed & torch.isfinite(z_routed) & (z_routed > 0)
    failures = torch.stack(
        [
            (generated_valid & ~composed).any(),
            (observed & composed).any(),
            (observed & proposal).any() | (observed & sky).any() | (proposal & sky).any(),
            (observed & (z_routed != current)).any(),
            (invalid & ~composed).any(),
            (~torch.isfinite(layer_depth) | (layer_depth < 0) | ((layer_depth == 0) & ~unknown)).any(),
            ~routed_valid.any(),
        ]
    ).tolist()
    problems = (
        "generated-valid routes leave composed_mask",
        "observed support overlaps composed_mask",
        "direct route masks must be pairwise disjoint",
        "observed depth differs from trusted render",
        "incomplete observed depth layer",
        "complete depth layer contains invalid values",
        "direct routes contain no valid depth",
    )
    for failed, problem in zip(failures, problems, strict=True):
        if failed:
            raise InvalidEmissionError(f"{face.name}: {problem}")
    return RoutedDepth(layer_depth, generated_valid, observed, generated_valid & routed_valid)
