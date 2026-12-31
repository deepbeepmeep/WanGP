# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""What the depth of a completed panorama is computed from, and what it returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing_extensions import override

import numpy as np
import torch
from torch import Tensor

from models.mundus.dev.errors import ReconstructionError

if TYPE_CHECKING:
    from models.mundus.dev.render.types import RenderBundle

TRUSTED_ALPHA = 0.95
MIN_DEPTH = 1e-4


@dataclass(frozen=True, slots=True)
class TrustedFaces:
    """The six cube faces rendered from the splats: their depth, where it can be trusted, and their cameras."""

    z_depth: Tensor
    anchor_depth: Tensor
    valid: Tensor
    c2w: Tensor
    intrinsics: Tensor

    @classmethod
    def of(cls, bundles: list[RenderBundle], device: torch.device | str = "cuda") -> TrustedFaces:
        """Take the depth and cameras of rendered faces; a pixel is trusted when it is almost opaque."""

        def stack(values: list[np.ndarray]) -> Tensor:
            return torch.from_numpy(np.stack(values)).to(device)

        medians: list[np.ndarray] = []
        valid: list[np.ndarray] = []
        for bundle in bundles:
            if bundle.median_depth is None:
                raise DepthInputError("trusted faces require median depth")
            medians.append(bundle.median_depth)
            valid.append(np.isfinite(bundle.depth) & (bundle.depth > MIN_DEPTH) & (bundle.alpha >= TRUSTED_ALPHA))
        return cls(
            z_depth=stack([bundle.depth for bundle in bundles]).float(),
            anchor_depth=stack(medians).float(),
            valid=stack(valid),
            c2w=stack([bundle.c2w for bundle in bundles]).float(),
            intrinsics=stack([bundle.K for bundle in bundles]).float(),
        )


@dataclass(frozen=True, slots=True)
class RouteMasks:
    """Where each pixel's depth comes from: seen before, predicted, or sky."""

    observed: Tensor
    proposal: Tensor
    sky: Tensor


@dataclass(frozen=True, slots=True)
class DepthResult:
    """The depth of a completed panorama, on its cube faces and on the panorama itself."""

    composed_z_depth: Tensor
    routes: RouteMasks
    sky_mask: Tensor
    generated_mask: Tensor
    generated_mask_erp: Tensor
    radial_erp: Tensor
    overlap_mad: Tensor
    view_count: Tensor
    proposal_normal_world: Tensor


@dataclass(slots=True)
class DepthInputError(ReconstructionError):
    """The depth step received data that does not fit together."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason


@dataclass(slots=True)
class DepthEstimationError(ReconstructionError):
    """The depth of a completed panorama could not be estimated."""

    reason: str

    @override
    def __str__(self) -> str:
        return self.reason
