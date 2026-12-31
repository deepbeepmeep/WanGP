# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Settings of the fits."""

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True, slots=True)
class Recipe:
    """How long a fit runs and how its splats start."""

    steps_scaler: float
    init_opacity: float
    flat_ratio: float
    coverage_lambda: float
    opacity_reg: bool


FORNAX_MAX_STEPS = 120
FORNAX_INIT_OPACITY = 0.5
FORNAX_SEED = 42
FORNAX_SH_DEGREE = 0
FORNAX_VISIBLE_ADAM = True
FORNAX_SPARSE_GRAD = False
FORNAX_DENSE_DEPTH_LAMBDA = 0.1
FORNAX_BIRTH_FLAT_RATIO = 0.01
FORNAX_FLAT_LAMBDA = 100.0
FORNAX_ANCHOR_LAMBDA = 30.0
FORNAX_ORIENT_LAMBDA = 5.0
FORNAX_SURFACE_EVERY = 4
FORNAX_POSITION_LR = 0.05

BASE: Final = Recipe(1.5, 0.1, 0.1, coverage_lambda=0.0, opacity_reg=False)
ITERATION: Final = Recipe(3.0, FORNAX_INIT_OPACITY, FORNAX_BIRTH_FLAT_RATIO, coverage_lambda=0.0, opacity_reg=False)
FINAL: Final = Recipe(18.0, FORNAX_INIT_OPACITY, FORNAX_BIRTH_FLAT_RATIO, coverage_lambda=1.0, opacity_reg=True)

SIZE_LIMIT: Final = 0.20
"""The most a splat of a finished world may measure, its largest scale over its distance from the origin.

In some worlds the fits leave a handful of splats over it among a million and a half, most of them sky, and they lay a
haze over some views (`mundus.types.splats.without_oversized`). Merging splats for a lighter file makes new ones, so the
world carries the limit with it.

The limit was measured on 38 finished worlds, each compared with its own panorama from the origin in 24 directions: at
0.25 a veil stays over part of one of them; at 0.20 it thins, and no world looks worse; at 0.15 another starts to lose
the colour of its honest large splats.
"""

REPLACE_DEPTH_TOL = 0.03
OBSERVED_RANK_BAND = 1.3
BIRTH_GRAZING_COS = 0.2
OBSERVED_PIXEL_BAND = 1.15
EMIT_NORMAL_SMOOTH_PX = 2.0
RESERVOIR_CAPACITY = 40_000_000
