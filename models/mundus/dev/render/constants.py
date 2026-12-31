# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Settings of the renderer."""

MEDIAN_MIN_ALPHA = 0.5
HYBRID_TOLERANCE = 0.05
PANORAMA_VIEWS = (
    tuple((0.0, 45.0 * index) for index in range(8))
    + tuple((pitch, 90.0 * index) for pitch in (45.0, -45.0) for index in range(4))
    + ((90.0, 0.0), (-90.0, 0.0))
)
