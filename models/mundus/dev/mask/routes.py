# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Which filled pixels count as generated."""

import numpy as np

from models.mundus.dev.render.types import RenderBundle

OPAQUE_ALPHA = 0.95


def generated_routes(
    bundles: list[RenderBundle],
    masks: list[np.ndarray],
    islands: list[np.ndarray],
) -> list[np.ndarray]:
    """Return, for each face, the filled pixels that were not already opaque, and the closed islands."""
    routes = []
    for index, bundle in enumerate(bundles):
        depth = np.asarray(bundle.depth)
        opaque = (np.asarray(bundle.alpha) >= OPAQUE_ALPHA) & np.isfinite(depth) & (depth > 0)
        routes.append((masks[index] & ~opaque) | islands[index])
    return routes
