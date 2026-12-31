# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The depth of a completed panorama."""

from models.mundus.dev.depth.compose import estimate_depth
from models.mundus.dev.depth.types import DepthResult, RouteMasks, TrustedFaces

__all__ = ["DepthResult", "RouteMasks", "TrustedFaces", "estimate_depth"]
