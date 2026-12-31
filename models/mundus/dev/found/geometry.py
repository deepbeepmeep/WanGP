# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The surface seen from the first point of view, asked for its depth from any camera."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Final

import numpy as np
from torch import Tensor

from models.mundus.dev.render.erp import erp_pixels
from models.mundus.dev.render.proxy import KeyframeProxy

if TYPE_CHECKING:
    from models.mundus.surface import Geometry as OrbOutput

FOUNDER_DEPTH_CACHE: Final = 18


class FounderGeometry:
    """The first panorama's distances as a map and as a mesh."""

    def __init__(self, source: OrbOutput, scale: float, has_sky: bool) -> None:
        self.scale = scale
        self.has_sky = has_sky
        self.sky = source.sky_mask
        self.radial = source.distance * scale
        self.device = self.radial.device
        self.height, self.width = self.radial.shape
        self.mesh = KeyframeProxy(self.device)
        self.mesh.add_panorama("founder_geometry", self.radial.masked_fill(self.sky, 0))
        self._depths: OrderedDict[tuple[bytes, bytes, int, int], np.ndarray] = OrderedDict()

    def pixels(self, directions: Tensor) -> tuple[Tensor, Tensor]:
        """Return the row and column of the panorama each direction falls on."""
        return erp_pixels(directions, self.height, self.width)

    def depth(self, c2w: np.ndarray, intrinsics: np.ndarray, height: int, width: int) -> np.ndarray:
        """Return the depth of the surface seen from a camera; the last ones are remembered."""
        key = (
            np.asarray(c2w, dtype=np.float64).tobytes(),
            np.asarray(intrinsics, dtype=np.float32).tobytes(),
            height,
            width,
        )
        depth = self._depths.get(key)
        if depth is None:
            depth = self.mesh.depth(c2w, intrinsics, height, width)
            self._depths[key] = depth
            if len(self._depths) > FOUNDER_DEPTH_CACHE:
                self._depths.popitem(last=False)
        else:
            self._depths.move_to_end(key)
        return depth
