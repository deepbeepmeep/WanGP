# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Which transparent pixels are holes, and how holes are closed."""

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from models.mundus.dev.generate import constants
from models.mundus.dev.render.types import InvalidRenderError

HOLE_COMPONENT_MIN_AREA_RATIO = 46 / constants.FILL_REFERENCE_RESOLUTION**2
COMPONENT_ALPHA_THRESHOLD = 0.5
FLUX_TOKEN_PX = 16


def working_width(width: int) -> int:
    """Return the width the holes of a panorama are filled at: its own up to 2048, in whole tokens."""
    return min(width, constants.FILL_WORK_WIDTH) // (2 * FLUX_TOKEN_PX) * (2 * FLUX_TOKEN_PX)


def fillable_component_mask(
    alpha: np.ndarray,
    candidates: np.ndarray,
    min_area_ratio: float = HOLE_COMPONENT_MIN_AREA_RATIO,
    mean_alpha: float = COMPONENT_ALPHA_THRESHOLD,
    base_px: int | None = None,
) -> np.ndarray:
    """Keep the candidate regions that are large enough and transparent enough to fill."""
    alpha_2d = alpha[..., 0] if alpha.ndim == 3 else alpha
    candidates = np.asarray(candidates, dtype=bool)
    if candidates.shape != alpha_2d.shape:
        raise InvalidRenderError("candidates and alpha must have the same shape")
    n, components = cv2.connectedComponents(candidates.astype(np.uint8), connectivity=8)
    labels = np.asarray(components, dtype=np.int32)
    flat = labels.ravel()
    sizes = np.bincount(flat, minlength=n)
    alpha_sum = np.bincount(
        flat,
        weights=alpha_2d.ravel().astype(np.float64),
        minlength=n,
    )
    base_area = base_px**2 if base_px else candidates.size
    min_px = max(1, round(base_area * min_area_ratio))
    keep = (sizes >= min_px) & (alpha_sum / np.maximum(sizes, 1) < mean_alpha)
    keep[0] = False
    return keep[labels]


def fill_hole_mask(alpha: np.ndarray, base_px: int | None = None) -> np.ndarray:
    """Return the holes of a rendered face."""
    alpha_2d = alpha[..., 0] if alpha.ndim == 3 else alpha
    holes = fillable_component_mask(alpha_2d, alpha_2d < COMPONENT_ALPHA_THRESHOLD, base_px=base_px)
    holes.setflags(write=False)
    return holes


def close_islands(mask: np.ndarray) -> np.ndarray:
    """Add to a hole the small known islands inside it, which would not survive the fill."""
    height, width = mask.shape
    weight = np.cos((0.5 - (np.arange(height) + 0.5) / height) * np.pi)
    known = _Regions(~mask)
    out = mask.copy()
    for parts in known.groups.values():
        if any(known.reaches_pole(part) for part in parts):
            continue
        x0 = min(known.stats[part, 0] for part in parts)
        x1 = max(known.stats[part, 0] + known.stats[part, 2] for part in parts)
        y0 = min(known.stats[part, 1] for part in parts)
        y1 = max(known.stats[part, 1] + known.stats[part, 3] for part in parts)
        if len(parts) > 1:
            x0, x1 = 0, width
        pixels = sum(int(known.stats[part, 4]) for part in parts)
        radius = int(np.ceil(np.sqrt(pixels / np.pi)))
        rows = slice(max(0, y0 - radius), min(height, y1 + radius))
        columns = np.arange(x0 - radius, x1 + radius) % width if x1 - x0 < width else np.arange(width)
        window = np.isin(known.labels[rows][:, columns], parts)
        reach = cv2.distanceTransform((~window).astype(np.uint8), cv2.DIST_L2, 5) <= radius
        rows_weight = weight[rows][:, None]
        island = float((window * rows_weight).sum())
        around = float(((reach & ~window & mask[rows][:, columns]) * rows_weight).sum())
        if around > island:
            for part in parts:
                x, y, w, h = known.stats[part, :4]
                out[y : y + h, x : x + w] |= known.labels[y : y + h, x : x + w] == part
    return out


class _Regions:
    def __init__(self, binary: np.ndarray) -> None:
        count, self.labels, self.stats, _ = cv2.connectedComponentsWithStats(
            binary.astype(np.uint8),
            connectivity=8,
            ltype=cv2.CV_32S,
        )
        self.height = binary.shape[0]
        self.root = np.arange(count)
        left = np.concatenate([np.roll(self.labels[:, 0], shift) for shift in (-1, 0, 1)])
        right = np.tile(self.labels[:, -1], 3)
        seam = (left > 0) & (right > 0)
        if seam.any():
            graph = coo_matrix((np.ones(int(seam.sum())), (left[seam], right[seam])), shape=(count, count))
            self.root = connected_components(graph, directed=False)[1]
        self.groups: dict[int, list[int]] = {}
        for label in range(1, count):
            self.groups.setdefault(int(self.root[label]), []).append(label)

    def reaches_pole(self, label: int) -> bool:
        y, h = self.stats[label, 1], self.stats[label, 3]
        return bool(y == 0 or y + h == self.height)
