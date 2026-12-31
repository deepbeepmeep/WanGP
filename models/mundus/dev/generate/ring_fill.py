# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Closing small holes of a rendered view from the surface behind them."""

import math

import cv2
import numpy as np

from .constants import MASK_ALPHA_THRESHOLD

OPAQUE_ALPHA = MASK_ALPHA_THRESHOLD
RING_PX = 7
MARGIN_PX = 6
TWO_SURFACES = 1.35
ONE_SURFACE = 1.10


def ring_fill(
    rgb: np.ndarray,
    alpha: np.ndarray,
    depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fill each hole with the farther surface around it.

    Returns:
        The picture, the depth, the pixels filled, and those among them that one single surface surrounds.
    """
    hole = alpha < OPAQUE_ALPHA
    known = ~hole & (depth > 0)
    height, width = hole.shape
    filled_depth = np.where(known, depth, 0).astype(np.float32, copy=False)
    if not hole.any():
        return rgb, filled_depth, hole, np.zeros_like(hole)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    seeds, filled, safe = np.zeros_like(hole), np.zeros_like(hole), np.zeros_like(hole)
    kernel = np.ones((RING_PX, RING_PX), np.uint8)
    for component in range(1, count):
        x, y, w, h, _ = stats[component]
        x0, y0 = max(0, x - MARGIN_PX), max(0, y - MARGIN_PX)
        x1, y1 = min(width, x + w + MARGIN_PX), min(height, y + h + MARGIN_PX)
        region = labels[y0:y1, x0:x1] == component
        dilation = cv2.dilate(region.astype(np.uint8), kernel)
        ring = dilation.astype(bool) & known[y0:y1, x0:x1]
        if not ring.any():
            continue
        z = depth[y0:y1, x0:x1][ring]
        low, high = np.percentile(z, (15, 85))
        if high >= TWO_SURFACES * low:
            ring &= depth[y0:y1, x0:x1] >= math.sqrt(low * high)
        elif high <= ONE_SURFACE * low:
            safe[y0:y1, x0:x1] |= region
        seeds[y0:y1, x0:x1] |= ring
        filled[y0:y1, x0:x1] |= region
    if not filled.any():
        return rgb, filled_depth, filled, safe
    _, nearest_labels = cv2.distanceTransformWithLabels(
        (~seeds).astype(np.uint8),
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    nearest = np.asarray(nearest_labels, dtype=np.int32)
    ys, xs = np.nonzero(seeds)
    row, col = np.zeros((2, int(nearest.max()) + 1), np.int64)
    row[nearest[ys, xs]], col[nearest[ys, xs]] = ys, xs
    # The distance transform still sees the entire view. Only holes need
    # their source coordinates, unpremultiplied colours and replacement depths.
    y, x = np.nonzero(filled)
    labels = nearest[y, x]
    source_y, source_x = row[labels], col[labels]
    background = rgb[source_y, source_x] / np.clip(alpha[source_y, source_x], OPAQUE_ALPHA, 1.0)[..., None]
    out = rgb.copy()
    out[y, x] += (1 - alpha[y, x])[:, None] * background
    filled_depth[y, x] = depth[source_y, source_x]
    return np.clip(out, 0, 1, out=out).astype(np.float32, copy=False), filled_depth, filled, safe
