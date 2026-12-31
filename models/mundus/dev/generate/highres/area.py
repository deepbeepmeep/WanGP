# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Reducing a panorama by the area each pixel covers on the sphere."""

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

THREADS: Final = 8
Pixels = NDArray[np.float32]


class AreaResampler:
    """Averages the pixels of a panorama over the pixels of a smaller one, weighted by their area on the sphere."""

    def __init__(self, source: tuple[int, int], size: tuple[int, int], pool: ThreadPoolExecutor) -> None:
        height, width = source
        self.height, self.width = size
        self.pool = pool
        self.latitude = _overlap(
            -np.cos(np.linspace(0, np.pi, height + 1)), -np.cos(np.linspace(0, np.pi, self.height + 1))
        )
        self.longitude = _overlap(np.linspace(-np.pi, np.pi, width + 1), np.linspace(-np.pi, np.pi, self.width + 1))

    def linearize(self, encoded: Pixels) -> Pixels:
        """Turn sRGB values into linear light."""
        output = np.empty_like(encoded, order="C")

        def decode(rows: slice) -> None:
            part = encoded[rows]
            output[rows] = np.where(part <= 0.04045, part / 12.92, ((part + 0.055) / 1.055) ** 2.4)

        list(self.pool.map(decode, _bands(len(encoded))))
        return output

    def apply(self, image: Pixels) -> Pixels:
        """Reduce an image."""
        height, width, channels = image.shape
        flat = image.reshape(height, width * channels)
        vertical = np.concatenate(list(self.pool.map(lambda rows: self.latitude[rows] @ flat, _bands(self.height))))
        rows = vertical.reshape(self.height, width, channels).transpose(0, 2, 1).reshape(self.height * channels, width)
        parts = self.pool.map(lambda band: (self.longitude @ rows[band].T).T, _bands(len(rows)))
        horizontal = np.concatenate(list(parts))
        return horizontal.reshape(self.height, channels, self.width).transpose(0, 2, 1)


def _bands(count: int) -> list[slice]:
    edges = np.linspace(0, count, 2 * THREADS + 1).astype(int)
    return [slice(start, stop) for start, stop in pairwise(edges) if stop > start]


def _overlap(source: NDArray[np.float64], target: NDArray[np.float64]) -> csr_matrix:
    rows: list[int] = []
    columns: list[int] = []
    data: list[float] = []
    for row, (lower, upper) in enumerate(pairwise(target)):
        first = int(np.searchsorted(source[1:], lower, side="right"))
        last = int(np.searchsorted(source[:-1], upper, side="left"))
        overlap = np.minimum(upper, source[first + 1 : last + 1]) - np.maximum(lower, source[first:last])
        weights = overlap / (upper - lower)
        weights /= weights.sum(dtype=np.float64)
        rows.extend([row] * len(weights))
        columns.extend(range(first, last))
        data.extend(weights.tolist())
    return csr_matrix((np.asarray(data, dtype=np.float32), (rows, columns)), shape=(len(target) - 1, len(source) - 1))
