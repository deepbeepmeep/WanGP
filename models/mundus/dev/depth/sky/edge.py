# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""How far away the sky is put: at the depth of what surrounds it, and farther as it moves away from it."""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import Tensor

from models.mundus.dev.depth.types import DepthInputError

SKY_GROWTH = 2.5
SKY_GROWTH_DEG = 7.0
SKY_GROWTH_POWER = 1.3
SKY_SOLVE_HEIGHT = 512
SKY_CELL_COVERAGE = 0.5


def edge_sky_depth(
    geometry_radial: Tensor,
    geometry_valid: Tensor,
    sky_radial: Tensor | None = None,
    sky_valid: Tensor | None = None,
) -> Tensor:
    """Return a distance for the sky that continues the geometry around it, or a sky placed before."""
    if geometry_radial.ndim != 2 or geometry_radial.shape[1] != 2 * geometry_radial.shape[0]:
        raise DepthInputError(f"geometry_radial must be a 2:1 ERP, got {tuple(geometry_radial.shape)}")
    height, width = geometry_radial.shape
    size = (SKY_SOLVE_HEIGHT, 2 * SKY_SOLVE_HEIGHT)

    def log_mean(radial: Tensor, valid: Tensor) -> tuple[np.ndarray, np.ndarray]:
        valid = valid & torch.isfinite(radial) & (radial > 0)
        weight = _area(valid.float(), size)
        log_sum = _area(torch.where(valid, radial.clamp(min=1e-6).log(), torch.zeros_like(radial)), size)
        return (log_sum / weight.clamp(min=1e-6)).cpu().numpy(), (weight > SKY_CELL_COVERAGE).cpu().numpy()

    geometry_log, geometry = log_mean(geometry_radial.float(), geometry_valid)
    if not geometry.any():
        raise DepthInputError("the sky needs surrounding geometry to take its depth from")
    log_growth = np.log(growth(angular_distance_deg(~geometry)))
    values = np.where(geometry, geometry_log, 0.0)
    region = ~geometry
    if sky_radial is not None:
        if sky_valid is None:
            raise DepthInputError("sky_radial requires a sky_valid mask")
        sky_log, old_sky = log_mean(sky_radial.float(), sky_valid)
        old_sky &= ~geometry
        values = np.where(old_sky, sky_log - log_growth, values)
        region &= ~old_sky
    solved = harmonic_log_depth(values, region) + log_growth
    full = F.interpolate(
        torch.from_numpy(solved).float()[None, None],
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return full[0, 0].exp().to(geometry_radial.device)


def growth(degrees: np.ndarray) -> np.ndarray:
    """Return how many times farther the sky is at an angle from the nearest geometry."""
    return 1.0 + SKY_GROWTH * (1.0 - np.exp(-((degrees / SKY_GROWTH_DEG) ** SKY_GROWTH_POWER)))


def angular_distance_deg(region: np.ndarray) -> np.ndarray:
    """Return the angle from each pixel of a region to its edge, across the seam of the panorama."""
    height, width = region.shape
    pad = width // 4
    tiled = np.concatenate([region[:, -pad:], region, region[:, :pad]], 1)
    distance = np.asarray(ndimage.distance_transform_edt(tiled))
    return distance[:, pad : pad + width] * 180.0 / height


def harmonic_log_depth(log_depth: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Fill a region of a depth map in the smoothest way its border allows."""
    height, width = region.shape
    latitude = (0.5 - (np.arange(height) + 0.5) / height) * np.pi
    index = -np.ones((height, width), np.int64)
    ys, xs = np.nonzero(region)
    count = len(ys)
    index[ys, xs] = np.arange(count)
    horizontal = 1.0 / np.cos(latitude[ys]).clip(0.05) ** 2
    diagonal = np.zeros(count)
    rhs = np.zeros(count)
    rows, cols, vals = [], [], []
    for dy, dx, weight in ((1, 0, np.ones(count)), (-1, 0, np.ones(count)), (0, 1, horizontal), (0, -1, horizontal)):
        ny = ys + dy
        nx = (xs + dx) % width
        inside = (ny >= 0) & (ny < height)
        ny = ny.clip(0, height - 1)
        neighbour = index[ny, nx]
        diagonal += np.where(inside, weight, 0.0)
        interior = inside & (neighbour >= 0)
        rows.append(np.nonzero(interior)[0])
        cols.append(neighbour[interior])
        vals.append(-weight[interior])
        rhs += np.where(inside & (neighbour < 0), weight * log_depth[ny, nx], 0.0)
    matrix = sp.diags(diagonal) + sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(count, count),
    )
    out = log_depth.copy()
    out[ys, xs] = spla.spsolve(matrix.tocsc(), rhs)
    return out


def _area(values: Tensor, size: tuple[int, int]) -> Tensor:
    return F.interpolate(values[None, None], size=size, mode="area")[0, 0]
