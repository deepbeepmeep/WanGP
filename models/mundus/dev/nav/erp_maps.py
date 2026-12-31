# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Small distance maps of the panorama, for judging the ground."""

import numpy as np

from models.mundus.dev.nav.geom import InvalidNavigationError


def resample(radial: np.ndarray, width: int) -> np.ndarray:
    """Return a distance map at another width."""
    from PIL import Image

    value = np.asarray(radial, dtype=np.float32)
    value = np.where(np.isfinite(value), value, 0.0).astype(np.float32)
    return np.array(Image.fromarray(value).resize((width, width // 2), Image.Resampling.BILINEAR))


def normalize_distance(distance: np.ndarray) -> np.ndarray:
    """Divide distances by their median and mark invalid ones."""
    value = np.asarray(distance, dtype=np.float32)
    valid = np.isfinite(value) & (value > 1e-6)
    if valid.mean() < 0.5:
        raise InvalidNavigationError("Distance map has insufficient valid support")
    output = value / float(np.median(value[valid]))
    output[~valid] = np.nan
    return output


def erp_rays(height: int, width: int) -> np.ndarray:
    """Return the ray of each pixel of a panorama."""
    pitch = ((np.arange(height, dtype=np.float32) + 0.5) / height - 0.5) * np.pi
    yaw = ((np.arange(width, dtype=np.float32) + 0.5) / width - 0.5) * 2 * np.pi
    sp, cp = np.sin(pitch)[:, None], np.cos(pitch)[:, None]
    sy, cy = np.sin(yaw)[None, :], np.cos(yaw)[None, :]
    return np.stack((sy * cp, np.broadcast_to(sp, (height, width)), cy * cp), axis=-1)


def radial_normals(distance: np.ndarray) -> np.ndarray:
    """Return the surface normals of a distance map."""
    rays = erp_rays(*distance.shape)
    points = rays * distance[..., None]
    tangent_v = np.gradient(points, axis=0)
    tangent_u = (np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)) * 0.5
    normals = np.cross(tangent_v, tangent_u)
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
    normals[np.sum(normals * rays, axis=-1) > 0] *= -1
    invalid = ~np.isfinite(distance) | ~np.isfinite(normals).all(axis=-1)
    normals[invalid] = 0
    return normals.astype(np.float32)


def estimate_floor(distance: np.ndarray, normals: np.ndarray) -> float:
    """Return the height of the floor under the camera."""
    rays = erp_rays(*distance.shape)
    points = rays * distance[..., None]
    valid = np.isfinite(distance) & (rays[..., 1] > np.sin(np.deg2rad(50))) & (np.abs(normals[..., 1]) >= 0.72)
    if int(valid.sum()) < 128:
        raise InvalidNavigationError("Floor support is insufficient")
    heights = points[..., 1][valid]
    low, high = np.quantile(heights, (0.15, 0.85))
    trimmed = heights[(heights >= low) & (heights <= high)]
    floor_height = float(np.median(trimmed))
    if not np.isfinite(floor_height) or floor_height <= 1e-4:
        raise InvalidNavigationError("Invalid floor height")
    return floor_height


def sample_erp(image: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Read a map along directions, with interpolation."""
    value = np.asarray(image)
    yaw = np.arctan2(directions[..., 0], directions[..., 2])
    pitch = np.arcsin(np.clip(directions[..., 1], -1, 1))
    height, width = value.shape[:2]
    x = (yaw / (2 * np.pi) + 0.5) * width - 0.5
    y = np.clip((pitch / np.pi + 0.5) * height - 0.5, 0, height - 1)
    x0f, y0f = np.floor(x), np.floor(y)
    x0, y0 = x0f.astype(np.int64) % width, y0f.astype(np.int64)
    x1, y1 = (x0 + 1) % width, np.minimum(y0 + 1, height - 1)
    wx, wy = x - x0f, y - y0f
    tail = (1,) * max(value.ndim - 2, 0)
    wx = wx.reshape(wx.shape + tail)
    wy = wy.reshape(wy.shape + tail)
    return (
        value[y0, x0] * (1 - wx) * (1 - wy)
        + value[y0, x1] * wx * (1 - wy)
        + value[y1, x0] * (1 - wx) * wy
        + value[y1, x1] * wx * wy
    )
