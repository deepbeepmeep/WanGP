# Adapted from Sperid Labs Corp., https://github.com/speridlabs/orb/tree/7202a2c46f8e310ea5c1b1ae79d804e1f7904028 (see LICENSE_Orb.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Sky classification and distance cleanup at the panorama poles."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .views import erp_directions, directions_to_erp_uv


@dataclass
class Geometry:
    rgb: torch.Tensor
    distance: torch.Tensor
    mask: torch.Tensor
    sky_mask: torch.Tensor

    @property
    def width(self):
        return self.rgb.shape[1]

    @property
    def height(self):
        return self.rgb.shape[0]

    @property
    def valid(self):
        return self.mask & ~self.sky_mask


def surface(rgb, log_distance, valid, sky):
    marked, sky = mark_sky(log_distance.exp(), valid, sky)
    return Geometry(rgb, *_upsample_geometry(smooth_nadir(marked), torch.isfinite(marked), sky, rgb.shape[:2]))


SEED_PROBABILITY = 0.1
MIN_AREA_FRACTION = 0.0005
NEIGHBOUR_RADIUS_PX = 8


def filter_components(sky: torch.Tensor, probability: torch.Tensor) -> torch.Tensor:
    mask = sky.cpu().numpy().astype(np.uint8)
    prob = probability.float().cpu().numpy()
    count, raw_labels, raw_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1: return sky
    labels = np.asarray(raw_labels, dtype=np.int64)
    areas = np.asarray(raw_stats)[1:, cv2.CC_STAT_AREA]
    min_prob = np.full(count, np.inf, dtype=np.float32)
    np.minimum.at(min_prob, labels.reshape(-1), prob.reshape(-1))
    seeded = min_prob[1:] < SEED_PROBABILITY
    large = areas >= MIN_AREA_FRACTION * mask.size
    keep = np.concatenate([[False], seeded | large])
    kept = keep[labels]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEIGHBOUR_RADIUS_PX + 1,) * 2)
    near_kept = cv2.dilate(kept.astype(np.uint8), kernel).astype(bool)
    touching = np.zeros(count, dtype=bool)
    touching[np.unique(labels[near_kept & (mask > 0)])] = True
    keep |= touching
    keep[0] = False
    return torch.from_numpy(keep[labels]).to(sky.device)


NADIR_FULL_DEG = 80.0
NADIR_START_DEG = 72.0
POLES_TO_HORIZON = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], device="cpu")


def nadir_weight(width: int, height: int, device: torch.device | str) -> torch.Tensor:
    down = (-erp_directions(width, height, device)[..., 2]).clamp_min(0)
    start, full = math.sin(math.radians(NADIR_START_DEG)), math.sin(math.radians(NADIR_FULL_DEG))
    return ((down - start) / (full - start)).clamp(0.0, 1.0)


def rotate_panorama(chw: torch.Tensor) -> torch.Tensor:
    return _resample(chw, erp_directions(chw.shape[-1], chw.shape[-2], chw.device) @ POLES_TO_HORIZON.to(chw.device))


def unrotate_map(rotated: torch.Tensor) -> torch.Tensor:
    dirs = erp_directions(rotated.shape[-1], rotated.shape[-2], rotated.device) @ POLES_TO_HORIZON.to(rotated.device).T
    return _resample(rotated[None], dirs)[0]


def _resample(chw: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    width = chw.shape[-1]
    uv = directions_to_erp_uv(dirs)
    wrapped = torch.cat([chw[..., -1:], chw, chw[..., :1]], dim=-1)
    gx = ((uv[..., 0] * width + 1) / (width + 1)) * 2 - 1
    gy = uv[..., 1] * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)[None]
    return F.grid_sample(wrapped[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0]


FAR_FACTOR = 30.0
FAR_QUANTILE = 0.999
QUANTILE_SAMPLE = 1_000_000


def mark_sky(distance: torch.Tensor, valid: torch.Tensor, sky: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    geometry = valid & ~sky & torch.isfinite(distance) & (distance > 0)
    far = geometry & (distance > FAR_FACTOR * far_distance(distance, geometry))
    sky_out = sky | far
    return torch.where(geometry & ~far, distance, torch.full_like(distance, float("inf"))), sky_out


def far_distance(distance: torch.Tensor, geometry: torch.Tensor, quantile: float = FAR_QUANTILE) -> float:
    if not bool(geometry.any()): return 1.0
    sample = distance[geometry]
    step = -(-sample.numel() // QUANTILE_SAMPLE)
    return float(torch.quantile(sample[::step], quantile))


POLE_BAND_RATIO = 0.05


def smooth_nadir(distance: torch.Tensor, ratio: float = POLE_BAND_RATIO) -> torch.Tensor:
    height = distance.shape[0]
    band = int(height * ratio)
    if band == 0: return distance
    out = distance.clone()
    reference = distance[-3:, :].reshape(-1) if band > 3 else distance[-1, :]
    reference = reference[torch.isfinite(reference) & (reference > 0)]
    if reference.numel() == 0: return out
    out[-1, :] = _trimmed_mean(reference, 0.1, 0.9)
    for i in range(1, band):
        y = height - 1 - i
        row = distance[y, :]
        valid = row[torch.isfinite(row) & (row > 0)]
        if valid.numel() == 0: continue
        weight = (band - i) / band
        out[y, :] = (1.0 - weight) * row + weight * _iqr_mean(valid)
    return out


def _trimmed_mean(values: torch.Tensor, lo_q: float, hi_q: float) -> torch.Tensor:
    lo, hi = torch.quantile(values, torch.tensor([lo_q, hi_q], device=values.device))
    kept = values[(values >= lo) & (values <= hi)]
    return kept.mean() if kept.numel() else values.median()


def _iqr_mean(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 1: return values[0]
    q25, q75 = torch.quantile(values, torch.tensor([0.25, 0.75], device=values.device))
    iqr = q75 - q25
    inliers = values[(values >= q25 - 1.5 * iqr) & (values <= q75 + 1.5 * iqr)]
    return inliers.mean() if inliers.numel() else values.median()


def _upsample_geometry(
    distance: torch.Tensor, geometry: torch.Tensor, sky: torch.Tensor, size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    geometry_cover = _bilinear(geometry.float(), size)
    sky_cover = _bilinear(sky.float(), size)
    weighted = _bilinear(torch.where(geometry, distance, torch.zeros_like(distance)), size)
    hole_cover = 1.0 - geometry_cover - sky_cover
    mask = geometry_cover > 0.5
    sky_mask = ~mask & (sky_cover >= hole_cover)
    upsampled = weighted / geometry_cover.clamp_min(0.5)
    return torch.where(mask, upsampled, torch.full_like(upsampled, float("inf"))), mask, sky_mask


def _bilinear(values: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(values.shape) == size: return values
    return F.interpolate(values[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
