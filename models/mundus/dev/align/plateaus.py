# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Keeping depth steps sharp: a pixel between two surfaces joins one of them."""

import torch
import torch.nn.functional as F
from torch import Tensor

STEP_GRADIENT = 0.02
STEP_RATIO = 3.0
STEP_WINDOW = 15
STEP_DILATION = 2
SNAP_RADIUS = 4
NEAR_SHARE = 0.25
PLATEAU_WINDOW = 9
PLATEAU_RANGE = 0.20
PLATEAU_MARGIN = 0.05


def step_band(log_depth: Tensor) -> Tensor:
    """Find the pixels on or beside a depth step."""
    return _band(_gradient_norm(log_depth), 2 * STEP_DILATION + 1)


def snap_to_plateaus(log_depth: Tensor, band: Tensor, hole: Tensor) -> Tensor:
    """Move the pixels of a step band to the nearer or the farther surface; in a hole, mostly to the farther one."""
    window = 2 * SNAP_RADIUS + 1
    inf = torch.tensor(float("inf"), device=log_depth.device)
    low = _min_pool(torch.where(band, inf, log_depth), window)
    high = _max_pool(torch.where(band, -inf, log_depth), window)
    snappable = band & torch.isfinite(low) & torch.isfinite(high)
    nearest = torch.where((log_depth - low).abs() <= (high - log_depth).abs(), low, high)
    far_leaning = torch.where(log_depth - low <= NEAR_SHARE * (high - low), low, high)
    return torch.where(snappable, torch.where(hole, far_leaning, nearest), log_depth)


def snap_between_plateaus(depth: Tensor, known: Tensor) -> Tensor:
    """Remove depths that hang between two surfaces, except where the depth is known."""
    valid = torch.isfinite(depth) & (depth > 0)
    log_depth = torch.where(valid, depth.clamp_min(1e-6).log(), torch.zeros_like(depth))
    low = _min_pool(torch.where(valid, log_depth, torch.full_like(log_depth, 1e9)), PLATEAU_WINDOW)
    high = _max_pool(torch.where(valid, log_depth, torch.full_like(log_depth, -1e9)), PLATEAU_WINDOW)
    band = _band(_gradient_norm(log_depth) * valid, PLATEAU_WINDOW)
    step = valid & ~known & band & (high - low > torch.tensor(1.0 + PLATEAU_RANGE).log())
    margin = torch.tensor(1.0 + PLATEAU_MARGIN).log()
    middle = step & (log_depth - low > margin) & (high - log_depth > margin)
    snapped = torch.where((log_depth - low) <= (high - log_depth), low, high)
    return torch.where(middle, snapped.exp(), depth)


def _band(gradient: Tensor, window: int) -> Tensor:
    typical = F.avg_pool2d(gradient[None, None], STEP_WINDOW, 1, STEP_WINDOW // 2, count_include_pad=False)[0, 0]
    core = ((gradient > STEP_GRADIENT) & (gradient > STEP_RATIO * typical)).float()
    return _max_pool(core, window) > 0.5


def _gradient_norm(values: Tensor) -> Tensor:
    gradient_x = torch.zeros_like(values)
    gradient_y = torch.zeros_like(values)
    gradient_x[:, 1:-1] = 0.5 * (values[:, 2:] - values[:, :-2])
    gradient_y[1:-1] = 0.5 * (values[2:] - values[:-2])
    return torch.hypot(gradient_x, gradient_y)


def _max_pool(values: Tensor, window: int) -> Tensor:
    return F.max_pool2d(values[None, None], window, 1, window // 2)[0, 0]


def _min_pool(values: Tensor, window: int) -> Tensor:
    return -F.max_pool2d(-values[None, None], window, 1, window // 2)[0, 0]
