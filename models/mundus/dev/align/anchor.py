# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Anchoring predicted depth to known depth: a local affine fit in disparity, then a smooth correction of the seam."""

import torch
import torch.nn.functional as F
from torch import Tensor

from models.mundus.dev.align.harmonic import weighted_harmonic
from models.mundus.dev.align.plateaus import snap_between_plateaus, snap_to_plateaus, step_band

MIN_KNOWN = 16
SOLVE_SIZE = 1024
EDGE_SIGMA = 0.02
SOLVE_ITERATIONS = 1500
REGRESSION_SIZE = 512
REGRESSION_LENGTH = 32.0
REGRESSION_ROUNDS = 3
REGRESSION_RIDGE = 0.05
REGRESSION_PRIOR = 0.02
TUKEY = 4.685
SEAM_LENGTH = 12.0
ANCHOR_CHUNK = 7


def anchor_views(
    predictions: Tensor,
    z_known: Tensor,
    known: Tensor,
    device: torch.device | str,
    chunk: int = ANCHOR_CHUNK,
) -> Tensor:
    """Fit predicted depth views to the pixels whose depth is known, and return depth in the known scale."""
    out = torch.empty(predictions.shape, dtype=torch.float32, device=device)
    for start in range(0, len(predictions), chunk):
        part = slice(start, start + chunk)
        out[part] = _anchor_batch(
            predictions[part].to(device, torch.float32),
            z_known[part].to(device, torch.float32),
            known[part].to(device),
        )
    return out


def local_affine(
    disparity: Tensor,
    known_disparity: Tensor,
    known: Tensor,
    log_prediction: Tensor,
) -> tuple[Tensor, Tensor]:
    """Fit a gain and an offset of disparity that change smoothly over the image and stop at depth edges."""
    size = disparity.shape[-1]
    small = min(size, REGRESSION_SIZE)
    weight_x, weight_y = _edge_weights(_area(log_prediction, small))
    nothing = torch.zeros((small, small), dtype=torch.bool, device=disparity.device)
    screen = (small / REGRESSION_SIZE / REGRESSION_LENGTH) ** 2
    gain0 = torch.stack(
        [
            (target[mask] / pred[mask]).median()
            for pred, target, mask in zip(disparity, known_disparity, known, strict=True)
        ]
    )[:, None, None]
    offset0 = torch.stack(
        [
            (target[mask] - prior * pred[mask]).median()
            for pred, target, mask, prior in zip(disparity, known_disparity, known, gain0, strict=True)
        ]
    )[:, None, None]
    gain, offset = gain0, offset0
    weight = known.float()
    for _ in range(REGRESSION_ROUNDS):
        moments = torch.stack(
            [
                _area(weight * value, small)
                for value in (
                    torch.ones_like(disparity),
                    disparity,
                    known_disparity,
                    disparity * disparity,
                    disparity * known_disparity,
                )
            ],
            dim=1,
        )
        sums = weighted_harmonic(
            moments,
            nothing,
            weight_x[:, None],
            weight_y[:, None],
            screen,
            iterations=SOLVE_ITERATIONS,
        )
        mass, pred_sum, target_sum, square_sum, cross_sum = sums.unbind(1)
        ridge_gain = REGRESSION_RIDGE * mass + REGRESSION_PRIOR
        square = square_sum + ridge_gain
        count = mass + REGRESSION_PRIOR
        cross = cross_sum + ridge_gain * gain0
        target_total = target_sum + REGRESSION_PRIOR * offset0
        determinant = (square * count - pred_sum * pred_sum).clamp_min(1e-12)
        gain = _up((count * cross - pred_sum * target_total) / determinant, size)
        offset = _up((square * target_total - pred_sum * cross) / determinant, size)
        weight = _tukey_weights(known_disparity - gain * disparity - offset, known)
    return gain, offset


def _anchor_batch(predictions: Tensor, z_known: Tensor, known: Tensor) -> Tensor:
    positive = torch.isfinite(predictions) & (predictions > 0)
    predictions = torch.stack(
        [torch.where(mask, view, view[mask].max()) for view, mask in zip(predictions, positive, strict=True)]
    )
    log_prediction = predictions.clamp_min(1e-4).log()
    known = known & torch.isfinite(z_known) & (z_known > 0)
    out = torch.empty_like(predictions)
    views: list[int] = []
    for index, (prediction, support) in enumerate(zip(predictions, known, strict=True)):
        if int(support.sum()) >= MIN_KNOWN:
            views.append(index)
        else:
            out[index] = snap_between_plateaus(prediction, support)
    if not views:
        return out
    log_prediction, z_known, known = log_prediction[views], z_known[views], known[views]
    disparity = (-log_prediction).exp()
    known_disparity = torch.where(known, 1.0 / z_known.clamp_min(1e-4), torch.zeros_like(disparity))
    scale = torch.stack([view[mask].median() for view, mask in zip(disparity, known, strict=True)])[:, None, None]
    gain, offset = local_affine(disparity / scale, known_disparity / scale, known, log_prediction)
    fit = (gain * disparity / scale + offset) * scale
    residual = torch.where(known, known_disparity - fit, torch.zeros_like(fit))
    fit = fit + _seam(residual, known, log_prediction, min(predictions.shape[-1], SOLVE_SIZE))
    log_depth = torch.where(known, z_known.clamp_min(1e-4).log(), -fit.clamp_min(1e-6).log())
    for index, view in enumerate(views):
        depth = snap_to_plateaus(log_depth[index], step_band(log_prediction[index]), ~known[index]).exp()
        out[view] = snap_between_plateaus(depth, known[index])
    return out


def _tukey_weights(residual: Tensor, known: Tensor) -> Tensor:
    weight = torch.zeros_like(residual)
    for index, support in enumerate(known):
        values = residual[index][support]
        sigma = 1.4826 * (values - values.median()).abs().median().clamp_min(1e-6)
        ratio = values / (TUKEY * sigma)
        weight[index][support] = torch.where(ratio.abs() < 1, (1 - ratio * ratio) ** 2, torch.zeros_like(ratio))
    return weight


def _seam(residual: Tensor, known: Tensor, log_prediction: Tensor, solve_size: int) -> Tensor:
    coverage = _area(known.float(), solve_size)
    known_small = coverage > 0.5
    initial = torch.where(
        known_small,
        _area(residual, solve_size) / coverage.clamp_min(1e-6),
        torch.zeros_like(coverage),
    )
    weight_x, weight_y = _edge_weights(_area(log_prediction, solve_size))
    screen = (solve_size / SOLVE_SIZE / SEAM_LENGTH) ** 2
    solved = weighted_harmonic(initial, known_small, weight_x, weight_y, screen, iterations=SOLVE_ITERATIONS)
    return _up(solved, residual.shape[-1])


def _edge_weights(log_small: Tensor) -> tuple[Tensor, Tensor]:
    weight_x = torch.exp(-(((log_small[..., :, 1:] - log_small[..., :, :-1]).abs() / EDGE_SIGMA) ** 2))
    weight_y = torch.exp(-(((log_small[..., 1:, :] - log_small[..., :-1, :]).abs() / EDGE_SIGMA) ** 2))
    return weight_x, weight_y


def _area(values: Tensor, size: int) -> Tensor:
    return F.interpolate(values[:, None], size=(size, size), mode="area")[:, 0]


def _up(values: Tensor, size: int) -> Tensor:
    return F.interpolate(values[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
