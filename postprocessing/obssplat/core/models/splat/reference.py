# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Differentiable reference splat.

For one source with points n at HR positions p_n = (x_n, y_n) (HR pixel j has its centre at j;
LR pixel i lands at 4i + 1.5 for zero motion), weights w_n and payload f_n ∈ R^C:

    A(v) = Σ_n w_n [f_n, 1] K(v − p_n),   K = separable Gaussian (σ = 1 HR px, 7 taps) ∗ bilinear

computed as a bilinear scatter followed by the blur. Outputs are the normalised map
X = A[:C] / (A[C] + ε) and the log-coverage k = log(A[C] + ε).

Accumulation runs on a grid padded by the blur radius, so points just outside the image still
contribute their Gaussian tails; contributions beyond the padding cannot reach the image and
are dropped. Everything runs in FP32 (or FP64) outside autocast; positions in half precision
are rejected (BF16 rounds HR coordinates to whole pixels). The fused Triton kernels are
tested against this module.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SIGMA = 1.0
RADIUS = 3  # 7 taps


def gaussian_taps(
    sigma: float = SIGMA, radius: int = RADIUS, dtype=torch.float32, device=None
) -> torch.Tensor:
    """Normalised 1-D Gaussian taps ``[2 * radius + 1]``."""
    x = torch.arange(-radius, radius + 1, dtype=torch.float64)
    taps = torch.exp(-0.5 * (x / sigma) ** 2)
    return (taps / taps.sum()).to(dtype=dtype, device=device)


def _check(payload: torch.Tensor, pos: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if pos.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"splat positions must be float32/float64, got {pos.dtype}")
    if payload.ndim != 3 or pos.shape != (*payload.shape[:2], 2) or weight.shape != payload.shape[:2]:
        raise ValueError(
            f"expected payload [B, N, C], pos [B, N, 2], weight [B, N]; got "
            f"{tuple(payload.shape)}, {tuple(pos.shape)}, {tuple(weight.shape)}"
        )
    return pos.dtype


def bilinear_scatter(
    values: torch.Tensor, pos: torch.Tensor, hw: tuple[int, int], pad: int = 0
) -> torch.Tensor:
    """Scatters ``values [B, N, C]`` at ``pos [B, N, 2]`` (x, y) onto a ``[B, C, H + 2·pad, W + 2·pad]``
    grid whose pixel ``(pad, pad)`` is image pixel (0, 0). Corners outside the grid are dropped."""
    batch, _, channels = values.shape
    height, width = hw[0] + 2 * pad, hw[1] + 2 * pad
    x, y = pos[..., 0] + pad, pos[..., 1] + pad
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    out = values.new_zeros(batch, height * width, channels)
    inplace = not torch.is_grad_enabled()
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xi, yi = x0 + dx, y0 + dy
            valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
            index = (
                (yi.clamp(0, height - 1) * width + xi.clamp(0, width - 1))
                .unsqueeze(-1)
                .expand(-1, -1, channels)
            )
            contrib = values * (wx * wy * valid).unsqueeze(-1)
            if inplace:
                out.scatter_add_(1, index, contrib)
            else:
                out = out.scatter_add(1, index, contrib)
            del index, contrib
    return out.transpose(1, 2).reshape(batch, channels, height, width)


def blur(grid: torch.Tensor, sigma: float = SIGMA, radius: int = RADIUS) -> torch.Tensor:
    """Separable Gaussian blur with zero padding, per channel.

    The result must be exactly zero wherever the 7 × 7 window holds only zeros: the normalisation
    X = A / (coverage + ε) turns any residue there into payload-sized noise (ε = 1e-6). cuDNN's
    depthwise convolution is exact there; the CPU convolution backend switches to a transform-based
    algorithm for larger batches and leaves ~1e-7-relative residues (seen as batch-dependent
    outputs, 0.08 after normalisation). On the CPU the blur is therefore a direct sum of shifted
    slices (fixed order, batch-independent).
    """
    taps = gaussian_taps(sigma, radius, grid.dtype, grid.device)
    if grid.device.type == "cpu":
        h, w = grid.shape[-2:]
        x = F.pad(grid, (radius, radius))
        out = sum(taps[i] * x[..., i : i + w] for i in range(2 * radius + 1))
        y = F.pad(out, (0, 0, radius, radius))
        return sum(taps[i] * y[..., i : i + h, :] for i in range(2 * radius + 1))
    channels = grid.shape[1]
    out = F.conv2d(
        grid, taps.view(1, 1, 1, -1).expand(channels, 1, 1, -1), padding=(0, radius), groups=channels
    )
    return F.conv2d(
        out, taps.view(1, 1, -1, 1).expand(channels, 1, -1, 1), padding=(radius, 0), groups=channels
    )


def accumulate(
    payload: torch.Tensor, pos: torch.Tensor, weight: torch.Tensor, hw: tuple[int, int], sigma: float = SIGMA
) -> torch.Tensor:
    """Raw accumulator ``A [B, C + 1, H, W]``: weighted payload channels and the weight channel."""
    dtype = _check(payload, pos, weight)
    with torch.autocast(pos.device.type, enabled=False):
        values = torch.cat([payload.to(dtype), torch.ones_like(weight, dtype=dtype).unsqueeze(-1)], dim=-1)
        values = values * weight.to(dtype).unsqueeze(-1)
        grid = blur(bilinear_scatter(values, pos, hw, pad=RADIUS), sigma)
        return grid[..., RADIUS : RADIUS + hw[0], RADIUS : RADIUS + hw[1]]


def normalize(acc: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """``(X [B, C, H, W], log_coverage [B, 1, H, W])`` from an accumulator."""
    coverage = acc[:, -1:] + eps
    return acc[:, :-1] / coverage, torch.log(coverage)


def splat(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    hw: tuple[int, int],
    sigma: float = SIGMA,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalised splat of one source per batch item (fold sources into the batch for several)."""
    return normalize(accumulate(payload, pos, weight, hw, sigma), eps)


def lr_to_hr(coords: torch.Tensor, scale: int = 4) -> torch.Tensor:
    """LR pixel coordinates → HR pixel coordinates (MATLAB bicubic centre alignment)."""
    return scale * coords + (scale - 1) / 2
