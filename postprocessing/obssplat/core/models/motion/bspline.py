# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Cubic B-spline residual trajectories.

    ρ(τ) = Σ_k c_k β³((τ − ξ_k) / h),   s(τ) = ρ(τ) − ρ(0)

with the cardinal cubic B-spline β³ (support [−2, 2]) and K uniform knots
ξ_k = (k − 1)·h, h = 1 / (K − 3), k = 0..K−1. On τ ∈ [0, 1] the four overlapping bases always
sum to one and reproduce linear functions, and ρ is C². The residual s is 0 at the keyframe
(τ = 0) and free at τ = 1, so it can correct the flow end point.

RMS (Appendix C) learns a scale and a centre per basis, β³(λ_k (τ − ξ_k)); ``knots="learned"``
implements that variant for comparison, initialised to the uniform knots.

Evaluation is FP32 (or FP64) multiply-add over K, never a (TF32-prone) matmul.
"""

from __future__ import annotations

import torch
from torch import nn


def cubic_bspline(x: torch.Tensor) -> torch.Tensor:
    """Cardinal cubic B-spline β³(x)."""
    ax = x.abs()
    inner = 2.0 / 3.0 - ax**2 + 0.5 * ax**3
    outer = (2.0 - ax).clamp(min=0) ** 3 / 6.0
    return torch.where(ax < 1, inner, outer)


def uniform_knots(
    num_knots: int, dtype: torch.dtype = torch.float64, device: torch.device | None = None
) -> tuple[torch.Tensor, float]:
    """Centres ``ξ_k`` and spacing ``h`` of ``num_knots`` uniform knots covering τ ∈ [0, 1]. Built
    directly on ``device`` (exact integers, one IEEE product each), so no host copy is needed."""
    if num_knots < 4:
        raise ValueError(f"a cubic B-spline needs at least 4 knots, got {num_knots}")
    h = 1.0 / (num_knots - 3)
    return (torch.arange(num_knots, dtype=dtype, device=device) - 1.0) * h, h


class ResidualBSpline(nn.Module):
    """Maps coefficients ``[..., K]`` to the residual ``s(τ)`` on a grid of τ values."""

    def __init__(self, num_knots: int = 16, knots: str = "uniform"):
        super().__init__()
        if knots not in ("uniform", "learned"):
            raise ValueError(f"knots must be 'uniform' or 'learned', got {knots!r}")
        self.num_knots = num_knots
        self.learned = knots == "learned"
        if self.learned:
            centres, h = uniform_knots(num_knots, torch.float32)
            self.centres = nn.Parameter(centres)
            self.scales = nn.Parameter(torch.full((num_knots,), 1.0 / h))

    def rho_basis(self, tau: torch.Tensor) -> torch.Tensor:
        """``[T, K]``: β³(λ_k (τ − ξ_k)) in the dtype of ``tau``."""
        if self.learned:
            centres, scales = self.centres.to(tau.dtype), self.scales.to(tau.dtype)
        else:  # computed in the dtype of tau, so module dtype casts cannot degrade them
            centres, h = uniform_knots(self.num_knots, tau.dtype, tau.device)
            scales = 1.0 / h
        return cubic_bspline(scales * (tau[:, None] - centres))

    def basis(self, tau: torch.Tensor) -> torch.Tensor:
        """``[T, K]`` basis of the residual: ``s(τ) = Σ_k c_k basis[τ, k]``."""
        return self.rho_basis(tau) - self.rho_basis(torch.zeros_like(tau[:1]))

    def forward(self, coeffs: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """``coeffs [..., K]`` (FP32 / FP64), ``tau [T]`` → residual ``[T, ...]``."""
        if coeffs.shape[-1] != self.num_knots:
            raise ValueError(f"expected {self.num_knots} coefficients, got {coeffs.shape[-1]}")
        if coeffs.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"trajectory coefficients must be float32/float64, got {coeffs.dtype}")
        basis = self.basis(tau.to(coeffs.dtype))
        out = coeffs.new_zeros((len(tau), *coeffs.shape[:-1]))
        for k in range(self.num_knots):  # elementwise FMA over K, no matmul
            out = out + basis[:, k].view(-1, *([1] * (coeffs.ndim - 1))) * coeffs[..., k]
        return out

    def per_sample(self, coeffs: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """``coeffs [N, ..., K]`` with one τ per sample ``tau [N]`` → residual ``[N, ...]``."""
        if coeffs.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"trajectory coefficients must be float32/float64, got {coeffs.dtype}")
        basis = self.basis(tau.to(coeffs.dtype))  # [N, K]
        shape = (len(tau), *([1] * (coeffs.ndim - 2)))
        out = coeffs.new_zeros(coeffs.shape[:-1])
        for k in range(self.num_knots):
            out = out + basis[:, k].view(shape) * coeffs[..., k]
        return out
