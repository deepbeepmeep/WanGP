# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Splat weights:

    w(u, τ) = σ(v(u, τ)) · exp(clamp(z(u), −8, 8)) · c(u)

- v: time-varying visibility logit, a cubic B-spline with ``num_knots`` uniform knots (its own
  coefficients, not read from the trajectory basis as in RMS / BF-STVSR);
- z: time-independent importance (softmax splatting, Niklaus & Liu 2020);
- c: consistency weight from the flow reliability maps, ½/(1 + α·e) + ½/(1 + β·var) ∈ (0, 1]
  (GIMM-VFI form), α and β learned.

Everything is FP32 outside autocast. Chained sources multiply the weights of their segments.

``mode="rms"``: a single sigmoid, w = σ(v(u, τ)), as in RMS; z and c are ignored.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from postprocessing.obssplat.core.models.motion.bspline import ResidualBSpline


class Visibility(nn.Module):
    def __init__(
        self,
        num_knots: int = 4,
        clamp: float = 8.0,
        alpha: float = 1.0,
        beta: float = 1.0,
        mode: str = "decoupled",
    ):
        super().__init__()
        if mode not in ("decoupled", "rms"):
            raise ValueError(f"visibility mode {mode!r}")
        self.mode = mode
        self.spline = ResidualBSpline(num_knots)
        self.clamp = clamp
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha)))
        self.log_beta = nn.Parameter(torch.tensor(math.log(beta)))

    @property
    def num_knots(self) -> int:
        return self.spline.num_knots

    def consistency(self, err: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        """c ∈ (0, 1] from the fb-consistency error and the local flow variance (same shape)."""
        with torch.autocast(err.device.type, enabled=False):
            alpha, beta = self.log_alpha.exp(), self.log_beta.exp()
            return 0.5 / (1 + alpha * err.float()) + 0.5 / (1 + beta * var.float())

    def logit(self, coeffs: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """v(τ) ``[T, ...]`` from coefficients ``[..., K_v]`` (elementwise FMA, FP32)."""
        with torch.autocast(coeffs.device.type, enabled=False):
            coeffs = coeffs.float()
            basis = self.spline.rho_basis(tau.to(coeffs.device, torch.float32))  # [T, K_v]
            out = coeffs.new_zeros((len(tau), *coeffs.shape[:-1]))
            for k in range(self.num_knots):
                out = out + basis[:, k].view(-1, *([1] * (coeffs.ndim - 1))) * coeffs[..., k]
            return out

    def forward(
        self, coeffs: torch.Tensor, z: torch.Tensor, c: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        """Weights ``[T, ...]`` for ``coeffs [..., K_v]``, ``z`` and ``c`` of shape ``[...]``."""
        with torch.autocast(coeffs.device.type, enabled=False):
            if self.mode == "rms":
                return torch.sigmoid(self.logit(coeffs, tau))
            importance = torch.exp(z.float().clamp(-self.clamp, self.clamp))
            return torch.sigmoid(self.logit(coeffs, tau)) * importance * c.float()

    def at(self, coeffs: torch.Tensor, z: torch.Tensor, c: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Weights ``[N, ...]`` with one τ per sample (``tau [N]``)."""
        with torch.autocast(coeffs.device.type, enabled=False):
            coeffs = coeffs.float()
            basis = self.spline.rho_basis(tau.to(coeffs.device, torch.float32))  # [N, K_v]
            shape = (len(tau), *([1] * (coeffs.ndim - 2)))
            logit = coeffs.new_zeros(coeffs.shape[:-1])
            for k in range(self.num_knots):
                logit = logit + basis[:, k].view(shape) * coeffs[..., k]
            if self.mode == "rms":
                return torch.sigmoid(logit)
            importance = torch.exp(z.float().clamp(-self.clamp, self.clamp))
            return torch.sigmoid(logit) * importance * c.float()
