# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""IART-style implicit alignment (Xu et al., "Enhancing Video Super-Resolution via Implicit
Resampling-based Alignment", CVPR 2024).

Replaces bilinear backward warping of features ``y`` towards a target frame. For every target
pixel u with flow f(u):

- the integer part of u + f(u) selects a ``window × window`` patch of y (clamped at the border,
  IART's "duplicate" padding);
- the query is the target feature x(u) concatenated with a sinusoidal encoding of the fractional
  offset; keys / values are the patch features concatenated with an encoding of their position
  in the patch;
- one multi-head cross-attention over the patch gives the aligned feature.

IART adds the encodings to features tiled to the encoding width; here they are concatenated
and projected, which is equivalent in expressiveness. Positions are FP32; tensors channels-last.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def sine_scale(window: int) -> float:
    """The factor of the positions in :func:`sine_encoding`."""
    return 2 * math.pi / (window + 1e-6)


def sine_dim_t(num_feats: int, temperature: float = 10000.0, device=None) -> torch.Tensor:
    """The per-feature divisors of :func:`sine_encoding` ``[num_feats]`` (FP32)."""
    dim_t = torch.arange(num_feats, device=device, dtype=torch.float32)
    return temperature ** (2 * torch.div(dim_t, 2, rounding_mode="trunc") / num_feats)


def sine_encoding(
    points: torch.Tensor, num_feats: int, window: int, temperature: float = 10000.0
) -> torch.Tensor:
    """IART's point encoding: ``points [..., 2]`` (y, x) in window units → ``[..., 2 · num_feats]``."""
    scale = sine_scale(window)
    dim_t = sine_dim_t(num_feats, temperature, points.device)
    out = []
    for axis in (0, 1):  # y then x, as IART
        pos = points[..., axis : axis + 1].float() * scale / dim_t
        out.append(torch.stack([pos[..., 0::2].sin(), pos[..., 1::2].cos()], dim=-1).flatten(-2))
    return torch.cat(out, dim=-1)


class ImplicitWarp(nn.Module):
    """Aligns ``y [N, H, W, C]`` to the target frame with features ``x [N, H, W, C]`` and flow
    ``[N, H, W, 2]`` (x, y; target → source, LR px). Returns ``[N, H, W, C]``.
    """

    def __init__(self, dim: int, heads: int, pe_dim: int = 32, window: int = 2):
        super().__init__()
        if dim % heads or pe_dim % 4:
            raise ValueError(f"dim {dim} must divide into {heads} heads and pe_dim {pe_dim} by 4")
        self.dim, self.heads, self.pe_dim, self.window = dim, heads, pe_dim, window
        self.q = nn.Linear(dim + pe_dim, dim)
        self.k = nn.Linear(dim + pe_dim, dim)
        self.v = nn.Linear(dim + pe_dim, dim)
        offsets = torch.stack(
            torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij"), dim=-1
        ).reshape(-1, 2)  # (dy, dx) of the patch positions
        self.register_buffer("offsets", offsets, persistent=False)
        self.register_buffer(
            "patch_encoding", sine_encoding(offsets.float(), pe_dim // 2, window), persistent=False
        )

    def forward(
        self, y: torch.Tensor, x: torch.Tensor, flow: torch.Tensor
    ) -> torch.Tensor:
        n, h, w, c = y.shape
        taps = self.window**2
        if not torch.is_grad_enabled() and y.is_cuda and n * h * w > 65536:
            return self._forward_cuda_chunked(y, x, flow)
        with torch.autocast(y.device.type, enabled=False):
            flow = flow.float()
            ys, xs = torch.meshgrid(
                torch.arange(h, device=y.device, dtype=flow.dtype),
                torch.arange(w, device=y.device, dtype=flow.dtype),
                indexing="ij",
            )
            pos = torch.stack([ys + flow[..., 1], xs + flow[..., 0]], dim=-1)  # (y, x)
            base = pos.floor()
            frac = pos - base  # [N, H, W, 2], differentiable w.r.t. the flow
            idx = base.long().unsqueeze(-2) + self.offsets  # [N, H, W, taps, 2]
            iy, ix = idx[..., 0].clamp(0, h - 1), idx[..., 1].clamp(0, w - 1)
            frac_encoding = sine_encoding(frac, self.pe_dim // 2, self.window)
        flat = (iy * w + ix).reshape(n, h * w * taps, 1).expand(-1, -1, c)
        patch = y.reshape(n, h * w, c).gather(1, flat).view(n, h, w, taps, c)
        patch_enc = self.patch_encoding.to(y.dtype).expand(n, h, w, taps, self.pe_dim)
        keys_in = torch.cat([patch, patch_enc], dim=-1)
        query = self.q(torch.cat([x, frac_encoding.to(x.dtype)], dim=-1))  # [N, H, W, C]
        key, value = self.k(keys_in), self.v(keys_in)  # [N, H, W, taps, C]
        # one query and `taps` keys per pixel and head: elementwise softmax attention (SDPA would put
        # N·H·W in a CUDA grid dimension and fail beyond 65 535 pixels)
        d = c // self.heads
        query = query.view(n, h, w, 1, self.heads, d)
        key = key.view(n, h, w, taps, self.heads, d)
        value = value.view(n, h, w, taps, self.heads, d)
        attn = (
            ((query * key).sum(-1) * d**-0.5).float().softmax(dim=3).to(value.dtype)
        )  # [N, H, W, taps, heads]
        return (attn.unsqueeze(-1) * value).sum(3).reshape(n, h, w, c)

    def _forward_cuda_chunked(self, y: torch.Tensor, x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """Row-chunked no-grad CUDA fallback that bounds intermediate ``[N, H, W, taps, C+pe]`` VRAM."""
        n, h, w, c = y.shape
        taps = self.window**2
        d = c // self.heads
        row_chunk = max(16, min(h, 32768 // max(w, 1)))
        xs = torch.arange(w, device=y.device, dtype=torch.float32)
        y_flat = y.reshape(n, h * w, c)
        out = x.new_empty((n, h, w, c))
        for b_idx in range(n):
            y_src = y_flat[b_idx : b_idx + 1]
            for y0 in range(0, h, row_chunk):
                y1 = min(h, y0 + row_chunk)
                rows = y1 - y0
                with torch.autocast(y.device.type, enabled=False):
                    fl = flow[b_idx : b_idx + 1, y0:y1].float()
                    ys = torch.arange(y0, y1, device=y.device, dtype=torch.float32)
                    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                    pos = torch.stack([gy + fl[..., 1], gx + fl[..., 0]], dim=-1)
                    base = pos.floor()
                    frac = pos - base
                    idx = base.long().unsqueeze(-2) + self.offsets
                    iy, ix = idx[..., 0].clamp(0, h - 1), idx[..., 1].clamp(0, w - 1)
                    frac_encoding = sine_encoding(frac, self.pe_dim // 2, self.window)
                flat = (iy * w + ix).reshape(1, rows * w * taps, 1).expand(-1, -1, c)
                patch = y_src.gather(1, flat).view(1, rows, w, taps, c)
                patch_enc = self.patch_encoding.to(y.dtype).expand(1, rows, w, taps, self.pe_dim)
                keys_in = torch.cat([patch, patch_enc], dim=-1)
                x_strip = x[b_idx : b_idx + 1, y0:y1]
                query = self.q(torch.cat([x_strip, frac_encoding.to(x.dtype)], dim=-1))
                key, value = self.k(keys_in), self.v(keys_in)
                query = query.view(1, rows, w, 1, self.heads, d)
                key = key.view(1, rows, w, taps, self.heads, d)
                value = value.view(1, rows, w, taps, self.heads, d)
                attn = ((query * key).sum(-1) * d**-0.5).float().softmax(dim=3).to(value.dtype)
                out[b_idx : b_idx + 1, y0:y1] = (attn.unsqueeze(-1) * value).sum(3).reshape(1, rows, w, c)
        return out
