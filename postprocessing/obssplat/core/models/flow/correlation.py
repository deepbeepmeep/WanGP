# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""The four-level RAFT correlation lookup, in the layout of the motion convolution."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def lookup_reference(coords: torch.Tensor, pyramid: list[torch.Tensor]) -> torch.Tensor:
    from postprocessing.obssplat.core.models.flow.raft import _lookup

    return _lookup(coords, pyramid, 4).to(dtype=torch.bfloat16, memory_format=torch.channels_last)


@triton.jit
def _corner(P, base, x, y, m, H: tl.constexpr, W: tl.constexpr):
    return tl.load(P + base + y * W + x, m & (x >= 0) & (x < W) & (y >= 0) & (y < H), 0.0)


@triton.jit
def _level(P, p, cx, cy, k, m, H: tl.constexpr, W: tl.constexpr, LV: tl.constexpr):
    x = cx[:, None] * (0.5**LV) + (k // 9 - 4)[None, :]
    y = cy[:, None] * (0.5**LV) + (k % 9 - 4)[None, :]
    # Mirror the align_corners=True normalization and the sampler's inverse in FP32.
    x = (((2.0 * x) * (1.0 / (W - 1)) - 1.0) + 1.0) * (0.5 * (W - 1))
    y = (((2.0 * y) * (1.0 / (H - 1)) - 1.0) + 1.0) * (0.5 * (H - 1))
    x0, y0 = tl.floor(x).to(tl.int32), tl.floor(y).to(tl.int32)
    dx, dy = x - x0, y - y0
    base = (p.to(tl.int64) * H * W)[:, None]
    a = _corner(P, base, x0, y0, m, H, W)
    b = _corner(P, base, x0 + 1, y0, m, H, W)
    c = _corner(P, base, x0, y0 + 1, m, H, W)
    d = _corner(P, base, x0 + 1, y0 + 1, m, H, W)
    return a * ((1.0 - dx) * (1.0 - dy)) + b * (dx * (1.0 - dy)) + c * ((1.0 - dx) * dy) + d * (dx * dy)


@triton.jit
def _sample(
    XY,
    P0,
    P1,
    P2,
    P3,
    OUT,
    N,
    H: tl.constexpr,
    W: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    M: tl.constexpr,
    PITCH: tl.constexpr = 81,
):
    p = tl.program_id(0) * M + tl.arange(0, M)
    level = tl.program_id(1)
    k = tl.arange(0, 128)
    mask = (p < N)[:, None] & (k < 81)[None, :]
    a = p // (H * W) * S0 + (p // W % H) * S2 + (p % W) * S3
    cx = tl.load(XY + a, p < N, 0.0)
    cy = tl.load(XY + a + S1, p < N, 0.0)
    if level == 0:
        v = _level(P0, p, cx, cy, k, mask, H, W, 0)
    elif level == 1:
        v = _level(P1, p, cx, cy, k, mask, H // 2, W // 2, 1)
    elif level == 2:
        v = _level(P2, p, cx, cy, k, mask, H // 4, W // 4, 2)
    else:
        v = _level(P3, p, cx, cy, k, mask, H // 8, W // 8, 3)
    tl.store(
        OUT + p[:, None].to(tl.int64) * (4 * PITCH) + level * PITCH + k[None, :],
        v,
        (p < N)[:, None] & (k < PITCH)[None, :],
    )


@torch.library.custom_op("wangp_obssplat::raft_lookup", mutates_args=(), device_types="cuda")
def lookup(coords: torch.Tensor, pyramid: list[torch.Tensor]) -> torch.Tensor:
    b, c, h, w = coords.shape
    n = b * h * w
    if (
        c != 2
        or coords.dtype != torch.float32
        or min(h, w) < 16
        or len(pyramid) != 4
        or any(
            p.shape != (n, 1, h >> i, w >> i)
            or not p.is_contiguous()
            or p.dtype != torch.float32
            or p.device != coords.device
            for i, p in enumerate(pyramid)
        )
    ):
        raise ValueError("invalid RAFT correlation pyramid")
    out = coords.new_empty((b, h, w, 324), dtype=torch.bfloat16)
    with torch.cuda.device(coords.device):
        _sample[(triton.cdiv(n, 16), 4)](
            coords, *pyramid, out, n, h, w, *coords.stride(), 16, enable_fp_fusion=False
        )
    return out.permute(0, 3, 1, 2)


@lookup.register_fake
def _(coords, pyramid):
    b, _, h, w = coords.shape
    return coords.new_empty((b, h, w, 324), dtype=torch.bfloat16).permute(0, 3, 1, 2)
