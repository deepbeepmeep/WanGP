# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Prepare all first-round transition flows for one direction of RVRT's two-frame clips."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from postprocessing.obssplat.core.models.encoders.rvrt.layers import flow_warp


def flows_reference(flows: torch.Tensor, backward: bool) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, h, w, _ = flows.shape
    first, second = [], []
    for i in range(t // 2):
        j = t - 2 - 2 * i if backward else 2 * i + 1
        step = -1 if backward else 1
        f01, f12, f23 = flows[:, j - step], flows[:, j], flows[:, j + step]
        f02 = f12 + flow_warp(f01, f12)
        f13 = f23 + flow_warp(f12, f23)
        first.append(torch.stack((f02, f13), 1))
        second.append(torch.stack((f12, f23 + flow_warp(f02, f23)), 1))
    shape = (0, b, 2, h, w, 2)
    return tuple(torch.stack(xs) if xs else flows.new_empty(shape) for xs in (first, second))


@triton.jit
def _warp(
    src,
    x,
    y,
    valid,
    H: tl.constexpr,
    W: tl.constexpr,
    SY: tl.constexpr,
    SX: tl.constexpr,
    SC: tl.constexpr,
    K: tl.constexpr,
):
    # Same normalized FP32 grid and inverse (align_corners=True) as flow_warp.
    x = (2.0 * x * (1.0 / max(W - 1, 1)) - 1.0 + 1.0) * (0.5 * (W - 1))
    y = (2.0 * y * (1.0 / max(H - 1, 1)) - 1.0 + 1.0) * (0.5 * (H - 1))
    x0, y0 = tl.floor(x).to(tl.int32), tl.floor(y).to(tl.int32)
    vx, vy = tl.full((K,), 0, tl.float32), tl.full((K,), 0, tl.float32)
    for corner in tl.static_range(4):
        rx, ry = corner % 2, corner // 2
        xx, yy = x0 + rx, y0 + ry
        m = valid & (xx >= 0) & (yy >= 0) & (xx < W) & (yy < H)
        weight = (x - x0 if rx else (x0 + 1) - x) * (y - y0 if ry else (y0 + 1) - y)
        off = yy * SY + xx * SX
        vx = tl.fma(tl.load(src + off, m, 0.0), weight, vx)
        vy = tl.fma(tl.load(src + off + SC, m, 0.0), weight, vy)
    return vx, vy


@triton.jit
def _compose(
    F,
    N1,
    N2,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    B: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    BACK: tl.constexpr,
    LAST: tl.constexpr,
    K: tl.constexpr,
):
    p = tl.program_id(0) * K + tl.arange(0, K)
    k = tl.program_id(1)
    i, b = k // B, k % B
    x, y = p % W, p // W
    m = p < H * W
    s: tl.constexpr = -1 if BACK else 1
    j = T - 2 - 2 * i if BACK else 2 * i + 1
    mid = F + b.to(tl.int64) * S0 + j * S1
    off = y * S2 + x * S3
    out = k.to(tl.int64) * 2 * H * W * 2
    if LAST:
        f = mid + s * S1
        dx = tl.load(f + off, m, 0.0)
        dy = tl.load(f + off + S4, m, 0.0)
        vx, vy = _warp(N1 + out, x + dx, y + dy, m, H, W, 2 * W, 2, 1, K)
        tl.store(N2 + out + (H * W + p) * 2, dx + vx, m)
        tl.store(N2 + out + (H * W + p) * 2 + 1, dy + vy, m)
    else:
        z = tl.program_id(2)
        f = mid + z * s * S1
        dx = tl.load(f + off, m, 0.0)
        dy = tl.load(f + off + S4, m, 0.0)
        vx, vy = _warp(f - s * S1, x + dx, y + dy, m, H, W, S2, S3, S4, K)
        tl.store(N1 + out + (z * H * W + p) * 2, dx + vx, m)
        tl.store(N1 + out + (z * H * W + p) * 2 + 1, dy + vy, m)
        if z == 0:
            tl.store(N2 + out + p * 2, dx, m)
            tl.store(N2 + out + p * 2 + 1, dy, m)


def _buffers(flows):
    b, t, h, w, _ = flows.shape
    shape = (t // 2, b, 2, h, w, 2)
    return flows.new_empty(shape), flows.new_empty(shape)


@torch.library.custom_op("wangp_obssplat::rvrt_branch_flows", mutates_args=(), device_types="cuda")
def branch_flows(flows: torch.Tensor, backward: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [transition,B,clip,H,W,xy] tensors, ordered for this propagation loop."""
    b, t, h, w, c = flows.shape
    if c != 2 or t % 2 != 1 or flows.dtype != torch.float32:
        raise ValueError("expected FP32 xy flows for a sequence of frame pairs")
    n1, n2 = _buffers(flows)
    if n1.numel():
        grid = (triton.cdiv(h * w, 128), b * (t // 2))
        with torch.cuda.device(flows.device):
            for last in (False, True):
                _compose[(*grid, 1 if last else 2)](
                    flows, n1, n2, t, h, w, b, *flows.stride(), backward, last, 128, enable_fp_fusion=False
                )
    return n1, n2


@branch_flows.register_fake
def _(flows, backward):
    return _buffers(flows)
