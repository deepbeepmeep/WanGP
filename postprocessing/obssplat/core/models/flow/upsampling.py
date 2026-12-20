# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Convex upsampling of the final RAFT flow, without an expanded FP32 mask."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torchvision.models.optical_flow.raft import upsample_flow
from triton.language.extra.cuda import libdevice


def convex_reference(flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    with torch.autocast(flow.device.type, enabled=False):
        return upsample_flow(flow, mask.float())


@triton.jit
def _convex(
    F,
    MASK,
    OUT,
    H: tl.constexpr,
    W: tl.constexpr,
    FS0: tl.constexpr,
    FS1: tl.constexpr,
    FS2: tl.constexpr,
    FS3: tl.constexpr,
    MS0: tl.constexpr,
    MS1: tl.constexpr,
    MS2: tl.constexpr,
    MS3: tl.constexpr,
    K: tl.constexpr,
):
    b = tl.program_id(1)
    k = tl.arange(0, K)
    p = tl.program_id(0) * (K // 64) + k // 64
    y, x = p // W, p % W
    sub = k % 64
    t = tl.arange(0, 16)
    mi = (b * MS0 + y * MS2 + x * MS3 + sub * MS1)[None, :] + (64 * MS1 * t)[:, None]
    logits = tl.load(MASK + mi, (t < 9)[:, None] & (p < H * W)[None, :], -float("inf")).to(tl.float32)
    a = libdevice.exp(logits - tl.max(logits, axis=0)[None, :])
    a = tl.div_rn(a, tl.sum(a, axis=0)[None, :])
    iy = y[None, :] + (t // 3 - 1)[:, None]
    ix = x[None, :] + (t % 3 - 1)[:, None]
    valid = (t < 9)[:, None] & (iy >= 0) & (iy < H) & (ix >= 0) & (ix < W)
    base = b * FS0 + iy * FS2 + ix * FS3
    for c in tl.static_range(2):
        f = tl.load(F + base + c * FS1, valid, 0.0)
        out = tl.sum(a * (8.0 * f), axis=0)
        j = ((b.to(tl.int64) * 2 + c) * H * 8 + y * 8 + sub // 8) * W * 8 + x * 8 + sub % 8
        tl.store(OUT + j, out, p < H * W)


@torch.library.custom_op("wangp_obssplat::raft_convex_flow", mutates_args=(), device_types="cuda")
def convex_flow(flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n, c, h, w = flow.shape
    if (
        c != 2
        or flow.dtype != torch.float32
        or mask.shape != (n, 576, h, w)
        or mask.dtype not in (torch.bfloat16, torch.float32)
        or flow.device != mask.device
    ):
        raise ValueError("invalid convex flow/mask")
    out = flow.new_empty((n, c, h * 8, w * 8))
    with torch.cuda.device(flow.device):
        _convex[(triton.cdiv(h * w, 4), n)](
            flow, mask, out, h, w, *flow.stride(), *mask.stride(), 256, enable_fp_fusion=False
        )
    return out


@convex_flow.register_fake
def _(flow, mask):
    n, c, h, w = flow.shape
    return flow.new_empty((n, c, h * 8, w * 8))
