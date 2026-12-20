# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Final BF16 head bias and subpixel shuffle into the FP32 RGB base."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def finish_reference(head: torch.Tensor, bias: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    if base.ndim == 5:
        base = F.pixel_shuffle(base.flatten(3).permute(0, 3, 1, 2), 4)
    return base + F.pixel_shuffle(head + bias.bfloat16()[None, :, None, None], 4).float()


@triton.jit
def _finish(HEAD, BIAS, BASE, OUT, H: tl.constexpr, W: tl.constexpr, M: tl.constexpr, PACKED: tl.constexpr):
    batch = tl.program_id(1).to(tl.int64)
    px = tl.program_id(0) * M + tl.arange(0, M)
    ok = px < H * W
    # One head channel is (colour, sub-row, sub-column) at an LR pixel.
    k = tl.arange(0, 64)
    packed = ((batch * H * W + px) * 48)[:, None] + k[None, :]
    mask = ok[:, None] & (k < 48)[None, :]
    value = tl.load(HEAD + packed, mask, 0.0).to(tl.float32)
    bias = tl.load(BIAS + k, k < 48, 0.0).to(tl.bfloat16).to(tl.float32)
    residual = (value + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    hr = (batch * 48 * H * W + (px // W) * (16 * W) + (px % W) * 4)[:, None] + (
        k // 16 * (16 * H * W) + k // 4 % 4 * (4 * W) + k % 4
    )[None, :]
    tl.store(OUT + hr, residual + tl.load(BASE + (packed if PACKED else hr), mask, 0.0), mask)


@torch.library.custom_op("wangp_obssplat::finish_rgb", mutates_args=(), device_types="cuda")
def finish_rgb(head: torch.Tensor, bias: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    b, c, h, w = head.shape
    if (
        c != 48
        or bias.shape != (48,)
        or base.shape not in ((b, 3, 4 * h, 4 * w), (b, h, w, 3, 16))
        or not head.is_contiguous(memory_format=torch.channels_last)
        or head.dtype != torch.bfloat16
        or any(t.dtype != torch.float32 or t.device != head.device for t in (base, bias))
    ):
        raise ValueError("expected channels-last BF16 subpixel head and matching FP32 bias and base")
    out = base.new_empty((b, 3, 4 * h, 4 * w))
    with torch.cuda.device(head.device):
        _finish[(triton.cdiv(h * w, 32), b)](
            head, bias.contiguous(), base.contiguous(), out, h, w, 32, base.ndim == 5
        )
    return out


@finish_rgb.register_fake
def _(head, bias, base):
    b, _, h, w = head.shape
    return base.new_empty((b, 3, 4 * h, 4 * w))
