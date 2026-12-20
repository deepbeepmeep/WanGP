# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Small-channel RGB and conditioning projections at the entrance to RVRT."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def shallow_reference(frames, cond, mean, std, rgb_weight, rgb_bias, cond_weight, cond_bias, pad):
    def conv(x, w, b):
        y = F.conv2d(
            x.flatten(0, 1).bfloat16().contiguous(memory_format=torch.channels_last),
            w.bfloat16(),
            b.bfloat16(),
            padding=1,
        )
        return y.permute(0, 2, 3, 1).unflatten(0, x.shape[:2])

    with torch.autocast(frames.device.type, enabled=False):
        x = (frames - mean[:, None, None]) / std[:, None, None]
        y = conv(x, rgb_weight, rgb_bias) + conv(cond, cond_weight, cond_bias)
        return torch.cat((y, y[:, -1:].expand(-1, pad, -1, -1, -1)), 1) if pad else y


@triton.jit
def _project(
    X,
    W,
    B,
    MEAN,
    STD,
    b,
    t,
    p,
    oc,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    IC: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    WS2: tl.constexpr,
    WS3: tl.constexpr,
    RGB: tl.constexpr,
):
    k = tl.arange(0, 32)
    c, tap = k // 9, k % 9
    y = (p // WIDTH)[:, None] + (tap // 3 - 1)[None, :]
    x = (p % WIDTH)[:, None] + (tap % 3 - 1)[None, :]
    m = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < H) & (c < IC)[None, :]
    addr = X + b.to(tl.int64) * S0 + t * S1 + c[None, :] * S2 + y * S3 + x * S4
    v = tl.load(addr, m, 0.0).to(tl.float32)
    if RGB:
        v = tl.div_rn(v - tl.load(MEAN + c, c < IC, 0.0)[None, :], tl.load(STD + c, c < IC, 1.0)[None, :])
        v = tl.where(m, v, 0.0)
    kernel = tl.load(
        W + oc[:, None] * WS0 + (c * WS1 + tap // 3 * WS2 + tap % 3 * WS3)[None, :],
        (c < IC)[None, :],
        0.0,
    )
    v = (
        tl.dot(v.to(tl.bfloat16), tl.trans(kernel.to(tl.bfloat16)), input_precision="ieee")
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    return (v + tl.load(B + oc).to(tl.bfloat16).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _shallow(
    F,
    C,
    MEAN,
    STD,
    FW,
    FB,
    CW,
    CB,
    Y,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    T: tl.constexpr,
    PAD: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    CS3: tl.constexpr,
    CS4: tl.constexpr,
    WS0: tl.constexpr,
    WS1: tl.constexpr,
    WS2: tl.constexpr,
    WS3: tl.constexpr,
    CWS0: tl.constexpr,
    CWS1: tl.constexpr,
    CWS2: tl.constexpr,
    CWS3: tl.constexpr,
    M: tl.constexpr,
):
    p = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.program_id(1)
    b, t = n // (T + PAD), tl.minimum(n % (T + PAD), T - 1)
    oc = tl.arange(0, 128)
    a = _project(F, FW, FB, MEAN, STD, b, t, p, oc, H, WIDTH, 3, S0, S1, S2, S3, S4, WS0, WS1, WS2, WS3, True)
    d = _project(
        C, CW, CB, MEAN, STD, b, t, p, oc, H, WIDTH, 2, CS0, CS1, CS2, CS3, CS4, CWS0, CWS1, CWS2, CWS3, False
    )
    tl.store(
        Y + ((n.to(tl.int64) * H * WIDTH + p) * 128)[:, None] + oc[None, :], a + d, (p < H * WIDTH)[:, None]
    )


def _output(frames, pad):
    b, t, _, h, w = frames.shape
    return frames.new_empty((b, t + pad, h, w, 128), dtype=torch.bfloat16)


@torch.library.custom_op("wangp_obssplat::rvrt_shallow_input", mutates_args=(), device_types="cuda")
def shallow_input(
    frames: torch.Tensor,
    cond: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    rgb_weight: torch.Tensor,
    rgb_bias: torch.Tensor,
    cond_weight: torch.Tensor,
    cond_bias: torch.Tensor,
    pad: int,
) -> torch.Tensor:
    """Two padded 3×3 convolutions, each rounded before summation into norm_in's input."""
    b, t, c, h, w = frames.shape
    if (
        c != 3
        or t == 0
        or pad < 0
        or cond.shape != (b, t, 2, h, w)
        or rgb_weight.shape != (128, 3, 3, 3)
        or cond_weight.shape != (128, 2, 3, 3)
        or any(
            x.device != frames.device or x.dtype != torch.float32
            for x in (frames, cond, mean, std, rgb_weight, cond_weight, rgb_bias, cond_bias)
        )
        or any(x.shape != (3,) or not x.is_contiguous() for x in (mean, std))
        or any(x.shape != (128,) or not x.is_contiguous() for x in (rgb_bias, cond_bias))
    ):
        raise ValueError(
            "expected FP32 RGB frames, two conditioning maps and width-128 convolution parameters"
        )
    out = _output(frames, pad)
    if out.numel():
        with torch.cuda.device(frames.device):
            _shallow[(triton.cdiv(h * w, 64), b * (t + pad))](
                frames,
                cond,
                mean,
                std,
                rgb_weight,
                rgb_bias,
                cond_weight,
                cond_bias,
                out,
                h,
                w,
                t,
                pad,
                *frames.stride(),
                *cond.stride(),
                *rgb_weight.stride(),
                *cond_weight.stride(),
                64,
                enable_fp_fusion=False,
            )
    return out


@shallow_input.register_fake
def _(frames, cond, mean, std, rgb_weight, rgb_bias, cond_weight, cond_bias, pad):
    return _output(frames, pad)
