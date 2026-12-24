# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Convolutions producing the per-frame motion and payload maps."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_SHAPES = (
    (64, 136, 3, 3),
    (64, 64, 3, 3),
    (64, 64, 3, 3),
    (32, 64, 3, 3),
    (5, 64, 3, 3),
    (64, 64, 3, 3),
    (16, 64, 1, 1),
)


def heads_reference(x, feat, rgb, weights, biases):
    with torch.autocast(x.device.type, enabled=False):

        def conv(a, i):
            return F.conv2d(a, weights[i].bfloat16(), biases[i].bfloat16(), padding=weights[i].shape[-1] // 2)

        for i in range(3):
            x = F.leaky_relu(conv(x, i), 0.1)
        maps = torch.cat((conv(x, 3), conv(x, 4)), 1).permute(0, 2, 3, 1).float()
        payload = conv(F.leaky_relu(conv(feat, 5), 0.1), 6)
        return maps, torch.cat((payload, rgb.to(feat.dtype)), 1)


@triton.jit
def _bias(X, B, Y, N, C: tl.constexpr, ACT: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * K + tl.arange(0, K)
    v = tl.load(X + i, i < N, 0).to(tl.float32) + tl.load(B + i % C).to(tl.bfloat16).to(tl.float32)
    v = v.to(tl.bfloat16).to(tl.float32)
    if ACT:
        v = tl.where(v >= 0.0, v, v * 0.1)
    tl.store(Y + i, v, i < N)


@triton.jit
def _payload(
    X,
    W,
    B,
    RGB,
    OUT,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    M: tl.constexpr,
):
    n = tl.program_id(1).to(tl.int64)
    p = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 64)
    oc = tl.arange(0, 16)
    row = n * HEIGHT * WIDTH + p
    x = tl.load(X + row[:, None] * 64 + d[None, :], (p < HEIGHT * WIDTH)[:, None], 0.0)
    w = tl.load(W + oc[:, None] * 64 + d[None, :]).to(tl.bfloat16)
    v = tl.dot(x, tl.trans(w), input_precision="ieee").to(tl.bfloat16).to(tl.float32)
    val = v + tl.load(B + oc).to(tl.bfloat16).to(tl.float32)[None, :]
    tl.store(OUT + row[:, None] * 19 + oc[None, :], val, (p < HEIGHT * WIDTH)[:, None])
    for c in tl.static_range(3):
        r = tl.load(RGB + n * S0 + c * S1 + (p // WIDTH) * S2 + (p % WIDTH) * S3, p < HEIGHT * WIDTH, 0.0)
        tl.store(OUT + row * 19 + 16 + c, r, p < HEIGHT * WIDTH)


@torch.library.custom_op("wangp_obssplat::frame_head_convs", mutates_args=(), device_types="cuda")
def head_convs(
    feat: torch.Tensor,
    fwd: torch.Tensor,
    bwd: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    consistency: bool,
    aligned: bool,
    rgb: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    compact: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # Pack inside the op. Passing the two 136-channel directions through the
    # dispatcher would keep them alive until both heads have finished.
    from .packed import _pack_motion

    clip = feat
    feat = feat.flatten(0, 1)
    n, c, h, w = feat.shape
    if (
        c != 64
        or rgb.shape != (n, 3, h, w)
        or feat.dtype != torch.bfloat16
        or len(weights) != 7
        or len(biases) != 7
        or any(
            v.shape != s or b.shape != (s[0],) or v.dtype != torch.float32 or b.dtype != torch.float32
            for v, b, s in zip(weights, biases, _SHAPES, strict=True)
        )
        or any(v.device != feat.device for v in (rgb, *weights, *biases))
    ):
        raise ValueError("invalid frame heads")
    with torch.cuda.device(feat.device), torch.autocast("cuda", enabled=False):
        from postprocessing.obssplat.core.utils.triton_compat import gluon_supported

        direct = None
        capability = torch.cuda.get_device_capability(feat.device)
        if (
            n > 0
            and min(h, w) > 1
            and capability in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0))
            and gluon_supported()
        ):
            try:
                if capability in ((8, 0), (8, 6), (8, 9), (12, 0)):
                    from postprocessing.obssplat.core.models.motion.head_sm120 import convolution as direct
                else:
                    from postprocessing.obssplat.core.models.motion.head_hopper import convolution as direct
            except (ImportError, AttributeError):
                pass  # Triton versions without Gluon im2col descriptors

        def kernel_w(v):
            return v.to(dtype=torch.bfloat16, memory_format=torch.channels_last)

        def act(a, i):
            if direct is not None:
                return direct(a, weights[i], biases[i])
            v = F.conv2d(a, kernel_w(weights[i]), padding=1).contiguous(memory_format=torch.channels_last)
            _bias[(triton.cdiv(v.numel(), 1024),)](v, biases[i].contiguous(), v, v.numel(), 64, True, 1024)
            torch.autograd.graph.increment_version(v)
            return v

        x, pair, err, confidence = _pack_motion(clip, fwd, bwd, alpha, beta, scale, consistency, aligned, act)
        for i in (1, 2):
            x = act(x, i)
        if direct is not None:
            maps = direct(x, torch.cat(weights[3:5]), torch.cat(biases[3:5])).permute(0, 2, 3, 1)
            del x
            if compact:
                maps = maps.to(feat.dtype)
        else:
            raw = F.conv2d(x, kernel_w(torch.cat(weights[3:5])), padding=1).contiguous(
                memory_format=torch.channels_last
            )
            del x
            # The bias kernel rounds to BF16 already. Keep those exact bits in
            # the convolution buffer until the renderer reads each sample.
            maps = raw.permute(0, 2, 3, 1) if compact else raw.new_empty((2 * n, h, w, 37), dtype=torch.float32)
            _bias[(triton.cdiv(raw.numel(), 1024),)](
                raw, torch.cat(biases[3:5]), maps, raw.numel(), 37, False, 1024
            )
            if compact:
                torch.autograd.graph.increment_version(raw)
            del raw
        if direct is not None and capability in ((8, 0), (8, 6), (8, 9), (12, 0)):
            payload = weights[6].contiguous(), biases[6].contiguous(), rgb
            return maps, direct(feat, weights[5], biases[5], payload), pair, err, confidence
        hidden = act(feat, 5)
        out = feat.new_empty((n, h, w, 19))
        _payload[(triton.cdiv(h * w, 64), n)](
            hidden, weights[6].contiguous(), biases[6].contiguous(), rgb, out, h, w, *rgb.stride(), 64
        )
        return maps, out.permute(0, 3, 1, 2), pair, err, confidence


@head_convs.register_fake
def _(feat, fwd, bwd, alpha, beta, scale, consistency, aligned, rgb, weights, biases, compact=False):
    b, t, _, h, w = feat.shape
    n = b * t
    return (
        (feat if compact else fwd).new_empty((2 * n, h, w, 37)),
        feat.new_empty((n, h, w, 19)).permute(0, 3, 1, 2),
        fwd.new_empty((2, n, 2, h, w)),
        fwd.new_empty((2, n, h, w)),
        fwd.new_empty((2, n, h, w)),
    )
