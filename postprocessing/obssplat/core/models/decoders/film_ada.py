# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Direct BF16 FiLM convolutions for Ada's warp-level tensor cores.

Each CTA computes a 64x192 FiLM tile or a 128x48 RGB head tile. Three stages
of 32 input channels take 48 KiB, allowing two CTAs per SM. The packed
weights and images are channels-last; no im2col buffer is materialized.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DotOperandLayout,
    NVMMADistributedLayout,
    SliceLayout,
    SwizzledSharedLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from postprocessing.obssplat.core.models.decoders.film_sm120 import _store


@gluon.jit
def _issue(X, F, ab, wb, vb, b, m, tap, j: gl.constexpr, H, W):
    L: gl.constexpr = BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    R: gl.constexpr = SliceLayout(1, L)
    row = m + gl.arange(0, ab.shape[1], layout=gl.constexpr(R))
    col = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, L)))
    # Six channel strips per spatial tap. Zero-fill the halo during the copy.
    dx = tap % 3 - 1
    dy = tap // 3 - 1
    x = row % W + dx
    y = row // W + dy
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    src = ((b * H * W + row + dx + dy * W) * 192 + j * 32)[:, None] + col[None, :]
    async_copy.async_load(ab.index(j % 3), X + src, valid[:, None])
    n = gl.arange(0, wb.shape[1], layout=gl.constexpr(R))
    async_copy.async_load(
        wb.index(j % 3),
        F + n[:, None] * 1728 + tap * 192 + j * 32 + col[None, :],
        eviction_policy="evict_last",
    )
    if vb.shape[1] == 16:
        # 16x32 BF16 values: each thread copies four rather than eight.
        L2: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
        r = 32 + gl.arange(0, 16, layout=gl.constexpr(SliceLayout(1, L2)))
        d = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, L2)))
    else:
        r = 128 + gl.arange(0, 64, layout=gl.constexpr(R))
        d = col
    async_copy.async_load(
        vb.index(j % 3), F + r[:, None] * 1728 + tap * 192 + j * 32 + d[None, :], eviction_policy="evict_last"
    )
    async_copy.commit_group()


@gluon.jit
def _tap(
    X,
    F,
    ab,
    wb,
    vb,
    acc,
    tail,
    b,
    m,
    tap,
    H,
    W,
    LA: gl.constexpr,
    LB: gl.constexpr,
    LAST: gl.constexpr,
):
    for j in gl.static_range(6):
        # The CTA barrier publishes this stage and retires the previous one
        # before the next copy reuses its slot. Drain the pipeline at the end.
        async_copy.wait_group(gl.constexpr(0 if LAST and j == 5 else 1))
        gl.barrier()
        if j < 4:
            _issue(X, F, ab, wb, vb, b, m, tap, j + 2, H, W)
        elif not LAST:
            _issue(X, F, ab, wb, vb, b, m, tap + 1, j - 4, H, W)
        a = ab.index(j % 3).load(LA)
        acc = mma_v2(a, wb.index(j % 3).permute((1, 0)).load(LB), acc, input_precision="ieee")
        tail = mma_v2(a, vb.index(j % 3).permute((1, 0)).load(LB), tail, input_precision="ieee")
    return acc, tail


@gluon.jit
def _rgb(
    acc,
    B,
    BASE,
    Y,
    b,
    m,
    H,
    W,
    PACKED: gl.constexpr,
    OFFSET: gl.constexpr,
    N: gl.constexpr,
    M: gl.constexpr,
):
    L: gl.constexpr = BlockedLayout([1, 4], [8, 4], [4, 1], [1, 0])
    px = m + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, L)))
    k = OFFSET + gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, L)))
    value = gl.convert_layout(acc.to(gl.bfloat16), L).to(gl.float32)
    bias = gl.load(B + k).to(gl.bfloat16).to(gl.float32)
    residual = (value + bias[None, :]).to(gl.bfloat16).to(gl.float32)
    packed = ((b * H * W + px) * 48)[:, None] + k[None, :]
    hr = (b * 48 * H * W + (px // W) * (16 * W) + (px % W) * 4)[:, None] + (
        k // 16 * (16 * H * W) + k // 4 % 4 * (4 * W) + k % 4
    )[None, :]
    mask = (px < H * W)[:, None]
    gl.store(Y + hr, residual + gl.load(BASE + (packed if PACKED else hr), mask, 0.0), mask)


@gluon.jit
def conv(
    X,
    F,
    BIAS,
    OPERAND,
    OUT,
    H,
    W,
    MODULATE_OR_PACKED: gl.constexpr,
    WIDE: gl.constexpr,
    RGB: gl.constexpr = False,
):
    b = gl.program_id(1)
    if WIDE:
        b = b.to(gl.int64)
    M: gl.constexpr = 128 if RGB else 64
    N: gl.constexpr = 32 if RGB else 128
    m = gl.program_id(0) * M
    ML: gl.constexpr = NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[4, 1] if RGB else [1, 4], instr_shape=[16, 8]
    )
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    SL: gl.constexpr = SwizzledSharedLayout(8, 2, 4, [1, 0])
    ab = gl.allocate_shared_memory(gl.bfloat16, (3, M, 32), SL)
    wb = gl.allocate_shared_memory(gl.bfloat16, (3, N, 32), SL)
    vb = gl.allocate_shared_memory(gl.bfloat16, (3, N // 2, 32), SL)
    acc = gl.full((M, N), 0.0, gl.float32, layout=gl.constexpr(ML))
    tail = gl.full((M, N // 2), 0.0, gl.float32, layout=gl.constexpr(ML))
    # Unroll the panels, not all 54 steps, to limit instruction footprint.
    for j in gl.static_range(2):
        _issue(X, F, ab, wb, vb, b, m, 0, j, H, W)
    for tap in range(8):
        acc, tail = _tap(X, F, ab, wb, vb, acc, tail, b, m, tap, H, W, LA, LB, False)
    acc, tail = _tap(X, F, ab, wb, vb, acc, tail, b, m, 8, H, W, LA, LB, True)
    if RGB:
        _rgb(acc, BIAS, OPERAND, OUT, b, m, H, W, MODULATE_OR_PACKED, 0, 32, M)
        _rgb(tail, BIAS, OPERAND, OUT, b, m, H, W, MODULATE_OR_PACKED, 32, 16, M)
    else:
        _store(acc, BIAS, OPERAND, OUT, b, m, H, W, MODULATE_OR_PACKED, 0, 128)
        _store(tail, BIAS, OPERAND, OUT, b, m, H, W, MODULATE_OR_PACKED, 128, 64)


@gluon.jit
def _issue_wide(X, F, ab, wb, vb, b, m, tap, j: gl.constexpr, H, W, K: gl.constexpr):
    L: gl.constexpr = (
        BlockedLayout([1, 8], [8, 4], [8, 1], [1, 0])
        if K == 32
        else BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    )
    R: gl.constexpr = SliceLayout(1, L)
    row = m + gl.arange(0, 128, layout=gl.constexpr(R))
    col = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, L)))
    dx = tap % 3 - 1
    dy = tap // 3 - 1
    x = row % W + dx
    y = row // W + dy
    valid = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    src = ((b * H * W + row + dx + dy * W) * 192 + j * K)[:, None] + col[None, :]
    async_copy.async_load(ab.index(j % 3), X + src, valid[:, None])
    n = gl.arange(0, 128, layout=gl.constexpr(R))
    async_copy.async_load(
        wb.index(j % 3),
        F + n[:, None] * 1728 + tap * 192 + j * K + col[None, :],
        eviction_policy="evict_last",
    )
    r = 128 + gl.arange(0, 64, layout=gl.constexpr(R))
    async_copy.async_load(
        vb.index(j % 3),
        F + r[:, None] * 1728 + tap * 192 + j * K + col[None, :],
        eviction_policy="evict_last",
    )
    async_copy.commit_group()


@gluon.jit
def _tap_wide(
    X,
    F,
    ab,
    wb,
    vb,
    acc,
    tail,
    b,
    m,
    tap,
    H,
    W,
    LA: gl.constexpr,
    LB: gl.constexpr,
    K: gl.constexpr,
    LAST: gl.constexpr,
):
    strips: gl.constexpr = 192 // K
    for j in gl.static_range(strips):
        async_copy.wait_group(gl.constexpr(0 if LAST and j == strips - 1 else 1))
        gl.barrier()
        if j + 2 < strips:
            _issue_wide(X, F, ab, wb, vb, b, m, tap, j + 2, H, W, K)
        elif not LAST:
            _issue_wide(X, F, ab, wb, vb, b, m, tap + 1, j + 2 - strips, H, W, K)
        a = ab.index(j % 3).load(LA)
        acc = mma_v2(a, wb.index(j % 3).permute((1, 0)).load(LB), acc, input_precision="ieee")
        tail = mma_v2(a, vb.index(j % 3).permute((1, 0)).load(LB), tail, input_precision="ieee")
    return acc, tail


@gluon.jit
def _store_wide(
    acc, BIAS, OPERAND, OUT, b, m, H, WIDTH, MODULATE: gl.constexpr, OFFSET: gl.constexpr, N: gl.constexpr
):
    L: gl.constexpr = BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    r = m + gl.arange(0, 128, layout=gl.constexpr(SliceLayout(1, L)))
    ch = OFFSET + gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, L)))
    value = gl.convert_layout(acc.to(gl.bfloat16), L).to(gl.float32)
    value = (
        (value + gl.load(BIAS + ch).to(gl.bfloat16).to(gl.float32)[None, :]).to(gl.bfloat16).to(gl.float32)
    )
    address = ((b.to(gl.int64) * H * WIDTH + r) * 192)[:, None] + ch[None, :]
    if MODULATE:
        gamma = gl.load(OPERAND + b * 384 + ch).to(gl.float32)
        beta = gl.load(OPERAND + b * 384 + 192 + ch).to(gl.float32)
        scale = (1.0 + gamma).to(gl.bfloat16).to(gl.float32)
        value = (value * scale[None, :]).to(gl.bfloat16).to(gl.float32) + beta[None, :]
        value = gl.where(value < 0.0, 0.0, value)
    else:
        value += gl.load(OPERAND + address, (r < H * WIDTH)[:, None], 0.0).to(gl.float32)
    gl.store(OUT + address, value, (r < H * WIDTH)[:, None])


@gluon.jit
def conv_wide(
    X,
    F,
    BIAS,
    OPERAND,
    OUT,
    H,
    W,
    MODULATE: gl.constexpr,
    WIDE: gl.constexpr,
    K: gl.constexpr = 32,
):
    """Eight-warp 128x192 FiLM convolution for Ampere sm_80 (K=64/32) and sm_86 (K=32)."""
    b = gl.program_id(1)
    if WIDE:
        b = b.to(gl.int64)
    m = gl.program_id(0) * 128
    ML: gl.constexpr = NVMMADistributedLayout(version=[2, 0], warps_per_cta=[2, 4], instr_shape=[16, 8])
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    SL: gl.constexpr = (
        SwizzledSharedLayout(8, 2, 4, [1, 0]) if K == 32 else SwizzledSharedLayout(8, 1, 8, [1, 0])
    )
    ab = gl.allocate_shared_memory(gl.bfloat16, (3, 128, K), SL)
    wb = gl.allocate_shared_memory(gl.bfloat16, (3, 128, K), SL)
    vb = gl.allocate_shared_memory(gl.bfloat16, (3, 64, K), SL)
    acc = gl.full((128, 128), 0.0, gl.float32, layout=gl.constexpr(ML))
    tail = gl.full((128, 64), 0.0, gl.float32, layout=gl.constexpr(ML))
    for j in gl.static_range(2):
        _issue_wide(X, F, ab, wb, vb, b, m, 0, j, H, W, K)
    for tap in range(8):
        acc, tail = _tap_wide(X, F, ab, wb, vb, acc, tail, b, m, tap, H, W, LA, LB, K, False)
    acc, tail = _tap_wide(X, F, ab, wb, vb, acc, tail, b, m, 8, H, W, LA, LB, K, True)
    _store_wide(acc, BIAS, OPERAND, OUT, b, m, H, W, MODULATE, 0, 128)
    _store_wide(tail, BIAS, OPERAND, OUT, b, m, H, W, MODULATE, 128, 64)


def head_reference(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, base: torch.Tensor
) -> torch.Tensor:
    from postprocessing.obssplat.core.models.decoders.rgb_output import finish_reference

    with torch.autocast(x.device.type, enabled=False):
        return finish_reference(F.conv2d(x, weight.bfloat16(), padding=1), bias, base)


@torch.library.custom_op("wangp_obssplat::ada_rgb_head", mutates_args=(), device_types="cuda")
def rgb_head(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Project BF16 features to RGB subpixels, shuffle and add the FP32 base."""
    n, c, h, w = x.shape
    if (
        c != 192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous(memory_format=torch.channels_last)
        or weight.shape != (48, c, 3, 3)
        or bias.shape != (48,)
        or base.shape not in ((n, 3, h * 4, w * 4), (n, h, w, 3, 16))
        or any(t.device != x.device or t.dtype != torch.float32 for t in (weight, bias, base))
    ):
        raise ValueError("invalid Ada RGB projection inputs")
    with torch.cuda.device(x.device):
        if x.data_ptr() % 16:
            x = x.clone(memory_format=torch.channels_last)
        out = base.new_empty((n, 3, h * 4, w * 4))
        filt = weight.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        conv[(triton.cdiv(h * w, 128), n)](
            x,
            filt,
            bias.contiguous(),
            base.contiguous(),
            out,
            h,
            w,
            base.ndim == 5,
            x.numel() > (1 << 31),
            True,
            num_warps=4,
        )
        return out


@rgb_head.register_fake
def _(x, weight, bias, base):
    n, _, h, w = x.shape
    return base.new_empty((n, 3, h * 4, w * 4))
