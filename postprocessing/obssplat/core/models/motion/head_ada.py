# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Ada input staging and direct BF16 MMA for width-64 frame and guided heads."""

from __future__ import annotations

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    SliceLayout,
    SwizzledSharedLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2


@gluon.jit
def _issue(
    X,
    W,
    aa,
    bb,
    tail,
    row,
    x,
    y,
    h,
    w,
    i: gl.constexpr,
    C: gl.constexpr,
    PITCH: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
    L: gl.constexpr,
):
    ch = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, L)))
    oc = gl.arange(0, bb.shape[1], layout=gl.constexpr(SliceLayout(1, L)))
    full: gl.constexpr = C // K
    if i >= 9 * full:
        # The 136-wide motion input ends with eight auxiliary channels per tap.
        # Gather four taps per K=32 panel after the dense 128-channel reduction.
        gl.static_assert(C == 136 and K == 32)
        tap = (i - 9 * full) * 4 + ch // 8
        dx = tap % 3 - 1
        dy = tap // 3 - 1
        xx = x[:, None] + dx[None, :]
        yy = y[:, None] + dy[None, :]
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h) & (tap < 9)[None, :]
        src = row[:, None] * PITCH + ((dy * w + dx) * PITCH + 128 + ch % 8)[None, :]
    else:
        dx: gl.constexpr = i // full % 3 - 1
        dy: gl.constexpr = i // full // 3 - 1
        k = i % full * K + ch
        valid = ((x + dx >= 0) & (x + dx < w) & (y + dy >= 0) & (y + dy < h))[:, None]
        src = ((row + dy * w + dx) * PITCH)[:, None] + k[None, :]
    async_copy.async_load(aa.index(i % S), X + src, valid)
    async_copy.async_load(
        bb.index(i % S), W + oc[:, None] * (triton.cdiv(9 * C, K) * K) + i * K + ch[None, :]
    )
    if tail is not None:
        gl.static_assert(C == 64 and K == 32)
        L2: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
        out = 32 + gl.arange(0, 16, layout=gl.constexpr(SliceLayout(1, L2)))
        d = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, L2)))
        # Only the first five columns after the 32 coefficients are live.
        async_copy.async_load(
            tail.index(i % S), W + out[:, None] * 576 + i * 32 + d[None, :], (out < 37)[:, None]
        )
    async_copy.commit_group()


@gluon.jit
def _accumulate(
    X,
    W,
    n,
    p,
    h,
    w,
    C: gl.constexpr,
    PITCH: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
    ML: gl.constexpr,
    LA: gl.constexpr,
    LB: gl.constexpr,
    O: gl.constexpr,
):
    L: gl.constexpr = BlockedLayout([1, 8], [256 // K, K // 8], [4, 1], [1, 0])
    SL: gl.constexpr = SwizzledSharedLayout(8, 64 // K, K // 8, [1, 0])
    aa = gl.allocate_shared_memory(gl.bfloat16, (S, M, K), SL)
    N: gl.constexpr = 32 if O == 37 else 64
    bb = gl.allocate_shared_memory(gl.bfloat16, (S, N, K), SL)
    if O == 37:
        tail = gl.allocate_shared_memory(gl.bfloat16, (S, 16, K), SL)
        vis = gl.full((M, 16), 0.0, gl.float32, layout=gl.constexpr(ML))
    else:
        tail = None
    row = p + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, L)))
    x, y = row % w, row // w
    image = X + n.to(gl.int64) * h * w * PITCH
    iters: gl.constexpr = triton.cdiv(9 * C, K)
    acc = gl.full((M, N), 0.0, gl.float32, layout=gl.constexpr(ML))
    for i in gl.static_range(S - 1):
        _issue(image, W, aa, bb, tail, row, x, y, h, w, i, C, PITCH, K, S, L)
    for i in gl.static_range(iters):
        # Publish the next panel and retire the previous one before its
        # slot is reused. Drain outstanding copies on the last tap.
        async_copy.wait_group(gl.constexpr(min(S - 2, iters - 1 - i)))
        gl.barrier()
        if i + S - 1 < iters:
            _issue(image, W, aa, bb, tail, row, x, y, h, w, i + S - 1, C, PITCH, K, S, L)
        a = aa.index(i % S).load(LA)
        b = bb.index(i % S).permute((1, 0)).load(LB)
        acc = mma_v2(a, b, acc, input_precision="ieee")
        if O == 37:
            v = tail.index(i % S).permute((1, 0)).load(LB)
            vis = mma_v2(a, v, vis, input_precision="ieee")
    if O == 37:
        return acc, vis
    else:
        return acc
