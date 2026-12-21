# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""RVRT input projection on Ada with a private BF16 feature bank.

Each CTA owns 64 or 128 output pixels and 128 channels. Three 32-channel
panels occupy up to 48 KiB. A row of taps makes four trips around the ring.
"""

from __future__ import annotations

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


@gluon.jit
def _issue(X, W, aa, bb, row, x, y, h, w, stride, tap, j: gl.constexpr, slot: gl.constexpr, L: gl.constexpr):
    dx = tap % 3 - 1
    dy = tap // 3 - 1
    valid = (x + dx >= 0) & (x + dx < w) & (y + dy >= 0) & (y + dy < h)
    c = j * 32 + gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, L)))
    n = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(1, L)))
    src = ((row + dy * w + dx) * 128)[:, None] + c[None, :]
    async_copy.async_load(aa.index(slot), X + src, valid[:, None])
    # Recurrent projections share a single small filter across the entire clip.
    async_copy.async_load(
        bb.index(slot),
        W + n[:, None] * stride + tap * 128 + c[None, :],
        eviction_policy=gl.constexpr("evict_last" if aa.shape[1] == 64 else ""),
    )
    async_copy.commit_group()


@gluon.jit
def _tap_row(
    X,
    W,
    aa,
    bb,
    acc,
    row,
    x,
    y,
    h,
    w,
    stride,
    tap,
    L: gl.constexpr,
    LA: gl.constexpr,
    LB: gl.constexpr,
    LAST: gl.constexpr,
):
    # Drain both outstanding groups before processing another plane.
    for j in gl.static_range(12):
        async_copy.wait_group(gl.constexpr(min(1, 11 - j) if LAST else 1))
        gl.barrier()
        if not LAST or j + 2 < 12:
            _issue(X, W, aa, bb, row, x, y, h, w, stride, tap + (j + 2) // 4, (j + 2) % 4, (j + 2) % 3, L)
        a = aa.index(j % 3).load(LA)
        b = bb.index(j % 3).permute((1, 0)).load(LB)
        acc = mma_v2(a, b, acc, input_precision="ieee")
    return acc


@gluon.jit
def conv(
    X, W, B, Y, h, w, planes, D: gl.constexpr, flips, M: gl.constexpr, WIDE: gl.constexpr, plane_stride=None
):
    p = gl.program_id(0) * M
    if WIDE:
        p = p.to(gl.int64)
    n = gl.program_id(1)
    rev = n // D * D + (D - 1 - n % D)
    L: gl.constexpr = BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    row = p + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, L)))
    x, y = row % w, row // w
    ML: gl.constexpr = NVMMADistributedLayout(version=[2, 0], warps_per_cta=[2, 2], instr_shape=[16, 8])
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    SL: gl.constexpr = SwizzledSharedLayout(8, 2, 4, [1, 0])
    aa = gl.allocate_shared_memory(gl.bfloat16, (3, M, 32), SL)
    bb = gl.allocate_shared_memory(gl.bfloat16, (3, 128, 32), SL)
    acc = gl.full((M, 128), 0.0, gl.float32, layout=gl.constexpr(ML))
    stride = planes * 9 * 128
    for plane in range(planes):
        nf = gl.where(((flips >> plane) & 1) != 0, rev, n)
        if plane_stride is None:
            image = X + (nf + plane * gl.num_programs(1)).to(gl.int64) * h * w * 128
        else:
            image = X + plane.to(gl.int64) * plane_stride + nf.to(gl.int64) * h * w * 128
        filt = W + plane * 9 * 128
        for j in gl.static_range(2):
            _issue(image, filt, aa, bb, row, x, y, h, w, stride, 0, j, j, L)
        for tap in range(2):
            acc = _tap_row(image, filt, aa, bb, acc, row, x, y, h, w, stride, tap * 3, L, LA, LB, False)
        acc = _tap_row(image, filt, aa, bb, acc, row, x, y, h, w, stride, 6, L, LA, LB, True)
        gl.barrier()
    LO: gl.constexpr = BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = p + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, LO)))
    c = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, LO)))
    val = gl.convert_layout(acc.to(gl.bfloat16), LO).to(gl.float32)
    if B is not None:
        val += gl.load(B + c).to(gl.bfloat16).to(gl.float32)[None, :]
    gl.store(Y + ((n.to(gl.int64) * h * w + r) * 128)[:, None] + c[None, :], val, (r < h * w)[:, None])
