# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Direct 128-channel RVRT plane convolution using sm_120 TMA and warp MMA."""

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DotOperandLayout,
    NVMMADistributedLayout,
    SliceLayout,
)
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, mma_v2, tma


@gluon.jit
def _load(X, W, aa, bb, bars, n, y, x, plane, i: gl.constexpr, M: gl.constexpr, S: gl.constexpr):
    s = i % S
    k = i % 4 * 32
    tap = i // 4
    bar = bars.index(s)
    mbarrier.expect(bar, (M + 128) * 32 * 2)
    tma.async_load_im2col(
        X, [n, y - 1, x - 1, k], [(tap // 3).to(gl.int16), (tap % 3).to(gl.int16)], bar, aa.index(s)
    )
    tma.async_load(W, [0, (plane * 36 + i) * 32], bar, bb.index(s))


@gluon.jit
def conv(X, W, B, Y, H, WIDTH, planes, D: gl.constexpr, flips, M: gl.constexpr, S: gl.constexpr):
    # 36 strips use each of the three slots 12 times. The barrier phase
    # therefore starts at zero again for every plane.
    gl.static_assert(36 % (2 * S) == 0)
    p = gl.program_id(0) * M
    n = gl.program_id(1)
    rev = n // D * D + (D - 1 - n % D)
    y, x = p // WIDTH, p % WIDTH
    aa = gl.allocate_shared_memory(gl.bfloat16, (S, M, 32), X.layout)
    bb = gl.allocate_shared_memory(gl.bfloat16, (S, 128, 32), W.layout)
    bars = mbarrier.allocate_mbarrier(S)
    for i in gl.static_range(S):
        mbarrier.init(bars.index(i), count=1)
    ML: gl.constexpr = NVMMADistributedLayout(version=[2, 0], warps_per_cta=[2, 2], instr_shape=[16, 8])
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    acc = gl.full((M, 128), 0.0, gl.float32, layout=gl.constexpr(ML))
    # Each plane supplies 9 taps x 4 channel strips. Continue accumulating in
    # FP32 across plane boundaries; reverse frames within a clip by indexing
    # the correct image of the original bank rather than flipping the tensor.
    for plane in range(planes):
        nf = gl.where(((flips >> plane) & 1) != 0, rev, n) + plane * gl.num_programs(1)
        for i in gl.static_range(S):
            _load(X, W, aa, bb, bars, nf, y, x, plane, i, M, S)
        for i in gl.static_range(36):
            slot = i % S
            mbarrier.wait(bars.index(slot), i // S % 2)
            a = aa.index(slot).load(LA)
            w = bb.index(slot).permute((1, 0)).load(LB)
            if i + S < 36:
                # Only refill once all warps hold their fragments in registers.
                gl.barrier()
                _load(X, W, aa, bb, bars, nf, y, x, plane, i + S, M, S)
            acc = mma_v2(a, w, acc, input_precision="ieee")
        gl.barrier()
    for i in gl.static_range(S):
        mbarrier.invalidate(bars.index(i))
    L: gl.constexpr = BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = p + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, L)))
    c = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, L)))
    val = gl.convert_layout(acc.to(gl.bfloat16), L).to(gl.float32)
    if B is not None:
        val += gl.load(B + c).to(gl.bfloat16).to(gl.float32)[None, :]
    gl.store(
        Y + ((n.to(gl.int64) * H * WIDTH + r) * 128)[:, None] + c[None, :], val, (r < H * WIDTH)[:, None]
    )
