# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Warp-level tensor-core backend for the 192-channel decoder on sm_120.

Each four-warp CTA owns 64 spatial positions and all 192 outputs. Split the
output columns into 128 and 64 to share one im2col activation tile between
two sets of MMA instructions. Three stages of 32 input channels occupy
48 KiB plus barriers, allowing two CTAs per SM.
"""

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
def _load(A, W, V, ab, wb, vb, bar, b, y, x, slot: gl.constexpr, step: gl.constexpr):
    tap = step // 6
    k = step % 6 * 32
    mbarrier.expect(bar, (64 + 192) * 32 * 2)
    tma.async_load_im2col(
        A, [b, y - 1, x - 1, k], [(tap // 3).to(gl.int16), (tap % 3).to(gl.int16)], bar, ab.index(slot)
    )
    tma.async_load(W, [0, tap * 192 + k], bar, wb.index(slot))
    tma.async_load(V, [128, tap * 192 + k], bar, vb.index(slot))


@gluon.jit
def _store(
    acc,
    BIAS,
    OPERAND,
    OUT,
    b,
    m,
    H,
    WIDTH,
    MODULATE: gl.constexpr,
    OFFSET: gl.constexpr,
    N: gl.constexpr,
):
    L: gl.constexpr = BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = m + gl.arange(0, 64, layout=gl.constexpr(SliceLayout(1, L)))
    ch = OFFSET + gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, L)))
    # Round before redistributing for the vectorized store. Preserve each
    # BF16 boundary in film.epilogue_reference, including the bias add.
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
def conv(A, WF, BIAS, OPERAND, OUT, H, WIDTH, MODULATE: gl.constexpr):
    b = gl.program_id(1)
    m = gl.program_id(0) * 64
    y, x = m // WIDTH, m % WIDTH
    W, V = WF
    ab = gl.allocate_shared_memory(gl.bfloat16, (3, 64, 32), A.layout)
    wb = gl.allocate_shared_memory(gl.bfloat16, (3, 128, 32), W.layout)
    vb = gl.allocate_shared_memory(gl.bfloat16, (3, 64, 32), V.layout)
    bars = mbarrier.allocate_mbarrier(3)
    for i in gl.static_range(3):
        mbarrier.init(bars.index(i), count=1)
        _load(A, W, V, ab, wb, vb, bars.index(i), b, y, x, i, i)
    # Each warp covers all 64 positions and 32 + 16 channels, so each
    # weight fragment only needs to be loaded into one warp's registers.
    ML: gl.constexpr = NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8])
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    acc = gl.full((64, 128), 0.0, gl.float32, layout=gl.constexpr(ML))
    tail = gl.full((64, 64), 0.0, gl.float32, layout=gl.constexpr(ML))
    for i in gl.static_range(54):  # 9 taps, 6 channel strips per tap
        slot = i % 3
        mbarrier.wait(bars.index(slot), i // 3 % 2)
        a = ab.index(slot).load(LA)
        w = wb.index(slot).permute((1, 0)).load(LB)
        v = vb.index(slot).permute((1, 0)).load(LB)
        if i + 3 < 54:
            # All warps must have the operands in registers before TMA can
            # overwrite the slot. The refill can then overlap both products.
            gl.barrier()
            _load(A, W, V, ab, wb, vb, bars.index(slot), b, y, x, slot, i + 3)
        acc = mma_v2(a, w, acc, input_precision="ieee")
        tail = mma_v2(a, v, tail, input_precision="ieee")
    gl.barrier()
    for i in gl.static_range(3):
        mbarrier.invalidate(bars.index(i))
    _store(acc, BIAS, OPERAND, OUT, b, m, H, WIDTH, MODULATE, 0, 128)
    _store(tail, BIAS, OPERAND, OUT, b, m, H, WIDTH, MODULATE, 128, 64)
