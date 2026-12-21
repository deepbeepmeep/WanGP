# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Warp-local backend for the tiled rvrt_window_stack tail on Ada and sm_120.

One four-warp CTA owns 64 rows through projection, residual, LayerNorm,
MLP and the next consumer. Each warp computes all 128 columns of 16 rows.
Five in-flight weight panels leave room for two CTAs per SM. All linears use
the same pipeline, with cp.async on Ada and TMA on sm_120.
"""

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DotOperandLayout,
    NVMMADistributedLayout,
    NVMMASharedLayout,
    SliceLayout,
    SwizzledSharedLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, mma_v2, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


def _descriptor(p):
    return TensorDescriptor.from_tensor(p, [32, 128], NVMMASharedLayout(128, 16, 2))


@gluon.jit
def _issue(W, buf, bars, step: gl.constexpr, K: gl.constexpr, S: gl.constexpr, GROUP: gl.constexpr):
    # Packed rows: projection.T [0:128], FC1 [128:384], FC2.T [384:640],
    # biases [640:644], optional group [644:772]. Interleave FC1/FC2 panels.
    if step < (768 if GROUP else 640) // K:
        slot: gl.constexpr = step % S
        if bars is not None and step >= S:
            # Every warp must have read this slot before a refill.
            gl.barrier()
        if step < 128 // K:
            start: gl.constexpr = step * K
        elif step >= 640 // K:
            start: gl.constexpr = step * K + 4
        elif step % 2 == 0:
            start: gl.constexpr = 128 + (step - 128 // K) // 2 * K
        else:
            start: gl.constexpr = 384 + (step - 128 // K) // 2 * K
        if bars is None:
            L: gl.constexpr = BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
            row = start + gl.arange(0, K, layout=gl.constexpr(SliceLayout(1, L)))
            col = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, L)))
            async_copy.async_load(buf.index(slot), W + row[:, None] * 128 + col[None, :])
            async_copy.commit_group()
        else:
            bar = bars.index(slot)
            mbarrier.expect(bar, K * 128 * 2)
            tma.async_load(W, [start, 0], bar, buf.index(slot))


@gluon.jit
def _read(
    W, buf, bars, step: gl.constexpr, K: gl.constexpr, S: gl.constexpr, LB: gl.constexpr, GROUP: gl.constexpr
):
    slot: gl.constexpr = step % S
    if bars is None:
        # Keep one slot spare. The same barrier makes the new panel visible
        # to every warp and retires the previous panel before its slot is reused.
        pending: gl.constexpr = min(S - 2, (768 if GROUP else 640) // K - 1 - step)
        async_copy.wait_group(pending)
        gl.barrier()
        _issue(W, buf, bars, step + S - 1, K, S, GROUP)
    else:
        mbarrier.wait(bars.index(slot), step // S % 2)
    if step >= 640 // K or (step >= 128 // K and step % 2 == 0):
        w = buf.index(slot).permute((1, 0)).load(LB)
    else:
        w = buf.index(slot).load(LB)
    if bars is not None:
        _issue(W, buf, bars, step + S, K, S, GROUP)
    return w


@gluon.jit
def _norm(v, nw, nb, eps: gl.constexpr, ML: gl.constexpr):
    ch = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, ML)))
    centered = v - (gl.sum(v, 1) / 128)[:, None]
    z = centered * gl.rsqrt(gl.sum(centered * centered, 1) / 128 + eps)[:, None]
    return z * gl.load(nw + ch)[None, :] + gl.load(nb + ch)[None, :]


@gluon.jit
def _bias(b, N: gl.constexpr, L: gl.constexpr):
    ch = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, L)))
    return gl.load(b + ch).to(gl.float32)


@gluon.jit
def _tail(
    X,
    BASE,
    P,
    NW,
    NB,
    CW,
    CB,
    Y,
    RES,
    rows,
    EPS: gl.constexpr,
    NEXT_EPS: gl.constexpr,
    NORM: gl.constexpr,
    SKIP,
    BW,
    BB,
    POST,
    BEPS: gl.constexpr,
    FINAL: gl.constexpr,
    GELU,
    W,
    KEEP_BASE: gl.constexpr,
    WIDE: gl.constexpr = False,
):
    # Narrower panels on Ada avoid spilling the live FC2 and residual matrices.
    K: gl.constexpr = 16 if W is None else 32
    S: gl.constexpr = 6 if W is None else 5
    M: gl.constexpr = 64
    ML: gl.constexpr = NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    # Cover one MMA row group per warp with Ada's narrower K panel.
    if W is None:
        L: gl.constexpr = BlockedLayout([1, 4 if NORM else 8], [16, 2], [4, 1], [1, 0])
    else:
        L: gl.constexpr = BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    if W is None:
        layout: gl.constexpr = SwizzledSharedLayout(8, 1, 8, [1, 0])
        buf = gl.allocate_shared_memory(gl.bfloat16, (S, K, 128), layout)
        bars = None
        W = P
    else:
        buf = gl.allocate_shared_memory(gl.bfloat16, (S, K, 128), W.layout)
        bars = mbarrier.allocate_mbarrier(S)
    for i in gl.static_range(S):
        if bars is not None:
            mbarrier.init(bars.index(i), count=1)
        if bars is not None or i < S - 1:
            _issue(W, buf, bars, i, K, S, not NORM)
    # At group end consume the recently produced end of the row grid first.
    # Reversing the CTA order does not change the reductions within a row.
    tile = gl.program_id(0)
    if not NORM:
        tile = gl.num_programs(0) - 1 - tile
    if WIDE:
        tile = tile.to(gl.int64)
    m = tile * M
    row = m + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, L)))
    d = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, L)))
    proj = gl.full((M, 128), 0.0, gl.float32, layout=gl.constexpr(ML))
    for i in gl.static_range(128 // K):
        # Retire the inputs as we go so L2 favors the outputs about to be
        # read by the next window layer, as well as the shared GELU table.
        x = gl.load(
            X + row[:, None] * 128 + (d[None, :] + K * i),
            (row < rows)[:, None],
            0.0,
            eviction_policy="evict_first",
        )
        wp = _read(W, buf, bars, i, K, S, LB, not NORM)
        proj = mma_v2(gl.convert_layout(x, LA), wp, proj, input_precision="ieee")
    p = (proj + _bias(P + 81920, 128, ML)[None, :]).to(gl.bfloat16)
    r = m + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, ML)))
    ch = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, ML)))
    off = r[:, None] * 128 + ch[None, :]
    mask = (r < rows)[:, None]
    residual = gl.load(
        BASE + off, mask, 0.0, eviction_policy=gl.constexpr("" if KEEP_BASE else "evict_first")
    ) + p.to(gl.float32)
    z = _norm(residual, NW, NB, EPS, ML).to(gl.bfloat16)
    # Compute just one strip of GELU activations at a time; the original
    # FP32 residual stays live until FC2 reaches its BF16 round point.
    acc = gl.full((M, 128), 0.0, gl.float32, layout=gl.constexpr(ML))
    for i in gl.static_range(256 // K):
        zero = gl.full((M, K), 0.0, gl.float32, layout=gl.constexpr(ML))
        w1 = _read(W, buf, bars, 128 // K + 2 * i, K, S, LB, not NORM)
        fc = mma_v2(gl.convert_layout(z, LA), w1, zero, input_precision="ieee")
        u = (fc + _bias(P + 82048 + K * i, K, ML)[None, :]).to(gl.bfloat16)
        h = gl.load(GELU + u.to(gl.uint16, bitcast=True).to(gl.int32), eviction_policy="evict_last")
        w2 = _read(W, buf, bars, 128 // K + 2 * i + 1, K, S, LB, not NORM)
        acc = mma_v2(gl.convert_layout(h, LA), w2, acc, input_precision="ieee")
    v = residual + (acc + _bias(P + 82304, 128, ML)[None, :]).to(gl.bfloat16).to(gl.float32)
    if NORM:
        LF: gl.constexpr = BlockedLayout([1, 4], [1, 32], [4, 1], [1, 0])
        fr = m + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, LF)))
        fc = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, LF)))
        gl.store(RES + fr[:, None] * 128 + fc[None, :], gl.convert_layout(v, LF), (fr < rows)[:, None])
        y = _norm(v, CW, CB, NEXT_EPS, ML)
    else:
        a = gl.convert_layout(v.to(gl.bfloat16), LA)
        panels = ()
        for i in gl.static_range(128 // K):
            w = _read(W, buf, bars, 640 // K + i, K, S, LB, True)
            zero = gl.full((M, K), 0.0, gl.float32, layout=gl.constexpr(ML))
            panels += (mma_v2(a, w, zero, input_precision="ieee"),)
        # Assemble the group projection without reloading the activations.
        # Join high to low panel bits so the innermost axis is the panel index.
        if K == 16:
            panels = (
                gl.join(panels[0], panels[4]),
                gl.join(panels[1], panels[5]),
                gl.join(panels[2], panels[6]),
                gl.join(panels[3], panels[7]),
            )
        even = gl.join(panels[0], panels[2])
        odd = gl.join(panels[1], panels[3])
        wide = gl.reshape(gl.join(even, odd), (M, K, 128 // K))
        update = gl.convert_layout(gl.reshape(gl.permute(wide, (0, 2, 1)), (M, 128)), ML)
        update += gl.load(CB + ch).to(gl.bfloat16).to(gl.float32)[None, :]
        LF: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
        fr = m + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, LF)))
        fc = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, LF)))
        dst = fr[:, None] * 128 + fc[None, :]
        valid = (fr < rows)[:, None]
        summed = gl.load(SKIP + dst, valid, 0.0) + gl.convert_layout(update.to(gl.bfloat16), LF).to(
            gl.float32
        )
        y = _norm(summed, BW, BB, BEPS, LF)
        if not FINAL:
            gl.store(RES + dst, summed, valid)
        if POST is not None:
            y += gl.load(POST + dst, valid, 0.0).to(gl.float32)
    if bars is not None:
        gl.barrier()
        for i in gl.static_range(S):
            mbarrier.invalidate(bars.index(i))
    if Y.dtype.element_ty == gl.bfloat16:
        LY: gl.constexpr = BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
        yr = m + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, LY)))
        yc = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, LY)))
        gl.store(
            Y + yr[:, None] * 128 + yc[None, :],
            gl.convert_layout(y.to(gl.bfloat16), LY),
            (yr < rows)[:, None],
        )
    else:
        gl.store(Y + dst, y, valid)
