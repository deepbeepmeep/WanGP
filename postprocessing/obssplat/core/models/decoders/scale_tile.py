# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Register-tiled IEEE FP32 scale-head MLP on the output grid."""

from __future__ import annotations

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, DotOperandLayout, SliceLayout


@gluon.jit
def _relu(v):
    return gl.where(v < 0.0, 0.0, v)


@gluon.jit
def _index(x, N: gl.constexpr):
    nearest = gl.inline_asm_elementwise(
        "cvt.rni.s32.f32 $0, $1;", "=r,f", [x], dtype=gl.int32, is_pure=True, pack=1
    )
    return gl.minimum(gl.maximum(nearest, 0), N - 1)


@gluon.jit
def _implicit(
    F,
    YS,
    XS,
    PW,
    PB,
    W1,
    B1,
    W2,
    B2,
    BASE,
    Y,
    H: gl.constexpr,
    W: gl.constexpr,
    OH: gl.constexpr,
    OW: gl.constexpr,
    FS0: gl.constexpr,
    FS1: gl.constexpr,
    FS2: gl.constexpr,
    FS3: gl.constexpr,
    BS0: gl.constexpr,
    BS1: gl.constexpr,
    BS2: gl.constexpr,
    BS3: gl.constexpr,
):
    n = gl.program_id(1).to(gl.int64)
    p = gl.program_id(0)
    M: gl.constexpr = 64
    K: gl.constexpr = 16
    L: gl.constexpr = BlockedLayout([4, 8], [4, 8], [4, 1], [1, 0])
    LO: gl.constexpr = BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    r = gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, LO)))
    d = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, LO)))
    x = (p % gl.cdiv(OW, 8)) * 8 + r % 8
    y = (p // gl.cdiv(OW, 8)) * 8 + r // 8
    valid = (x < OW) & (y < OH)
    xx = gl.load(XS + x, x < OW, 0.0)
    yy = gl.load(YS + y, y < OH, 0.0)
    idx = _index(xx, W)
    idy = _index(yy, H)
    dx = xx - idx
    dy = yy - idy
    acc = gl.full((M, 64), 0.0, gl.float32, layout=gl.constexpr(L))
    krow = gl.arange(0, K, layout=gl.constexpr(SliceLayout(1, LO)))
    oc = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, LO)))
    for j in gl.static_range(64 // K):
        k = j * K + d
        pos = gl.fma(
            dy[:, None], gl.load(PW + k * 3 + 1)[None, :], dx[:, None] * gl.load(PW + k * 3)[None, :]
        )
        pos = gl.fma(gl.load(PW + k * 3 + 2)[None, :], H / OH, pos) + gl.load(PB + k)[None, :]
        a = _relu(gl.load(F + (n * FS0 + idy * FS2 + idx * FS3)[:, None] + k[None, :] * FS1) + pos)
        wt = gl.load(W1 + (j * K + krow)[:, None] * 64 + oc[None, :])
        aa = gl.convert_layout(a, gl.constexpr(DotOperandLayout(0, L, 0)))
        bb = gl.convert_layout(wt, gl.constexpr(DotOperandLayout(1, L, 0)))
        acc = gl.dot_fma(aa, bb, acc)
    v = _relu(gl.convert_layout(acc, LO) + gl.load(B1 + oc)[None, :])
    addr = n * 3 * OH * OW + y * OW + x
    for c in gl.static_range(3):
        diff = gl.sum(v * gl.load(W2 + c * 64 + oc)[None, :], axis=1) + gl.load(B2 + c)
        gl.store(
            Y + addr + c * OH * OW,
            gl.load(BASE + n * BS0 + c * BS1 + y * BS2 + x * BS3, valid, 0.0) + diff,
            valid,
        )


def eval_tiled(f, base, ys, xs, pw, pb, w1, b1, w2, b2, out):
    n, _, h, w = f.shape
    oh, ow = base.shape[-2:]
    _implicit[(triton.cdiv(oh, 8) * triton.cdiv(ow, 8), n)](
        f,
        ys,
        xs,
        pw,
        pb,
        w1.T.contiguous(),
        b1,
        w2,
        b2,
        base,
        out,
        h,
        w,
        oh,
        ow,
        *f.stride(),
        *base.stride(),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
