# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Exact piecewise-affine decomposition of the regular 8x implicit head.

Each 4x4 or 8x4 region has one nearest LR feature. Since its coordinate offsets are
monotone along each axis, a channel's minimum and maximum preactivation occur
at corners selected by the signs of its learned slopes. In always-positive
channels ReLU is the identity: project their constant, x and y coefficients
once. Always-nonpositive channels contribute zero. Compact the remaining
channels and evaluate their hinge at each pixel before the second ReLU.
All feature and position arithmetic, including the projections, is FP32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, DotOperandLayout, SliceLayout

from postprocessing.obssplat.core.models.decoders.scale_tile import _relu


def _axes(f):
    return [
        (torch.arange(8 * s, device=f.device, dtype=torch.float32) + 0.5) * s / (8 * s) - 0.5
        for s in f.shape[-2:]
    ]


def affine_reference(f, base, pw, pb, w1, b1, w2, b2):
    from postprocessing.obssplat.core.models.decoders.implicit_scale import implicit_reference

    return implicit_reference(f, base, *_axes(f), pw, pb, w1, b1, w2, b2)


@triton.jit
def _project_regions(
    F,
    PW,
    PB,
    YS,
    XS,
    WT,
    ABC,
    MIX,
    COUNT,
    H: tl.constexpr,
    W: tl.constexpr,
    FS0: tl.constexpr,
    FS1: tl.constexpr,
    FS2: tl.constexpr,
    FS3: tl.constexpr,
    M: tl.constexpr,
    X: tl.constexpr,
):
    sub: tl.constexpr = 16 // X  # X by 4 regions in an 8 by 8 cell
    sid = tl.program_id(0) * M + tl.arange(0, M)
    n = tl.program_id(1).to(tl.int64)
    ok = sid < H * W * sub
    token = sid // sub
    x = token % W
    y = token // W
    ch = tl.arange(0, 64)
    dx0 = 8 * x + (sid % (8 // X)) * X
    dy0 = 8 * y + (sid // (8 // X) % 2) * 4
    xl = tl.load(XS + dx0, ok, 0.0) - x
    xh = tl.load(XS + dx0 + X - 1, ok, 0.0) - x
    yl = tl.load(YS + dy0, ok, 0.0) - y
    yh = tl.load(YS + dy0 + 3, ok, 0.0) - y
    wx = tl.load(PW + ch * 3)
    wy = tl.load(PW + ch * 3 + 1)
    pc = tl.load(PW + ch * 3 + 2)
    b = tl.load(PB + ch)
    f = tl.load(F + n * FS0 + (y * FS2 + x * FS3)[:, None] + ch[None, :] * FS1, ok[:, None], 0.0)
    low = tl.fma(
        tl.where(wy[None, :] >= 0, yl[:, None], yh[:, None]),
        wy[None, :],
        tl.where(wx[None, :] >= 0, xl[:, None], xh[:, None]) * wx[None, :],
    )
    high = tl.fma(
        tl.where(wy[None, :] >= 0, yh[:, None], yl[:, None]),
        wy[None, :],
        tl.where(wx[None, :] >= 0, xh[:, None], xl[:, None]) * wx[None, :],
    )
    # The bounds use the same FP32 operation order as the position linear.
    pos = (f + (tl.fma(pc[None, :], 0.125, low) + b[None, :])) >= 0.0
    mix = (~pos) & (~((f + (tl.fma(pc[None, :], 0.125, high) + b[None, :])) <= 0.0))
    row = n * H * W * sub + sid
    # WT is K-major; contract constant and slope vectors into output channels.
    cst = f + (pc * 0.125 + b)[None, :]
    wt = tl.load(WT + ch[:, None] * 64 + ch[None, :])
    out = ABC + row[:, None] * 192 + ch[None, :]
    tl.store(out, tl.dot(tl.where(pos, cst, 0.0), wt, input_precision="ieee"), ok[:, None])
    tl.store(out + 64, tl.dot(tl.where(pos, wx[None, :], 0.0), wt, input_precision="ieee"), ok[:, None])
    tl.store(out + 128, tl.dot(tl.where(pos, wy[None, :], 0.0), wt, input_precision="ieee"), ok[:, None])
    # One packed record per crossing channel: index bits, x and y slopes, intercept.
    ix = tl.cumsum(mix.to(tl.int32), 1) - 1
    rec = MIX + (row[:, None] * 64 + ix) * 4
    wr = ok[:, None] & mix
    tl.store(rec, ch[None, :].to(tl.float32, bitcast=True), wr)
    tl.store(rec + 1, wx[None, :], wr)
    tl.store(rec + 2, wy[None, :], wr)
    tl.store(rec + 3, cst, wr)
    tl.store(COUNT + row, tl.sum(mix.to(tl.int32), 1), ok)


@gluon.jit
def _affine_eval(
    BASE,
    YS,
    XS,
    W1,
    B1,
    W2,
    B2,
    ABC,
    IDS,
    COUNT,
    OUT,
    H: gl.constexpr,
    W: gl.constexpr,
    BS0: gl.constexpr,
    BS1: gl.constexpr,
    BS2: gl.constexpr,
    BS3: gl.constexpr,
    K: gl.constexpr,
    X: gl.constexpr,
):
    n = gl.program_id(1).to(gl.int64)
    p = gl.program_id(0)
    sub: gl.constexpr = 16 // X
    Y: gl.constexpr = 4
    row = n * H * W * sub + p
    y0 = p // sub // W
    x0 = p // sub % W
    # For a half-cell on sm_89 and sm_120 the same warp layout handles coefficient
    # loads, dot accumulators and the final four-lane RGB reductions.
    LO: gl.constexpr = BlockedLayout([1, 4], [X, 32 // X], [1, 1], [1, 0])
    L: gl.constexpr = LO if X == 8 else BlockedLayout([4, 8], [4, 8], [1, 1], [1, 0])
    r = gl.arange(0, X * Y, layout=gl.constexpr(SliceLayout(1, LO)))
    oc = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, LO)))
    d = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, LO)))
    dr = gl.arange(0, K, layout=gl.constexpr(SliceLayout(1, LO)))
    y = y0 * 8 + p % sub // (8 // X) * Y + r // X
    x = x0 * 8 + p % (8 // X) * X + r % X
    dx = gl.load(XS + x) - x0
    dy = gl.load(YS + y) - y0
    coeff = ABC + row * 192 + oc
    a = (
        gl.load(coeff)[None, :]
        + dx[:, None] * gl.load(coeff + 64)[None, :]
        + dy[:, None] * gl.load(coeff + 128)[None, :]
    )
    acc = gl.convert_layout(a, L)
    count = gl.load(COUNT + row).to(gl.int32)
    for j in range(gl.cdiv(count, K)):
        ok = j * K + d < count
        rec = IDS + (row * 64 + j * K + d) * 4
        wx = gl.load(rec + 1, ok, 0.0)
        wy = gl.load(rec + 2, ok, 0.0)
        const = gl.load(rec + 3, ok, 0.0)
        act = gl.where(
            ok[None, :],
            _relu(gl.fma(dy[:, None], wy[None, :], gl.fma(dx[:, None], wx[None, :], const[None, :]))),
            0.0,
        )
        kr = gl.load(IDS + (row * 64 + j * K + dr) * 4, j * K + dr < count, 0.0).to(gl.int32, bitcast=True)
        wt = gl.load(W1 + kr[:, None] * 64 + oc[None, :])
        acc = gl.dot_fma(
            gl.convert_layout(act, gl.constexpr(DotOperandLayout(0, L, 0))),
            gl.convert_layout(wt, gl.constexpr(DotOperandLayout(1, L, 0))),
            acc,
        )
    v = _relu(gl.convert_layout(acc, LO) + gl.load(B1 + oc)[None, :])
    for c in gl.static_range(3):
        diff = gl.sum(v * gl.load(W2 + c * 64 + oc)[None, :], 1) + gl.load(B2 + c)
        base = gl.load(BASE + n * BS0 + c * BS1 + y * BS2 + x * BS3)
        gl.store(OUT + ((n * 3 + c) * (8 * H) + y) * (8 * W) + x, base + diff)


@torch.library.custom_op("wangp_obssplat::affine_scale8", mutates_args=(), device_types="cuda")
def affine_scale8(
    f: torch.Tensor,
    base: torch.Tensor,
    pw: torch.Tensor,
    pb: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    n, c, h, w = f.shape
    if (
        c != 64
        or min(n, h, w) <= 0
        or max(h, w) > 8192
        or base.shape != (n, 3, 8 * h, 8 * w)
        or any(
            t.shape != s
            for t, s in zip(
                (pw, pb, w1, b1, w2, b2), [(64, 3), (64,), (64, 64), (64,), (3, 64), (3,)], strict=True
            )
        )
        or any(t.dtype != torch.float32 or t.device != f.device for t in (f, base, pw, pb, w1, b1, w2, b2))
    ):
        raise ValueError("expected regular 8x FP32 scale-head operands")
    ys, xs = _axes(f)
    pw, pb, w1, b1, w2, b2 = (x.contiguous() for x in (pw, pb, w1, b1, w2, b2))
    # Each region has three 64-column coefficients and at most 64 mixed
    # records. On Ada and Blackwell share a plan across all eight columns
    # and target the L2 capacity, processing at least one frame.
    capability = torch.cuda.get_device_capability(f.device)
    width = 8 if capability in ((8, 0), (8, 6), (8, 9), (12, 0)) else 4
    regions = (16 // width) * h * w
    budget = {(8, 0): 40, (8, 6): 6, (8, 9): 72, (12, 0): 96}.get(capability, 512) << 20
    step = max(1, min(n, budget // (regions * (192 * 4 + 64 * 16 + 1))))
    coeff = f.new_empty((step * regions, 3, 64))
    mixed = f.new_empty((step * regions, 64, 4))
    count = f.new_empty((step * regions,), dtype=torch.uint8)
    out = torch.empty_like(base, memory_format=torch.contiguous_format)
    wt = w1.T.contiguous()
    with torch.cuda.device(f.device), torch.autocast("cuda", enabled=False):
        for start in range(0, n, step):
            feats = f[start : start + step]
            rgb = base[start : start + step]
            dst = out[start : start + step]
            _project_regions[(triton.cdiv(regions, 16), len(feats))](
                feats,
                pw,
                pb,
                ys,
                xs,
                wt,
                coeff,
                mixed,
                count,
                h,
                w,
                *feats.stride(),
                16,
                width,
                num_warps=4,
                enable_fp_fusion=False,
            )
            _affine_eval[(regions, len(feats))](
                rgb,
                ys,
                xs,
                wt,
                b1,
                w2,
                b2,
                coeff,
                mixed,
                count,
                dst,
                h,
                w,
                *rgb.stride(),
                8,
                width,
                num_warps=1,
                enable_fp_fusion=False,
            )
    return out


@affine_scale8.register_fake
def _(f, base, pw, pb, w1, b1, w2, b2):
    return torch.empty_like(base, memory_format=torch.contiguous_format)
