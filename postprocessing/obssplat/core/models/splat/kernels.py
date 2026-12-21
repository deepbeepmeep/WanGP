# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Triton kernels of the splat.

The same function as ``reference.splat`` (bilinear scatter of ``w · [f, 1]`` onto a grid padded by
the blur radius, separable Gaussian blur, crop, ``X = A[:C] / (A[C] + ε)``, ``log(A[C] + ε)``),
differentiable in payload, positions and weights:

forward
  1. ``_scatter``: per block of points, the 4 bilinear corners × (C + 1) channels are added with
     FP32 atomics to a channels-last accumulator ``[B, Hp, Wp, C + 1]`` (corners outside the
     padded grid are dropped, as in the reference);
  2. ``_blur_h``: horizontal 7-tap pass over all padded rows, the cropped columns only;
  3. ``_blur_v_norm``: vertical pass on the cropped rows, normalisation and log-coverage, written
     as ``X [B, C, H, W]`` and ``log_cov [B, 1, H, W]`` (the reference's layouts), plus the
     coverage for the backward pass.
backward (the adjoints in reverse order; no atomics)
  4. ``_bwd_v``: ``dA`` from ``(dX, dlog_cov, X, coverage)`` on the fly, vertical adjoint onto the
     padded rows;
  5. ``_bwd_h``: horizontal adjoint onto the padded columns;
  6. ``_gather``: per point, the corners' gradients → payload, weight and position gradients.

Everything is FP32; the payload may be BF16 / FP32 and strided (read as FP32: the values of
``.float()``). Only the summation order differs from the reference (atomics, tap order).
Where the 7 × 7 window holds only zeros the blur gives exact zeros, so zero coverage gives
X = 0 and log ε exactly, as the reference.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from postprocessing.obssplat.core.models.splat import reference

POINTS = 128  # points per program (scatter)
# points per program (gather): 16 -> 404 us per call against 615 for 64 (the 53-target
# shapes: 424 images x 4096 points, 20 channels, 4 warps)
POINTS_GATHER = 16
PIXELS = 64  # pixels per program (blur passes)
# _blur_h with up to 32 channels: 32 pixels per program, one warp: 1789 us per call against 1998 for
# 64 / 4 warps (bitwise the same: every output is the same 7-tap sum)
BLUR_H_PIXELS = 32
BLUR_H_WARPS = 1
# backward blur adjoints: one pass over the rows with the last 2R + 1 rows in registers (vertical,
# radius 3) and rows as flat arrays (horizontal); off: the per-row kernels _bwd_v / _bwd_h
ROLLING_BWD = True
# the same for the forward vertical pass (bit-identical to _blur_v_norm: same products, same
# summation order; a flat forward horizontal pass was slower than _blur_h)
ROLLING_FWD = True
ROLL_PIXELS = 32  # columns per program (rolling vertical adjoint)
# elements per program and warps (flat horizontal adjoint): 512 / 8 -> 2182 us per call against
# 2618 for 1024 / 4 (bitwise the same)
FLAT_BLOCK = 512
FLAT_WARPS = 8


@triton.jit
def _scatter(
    pay_ptr, pos_ptr, w_ptr, acc_ptr,
    sp_b, sp_n, sp_c, sq_b, sq_n, sq_k, sw_b, sw_n,
    N, Hp, Wp, pad,
    C: tl.constexpr, CP: tl.constexpr, BLOCK: tl.constexpr, ADJACENT: tl.constexpr = False,
    Y_START=None,
):  # fmt: skip
    b = tl.program_id(1 if ADJACENT else 0).to(tl.int64)
    n = tl.program_id(0 if ADJACENT else 1) * BLOCK + tl.arange(0, BLOCK)
    nm = n < N
    if ADJACENT:
        # Both x corners of one row form a single contiguous channel span.
        lane = tl.arange(0, 2 * CP)
        ch = lane % (C + 1)
        xcorner = lane // (C + 1)
    else:
        ch = tl.arange(0, CP)
    x = tl.load(pos_ptr + b * sq_b + n * sq_n, mask=nm, other=0.0) + pad
    y = tl.load(pos_ptr + b * sq_b + n * sq_n + sq_k, mask=nm, other=0.0) + pad
    y0f = tl.floor(y)
    if Y_START is not None:
        # The padded strip receives both corners of rows in the strip and
        # the lower corner of the row just above it. Test the displaced
        # coordinates, not the source indices: motion need not be local.
        nm = nm & (y0f >= Y_START - 1) & (y0f < Y_START + Hp)
        if tl.max(nm.to(tl.int32), 0) == 0:
            return
    w = tl.load(w_ptr + b * sw_b + n * sw_n, mask=nm, other=0.0)
    f = tl.load(
        pay_ptr + b * sp_b + (n * sp_n)[:, None] + (ch * sp_c)[None, :],
        mask=nm[:, None] & (ch < C)[None, :],
        other=0.0,
    ).to(tl.float32)
    vals = tl.where((ch == C)[None, :], 1.0, f) * w[:, None]
    x0f = tl.floor(x)
    fx = x - x0f
    fy = y - y0f
    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)
    if Y_START is not None:
        # Shift only the integer address, never the FP32 interpolation.
        y0 = tl.where(nm, y0, 0) - Y_START
    acc = acc_ptr + b * Hp * Wp * (C + 1)
    vm = (ch <= C)[None, :]
    for dy in tl.static_range(2):
        if ADJACENT:
            yi = y0 + dy
            xi = x0[:, None] + xcorner[None, :]
            valid = (nm & (yi >= 0) & (yi < Hp))[:, None] & (xi >= 0) & (xi < Wp) & (xcorner < 2)[None, :]
            wx = tl.where(xcorner[None, :] == 1, fx[:, None], 1.0 - fx[:, None])
            wy = fy if dy == 1 else 1.0 - fy
            ptr = acc + ((yi * Wp + x0) * (C + 1))[:, None] + lane[None, :]
            tl.atomic_add(ptr, vals * (wx * wy[:, None]), mask=valid, sem="relaxed")
        else:
            for dx in tl.static_range(2):
                xi = x0 + dx
                yi = y0 + dy
                wx = fx if dx == 1 else 1 - fx
                wy = fy if dy == 1 else 1 - fy
                valid = nm & (xi >= 0) & (xi < Wp) & (yi >= 0) & (yi < Hp)
                ptr = acc + ((yi * Wp + xi) * (C + 1))[:, None] + ch[None, :]
                tl.atomic_add(ptr, vals * (wx * wy)[:, None], mask=valid[:, None] & vm, sem="relaxed")


@triton.jit
def _blur_h(
    acc_ptr,
    t_ptr,
    taps_ptr,
    Hp,
    Wp,
    W,
    C1: tl.constexpr,
    CP: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """T[b, r, x] = Σ_j t_j · acc[b, r, x + j] for the cropped columns x ∈ [0, W)."""
    b = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1)
    x = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, CP)
    m = (x < W)[:, None] & (ch < C1)[None, :]
    row = acc_ptr + (b * Hp + r) * Wp * C1
    out = tl.zeros([BLOCK, CP], tl.float32)
    for j in tl.static_range(2 * R + 1):
        out += tl.load(taps_ptr + j) * tl.load(row + ((x + j) * C1)[:, None] + ch[None, :], mask=m, other=0.0)
    tl.store(t_ptr + (b * Hp + r) * W * C1 + (x * C1)[:, None] + ch[None, :], out, mask=m)


@triton.jit
def _split4(v, M: tl.constexpr):
    ev, od = tl.split(tl.reshape(v, (M // 4, 2, 2)))
    a, c = tl.split(ev)
    b, d = tl.split(od)
    return a, b, c, d


@triton.jit
def _dot7(a, b, c, d, e, f, g, t0, t1, t2, t3, t4, t5, t6):
    return t0 * a + t1 * b + t2 * c + t3 * d + t4 * e + t5 * f + t6 * g


@triton.jit
def _read_quads(ptr, mask, BW: tl.constexpr, CP: tl.constexpr):
    raw = tl.load(ptr, mask, 0.0)
    return _split4(
        tl.reshape(tl.permute(tl.reshape(raw, (BW, 4, CP)), (0, 2, 1)), (BW * CP * 4,)), BW * CP * 4
    )


@triton.jit
def _blur_quads(
    A, OUT, T, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, BW: tl.constexpr
):
    # Four adjacent output columns have ten distinct input columns. Transpose
    # three short pixel runs in registers rather than striding scatter atomics.
    batch = tl.program_id(2).to(tl.int64)
    row = batch * H + tl.program_id(1)
    x = tl.program_id(0) * BW + tl.arange(0, BW)
    k = tl.arange(0, CP * 4)
    mask = (x < W)[:, None] & (k % CP < C)[None, :]
    ptr = A + ((row * (4 * W + 6) + x * 4) * C)[:, None] + (k // CP * C + k % CP)[None, :]
    a, b1, c, d = _read_quads(ptr, mask, BW, CP)
    e, f, g, h = _read_quads(ptr + 4 * C, mask, BW, CP)
    j, k1, _, _ = _read_quads(ptr + 8 * C, mask & (k // CP < 2)[None, :], BW, CP)
    t0, t1, t2, t3, t4, t5, t6 = (
        tl.load(T),
        tl.load(T + 1),
        tl.load(T + 2),
        tl.load(T + 3),
        tl.load(T + 4),
        tl.load(T + 5),
        tl.load(T + 6),
    )
    x0 = _dot7(a, b1, c, d, e, f, g, t0, t1, t2, t3, t4, t5, t6)
    x1 = _dot7(b1, c, d, e, f, g, h, t0, t1, t2, t3, t4, t5, t6)
    x2 = _dot7(c, d, e, f, g, h, j, t0, t1, t2, t3, t4, t5, t6)
    x3 = _dot7(d, e, f, g, h, j, k1, t0, t1, t2, t3, t4, t5, t6)
    v = tl.reshape(tl.join(tl.join(x0, x2), tl.join(x1, x3)), (BW, CP * 4))
    tl.store(OUT + ((row * W + x) * C * 4)[:, None] + k[None, :], v, (x < W)[:, None] & (k < C * 4)[None, :])


@triton.jit
def _blur_v_norm(
    t_ptr, x_ptr, log_ptr, cov_ptr, taps_ptr, Hp, H, W, eps,
    C: tl.constexpr, CP: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """A[b, :, y, x] = Σ_i t_i · T[b, y + i, x]; X = A[:C] / (A[C] + ε), log(A[C] + ε)."""
    b = tl.program_id(0).to(tl.int64)
    y = tl.program_id(1)
    x = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, CP)
    xm = x < W
    m = xm[:, None] & (ch <= C)[None, :]
    a = tl.zeros([BLOCK, CP], tl.float32)
    for i in tl.static_range(2 * R + 1):
        row = t_ptr + (b * Hp + y + i) * W * (C + 1)
        a += tl.load(taps_ptr + i) * tl.load(row + (x * (C + 1))[:, None] + ch[None, :], mask=m, other=0.0)
    cov = tl.sum(tl.where((ch == C)[None, :], a, 0.0), axis=1) + eps
    hw = H * W
    tl.store(
        x_ptr + b * C * hw + (ch * hw)[None, :] + (y * W + x)[:, None],
        a / cov[:, None],
        mask=xm[:, None] & (ch < C)[None, :],
    )
    tl.store(log_ptr + b * hw + y * W + x, tl.log(cov), mask=xm)
    tl.store(cov_ptr + b * hw + y * W + x, cov, mask=xm)


@triton.jit
def _bwd_v(
    gx_ptr, glog_ptr, x_ptr, cov_ptr, dt_ptr, taps_ptr,
    sg_b, sg_c, sg_h, sg_w, sl_b, sl_h, sl_w,
    Hp, H, W,
    HAS_GLOG: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """dT[b, r, x] = Σ_i t_i · dA[b, r − i, x] (padded row r, cropped column x), with
    dA[:C] = dX / cov and dA[C] = (dlog − Σ_c dX_c X_c) / cov computed on the fly."""
    b = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1)
    x = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, CP)
    xm = x < W
    cm = ch < C
    hw = H * W
    out = tl.zeros([BLOCK, CP], tl.float32)
    for i in tl.static_range(2 * R + 1):
        yy = r - i
        rm = xm & (yy >= 0) & (yy < H)
        m = rm[:, None] & cm[None, :]
        g = tl.load(
            gx_ptr + b * sg_b + (ch * sg_c)[None, :] + (yy * sg_h + x * sg_w)[:, None], mask=m, other=0.0
        )
        xv = tl.load(x_ptr + b * C * hw + (ch * hw)[None, :] + (yy * W + x)[:, None], mask=m, other=0.0)
        cov = tl.load(cov_ptr + b * hw + yy * W + x, mask=rm, other=1.0)
        dlog = tl.zeros([BLOCK], tl.float32)
        if HAS_GLOG:
            dlog = tl.load(glog_ptr + b * sl_b + yy * sl_h + x * sl_w, mask=rm, other=0.0)
        dcov = (dlog - tl.sum(g * xv, axis=1)) / cov
        da = tl.where((ch == C)[None, :], dcov[:, None], g / cov[:, None])
        out += tl.load(taps_ptr + i) * da
    m = xm[:, None] & (ch <= C)[None, :]
    tl.store(dt_ptr + (b * Hp + r) * W * (C + 1) + (x * (C + 1))[:, None] + ch[None, :], out, mask=m)


@triton.jit
def _blur_v_roll(
    t_ptr, x_ptr, log_ptr, cov_ptr, taps_ptr, Hp, H, W, eps,
    C: tl.constexpr, CP: tl.constexpr, BLOCK: tl.constexpr, STAGES: tl.constexpr = 1,
):  # fmt: skip
    """``_blur_v_norm`` for radius 3 in one pass over the padded rows of a column strip: the last
    seven T rows stay in registers (u_i = T[s − 6 + i]) and output row y = s − 6 is summed in the
    order of ``_blur_v_norm`` (i = 0 .. 6), so the result is bit-identical."""
    b = tl.program_id(0).to(tl.int64)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, CP)
    xm = x < W
    m = xm[:, None] & (ch <= C)[None, :]
    t0 = tl.load(taps_ptr + 0)
    t1 = tl.load(taps_ptr + 1)
    t2 = tl.load(taps_ptr + 2)
    t3 = tl.load(taps_ptr + 3)
    t4 = tl.load(taps_ptr + 4)
    t5 = tl.load(taps_ptr + 5)
    t6 = tl.load(taps_ptr + 6)
    col = t_ptr + b * Hp * W * (C + 1) + (x * (C + 1))[:, None] + ch[None, :]
    u1 = tl.load(col + 0 * W * (C + 1), mask=m, other=0.0)
    u2 = tl.load(col + 1 * W * (C + 1), mask=m, other=0.0)
    u3 = tl.load(col + 2 * W * (C + 1), mask=m, other=0.0)
    u4 = tl.load(col + 3 * W * (C + 1), mask=m, other=0.0)
    u5 = tl.load(col + 4 * W * (C + 1), mask=m, other=0.0)
    u6 = tl.load(col + 5 * W * (C + 1), mask=m, other=0.0)
    hw = H * W
    for y in tl.range(0, H, num_stages=STAGES):
        u0 = u1
        u1 = u2
        u2 = u3
        u3 = u4
        u4 = u5
        u5 = u6
        u6 = tl.load(col + (y + 6) * W * (C + 1), mask=m, other=0.0)
        a = tl.zeros([BLOCK, CP], tl.float32)
        a += t0 * u0
        a += t1 * u1
        a += t2 * u2
        a += t3 * u3
        a += t4 * u4
        a += t5 * u5
        a += t6 * u6
        cov = tl.sum(tl.where((ch == C)[None, :], a, 0.0), axis=1) + eps
        tl.store(
            x_ptr + b * C * hw + (ch * hw)[None, :] + (y * W + x)[:, None],
            a / cov[:, None],
            mask=xm[:, None] & (ch < C)[None, :],
        )
        tl.store(log_ptr + b * hw + y * W + x, tl.log(cov), mask=xm)
        tl.store(cov_ptr + b * hw + y * W + x, cov, mask=xm)


@triton.jit
def _dA_row(
    gx_ptr, glog_ptr, x_ptr, cov_ptr, b, yy, x, xm, ch, cm, sg_b, sg_c, sg_h, sg_w, sl_b, sl_h, sl_w, H, W,
    HAS_GLOG: tl.constexpr, C: tl.constexpr,
):  # fmt: skip
    """dA[b, :, yy, x] of ``_bwd_v`` (zero for rows yy >= H)."""
    hw = H * W
    rm = xm & (yy < H)
    m = rm[:, None] & cm[None, :]
    g = tl.load(gx_ptr + b * sg_b + (ch * sg_c)[None, :] + (yy * sg_h + x * sg_w)[:, None], mask=m, other=0.0)
    xv = tl.load(x_ptr + b * C * hw + (ch * hw)[None, :] + (yy * W + x)[:, None], mask=m, other=0.0)
    cov = tl.load(cov_ptr + b * hw + yy * W + x, mask=rm, other=1.0)
    dlog = tl.zeros(x.shape, tl.float32)
    if HAS_GLOG:
        dlog = tl.load(glog_ptr + b * sl_b + yy * sl_h + x * sl_w, mask=rm, other=0.0)
    dcov = (dlog - tl.sum(g * xv, axis=1)) / cov
    return tl.where((ch == C)[None, :], dcov[:, None], g / cov[:, None])


@triton.jit
def _bwd_v_roll(
    gx_ptr, glog_ptr, x_ptr, cov_ptr, dt_ptr, taps_ptr,
    sg_b, sg_c, sg_h, sg_w, sl_b, sl_h, sl_w,
    Hp, H, W,
    HAS_GLOG: tl.constexpr, C: tl.constexpr, CP: tl.constexpr, BLOCK: tl.constexpr, STAGES: tl.constexpr = 1,
):  # fmt: skip
    """``_bwd_v`` for radius 3 in one pass over the padded rows of a column strip: each dA row is
    computed and read once, the last seven are kept in registers (d_i = dA[r − i]), and
    dT[r] = Σ_i t_i · d_i in tap order (``_bwd_v`` recomputes and re-reads every row seven times)."""
    b = tl.program_id(0).to(tl.int64)
    x = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, CP)
    xm = x < W
    cm = ch < C
    t0 = tl.load(taps_ptr + 0)
    t1 = tl.load(taps_ptr + 1)
    t2 = tl.load(taps_ptr + 2)
    t3 = tl.load(taps_ptr + 3)
    t4 = tl.load(taps_ptr + 4)
    t5 = tl.load(taps_ptr + 5)
    t6 = tl.load(taps_ptr + 6)
    d1 = tl.zeros([BLOCK, CP], tl.float32)
    d2 = tl.zeros([BLOCK, CP], tl.float32)
    d3 = tl.zeros([BLOCK, CP], tl.float32)
    d4 = tl.zeros([BLOCK, CP], tl.float32)
    d5 = tl.zeros([BLOCK, CP], tl.float32)
    d6 = tl.zeros([BLOCK, CP], tl.float32)
    om = xm[:, None] & (ch <= C)[None, :]
    optr = dt_ptr + b * Hp * W * (C + 1) + (x * (C + 1))[:, None] + ch[None, :]
    for r in tl.range(0, Hp, num_stages=STAGES):
        d0 = _dA_row(
            gx_ptr, glog_ptr, x_ptr, cov_ptr, b, r, x, xm, ch, cm, sg_b, sg_c, sg_h, sg_w, sl_b, sl_h, sl_w,
            H, W, HAS_GLOG, C,
        )  # fmt: skip
        out = tl.zeros([BLOCK, CP], tl.float32)
        out += t0 * d0
        out += t1 * d1
        out += t2 * d2
        out += t3 * d3
        out += t4 * d4
        out += t5 * d5
        out += t6 * d6
        tl.store(optr + r * W * (C + 1), out, mask=om)
        d6 = d5
        d5 = d4
        d4 = d3
        d3 = d2
        d2 = d1
        d1 = d0


@triton.jit
def _bwd_h_flat(dt_ptr, dacc_ptr, taps_ptr, W, Wp, C1: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr):
    """``_bwd_h`` with a row as one flat array: element k = xp · C1 + c of a dacc row takes tap j
    from k − j · C1 of the dT row (valid for 0 ≤ xp − j < W); same taps, same order, every lane
    busy (``_bwd_h`` pads the C1 channels to a power of two)."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    km = k < Wp * C1
    xp = k // C1
    src = dt_ptr + row * W * C1
    out = tl.zeros([BLOCK], tl.float32)
    for j in tl.static_range(2 * R + 1):
        xx = xp - j
        m = km & (xx >= 0) & (xx < W)
        out += tl.load(taps_ptr + j) * tl.load(src + (k - j * C1), mask=m, other=0.0)
    tl.store(dacc_ptr + row * Wp * C1 + k, out, mask=km)


@triton.jit
def _bwd_h(
    dt_ptr,
    dacc_ptr,
    taps_ptr,
    Hp,
    Wp,
    W,
    C1: tl.constexpr,
    CP: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """dacc[b, r, xp] = Σ_j t_j · dT[b, r, xp − j] (cropped columns only)."""
    b = tl.program_id(0).to(tl.int64)
    r = tl.program_id(1)
    xp = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, CP)
    row = dt_ptr + (b * Hp + r) * W * C1
    out = tl.zeros([BLOCK, CP], tl.float32)
    for j in tl.static_range(2 * R + 1):
        xx = xp - j
        m = ((xx >= 0) & (xx < W))[:, None] & (ch < C1)[None, :]
        out += tl.load(taps_ptr + j) * tl.load(row + (xx * C1)[:, None] + ch[None, :], mask=m, other=0.0)
    m = (xp < Wp)[:, None] & (ch < C1)[None, :]
    tl.store(dacc_ptr + (b * Hp + r) * Wp * C1 + (xp * C1)[:, None] + ch[None, :], out, mask=m)


@triton.jit
def _corner(dacc, ch, xi, yi, Wp, Hp, nm, vm, C1):
    valid = nm & (xi >= 0) & (xi < Wp) & (yi >= 0) & (yi < Hp)
    return tl.load(dacc + ((yi * Wp + xi) * C1)[:, None] + ch[None, :], mask=valid[:, None] & vm, other=0.0)


@triton.jit
def _gather(
    pay_ptr, pos_ptr, w_ptr, dacc_ptr, gpay_ptr, gpos_ptr, gw_ptr,
    sp_b, sp_n, sp_c, sq_b, sq_n, sq_k, sw_b, sw_n,
    sgp_b, sgp_n, sgp_c, sgq_b, sgq_n, sgq_k, sgw_b, sgw_n,
    N, Hp, Wp, pad,
    C: tl.constexpr, CP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    b = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    nm = n < N
    ch = tl.arange(0, CP)
    cm = ch < C
    x = tl.load(pos_ptr + b * sq_b + n * sq_n, mask=nm, other=0.0) + pad
    y = tl.load(pos_ptr + b * sq_b + n * sq_n + sq_k, mask=nm, other=0.0) + pad
    w = tl.load(w_ptr + b * sw_b + n * sw_n, mask=nm, other=0.0)
    f = tl.load(
        pay_ptr + b * sp_b + (n * sp_n)[:, None] + (ch * sp_c)[None, :],
        mask=nm[:, None] & cm[None, :],
        other=0.0,
    ).to(tl.float32)
    unit = tl.where((ch == C)[None, :], 1.0, f)  # [f, 1]
    x0f = tl.floor(x)
    y0f = tl.floor(y)
    fx = x - x0f
    fy = y - y0f
    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)
    dacc = dacc_ptr + b * Hp * Wp * (C + 1)
    vm = (ch <= C)[None, :]
    # corners one at a time (register pressure): d loss / d values (= w · [f, 1]) accumulates in
    # gv with the scatter's corner weights (wx · wy); d_k = Σ_c values_c · dacc_c per corner
    g = _corner(dacc, ch, x0, y0, Wp, Hp, nm, vm, C + 1)
    gv = ((1 - fx) * (1 - fy))[:, None] * g
    d00 = tl.sum(unit * g, axis=1) * w
    g = _corner(dacc, ch, x0 + 1, y0, Wp, Hp, nm, vm, C + 1)
    gv += (fx * (1 - fy))[:, None] * g
    d01 = tl.sum(unit * g, axis=1) * w
    g = _corner(dacc, ch, x0, y0 + 1, Wp, Hp, nm, vm, C + 1)
    gv += ((1 - fx) * fy)[:, None] * g
    d10 = tl.sum(unit * g, axis=1) * w
    g = _corner(dacc, ch, x0 + 1, y0 + 1, Wp, Hp, nm, vm, C + 1)
    gv += (fx * fy)[:, None] * g
    d11 = tl.sum(unit * g, axis=1) * w
    gx = (1 - fy) * (d01 - d00) + fy * (d11 - d10)
    gy = (1 - fx) * (d10 - d00) + fx * (d11 - d01)
    tl.store(
        gpay_ptr + b * sgp_b + (n * sgp_n)[:, None] + (ch * sgp_c)[None, :],
        gv * w[:, None],
        mask=nm[:, None] & cm[None, :],
    )
    tl.store(gw_ptr + b * sgw_b + n * sgw_n, tl.sum(gv * unit, axis=1), mask=nm)
    tl.store(gpos_ptr + b * sgq_b + n * sgq_n, gx, mask=nm)
    tl.store(gpos_ptr + b * sgq_b + n * sgq_n + sgq_k, gy, mask=nm)


@functools.lru_cache(maxsize=16)
def _blocks(cp: int) -> tuple[int, int, int]:
    """(points per scatter program, pixels per blur program, points per gather program): tiles of
    about the same size whatever the channel count."""
    return (
        max(16, min(POINTS, 4096 // cp)),
        max(16, min(PIXELS, 2048 // cp)),
        max(16, min(POINTS_GATHER, 2048 // cp)),
    )


def _taps(sigma: float, device: torch.device) -> torch.Tensor:
    """Cached per device: building them per call meant a pageable host → device copy, which blocks
    the CPU until the GPU has caught up (and is not allowed in CUDA graph capture)."""
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())  # one cache entry per GPU
    return _cached_taps(float(sigma), device)


@functools.lru_cache(maxsize=16)
def _cached_taps(sigma: float, device: torch.device) -> torch.Tensor:
    return reference.gaussian_taps(sigma, reference.RADIUS, torch.float32, device)


def warm_taps(device: torch.device | str, sigmas=(reference.SIGMA,)) -> None:
    """Fills the taps cache before compiled / CUDA-graphed steps: a cached tensor first created
    during a CUDA-graph warm-up would live in the graph's memory pool, untracked (cudagraph trees
    refuse to record then)."""
    for sigma in sigmas:
        _taps(sigma, torch.device(device))


def _scatter_horizontal(payload, pos, weight, height, width, sigma, subpixels=False):
    """Scatter to the padded grid and blur its rows (shared by both output layouts)."""
    b, n, c = payload.shape
    r = reference.RADIUS
    hp, wp = height + 2 * r, width + 2 * r
    cp = triton.next_power_of_2(c + 1)
    points, pixels, _ = _blocks(cp)
    dev = payload.device
    acc = torch.zeros(b, hp, wp, c + 1, device=dev, dtype=torch.float32)
    if subpixels:
        points = 16
    grid = (triton.cdiv(n, points), b) if subpixels else (b, triton.cdiv(n, points))
    _scatter[grid](
        payload, pos, weight, acc, *payload.stride(), *pos.stride(), *weight.stride(),
        n, hp, wp, float(r), C=c, CP=cp, BLOCK=points, ADJACENT=subpixels, num_warps=4,
    )  # fmt: skip
    taps = _taps(sigma, dev)
    t = torch.empty(b, hp, width, c + 1, device=dev, dtype=torch.float32)
    if subpixels:
        _blur_quads[(triton.cdiv(width // 4, 8), hp, b)](
            acc, t, taps, hp, width // 4, c + 1, cp, 8, num_warps=1
        )
        return t, taps
    hpix, hwarps = (min(pixels, BLUR_H_PIXELS), BLUR_H_WARPS) if cp <= 32 else (pixels, 4)
    _blur_h[(b, hp, triton.cdiv(width, hpix))](
        acc, t, taps, hp, wp, width, C1=c + 1, CP=cp, R=r, BLOCK=hpix, num_warps=hwarps
    )
    return t, taps


@torch.library.custom_op("wangp_obssplat::splat_triton", mutates_args=())
def _splat_fwd(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    height: int,
    width: int,
    sigma: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, _, c = payload.shape
    dev = payload.device
    r = reference.RADIUS
    hp = height + 2 * r
    cp = triton.next_power_of_2(c + 1)
    _, pixels, _ = _blocks(cp)
    t, taps = _scatter_horizontal(payload, pos, weight, height, width, sigma)
    x = torch.empty(b, c, height, width, device=dev, dtype=torch.float32)
    log_cov = torch.empty(b, 1, height, width, device=dev, dtype=torch.float32)
    cov = torch.empty(b, 1, height, width, device=dev, dtype=torch.float32)
    if ROLLING_FWD and r == 3:
        strip = max(8, min(ROLL_PIXELS, 1024 // cp))
        _blur_v_roll[(b, triton.cdiv(width, strip))](
            t, x, log_cov, cov, taps, hp, height, width, eps, C=c, CP=cp, BLOCK=strip, num_warps=4
        )
    else:
        _blur_v_norm[(b, height, triton.cdiv(width, pixels))](
            t, x, log_cov, cov, taps, hp, height, width, eps, C=c, CP=cp, R=r, BLOCK=pixels
        )
    return x, log_cov, cov


@_splat_fwd.register_fake
def _(payload, pos, weight, height, width, sigma, eps):
    b, _, c = payload.shape
    new = payload.new_empty
    return (
        new((b, c, height, width), dtype=torch.float32),
        new((b, 1, height, width), dtype=torch.float32),
        new((b, 1, height, width), dtype=torch.float32),
    )


@torch.library.custom_op("wangp_obssplat::splat_triton_backward", mutates_args=())
def _splat_bwd(
    grad_x: torch.Tensor,
    grad_log: torch.Tensor,
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    x: torch.Tensor,
    cov: torch.Tensor,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, c = payload.shape
    height, width = x.shape[-2:]
    r = reference.RADIUS
    hp, wp = height + 2 * r, width + 2 * r
    cp = triton.next_power_of_2(c + 1)
    _, pixels, points = _blocks(cp)
    dev = payload.device
    taps = _taps(sigma, dev)
    has_glog = grad_log.numel() > 0
    glog = grad_log if has_glog else cov  # placeholder pointer, unused
    dt = torch.empty(b, hp, width, c + 1, device=dev, dtype=torch.float32)
    gstrides = (grad_x.stride(0), grad_x.stride(1), grad_x.stride(2), grad_x.stride(3))
    lstrides = (glog.stride(0), glog.stride(2), glog.stride(3))
    if ROLLING_BWD and r == 3:
        strip = max(8, min(ROLL_PIXELS, 1024 // cp))
        _bwd_v_roll[(b, triton.cdiv(width, strip))](
            grad_x, glog, x, cov, dt, taps, *gstrides, *lstrides,
            hp, height, width, HAS_GLOG=has_glog, C=c, CP=cp, BLOCK=strip, num_warps=4,
        )  # fmt: skip
    else:
        _bwd_v[(b, hp, triton.cdiv(width, pixels))](
            grad_x, glog, x, cov, dt, taps, *gstrides, *lstrides,
            hp, height, width, HAS_GLOG=has_glog, C=c, CP=cp, R=r, BLOCK=pixels,
        )  # fmt: skip
    dacc = torch.empty(b, hp, wp, c + 1, device=dev, dtype=torch.float32)
    if ROLLING_BWD:
        _bwd_h_flat[(b * hp, triton.cdiv(wp * (c + 1), FLAT_BLOCK))](
            dt, dacc, taps, width, wp, C1=c + 1, R=r, BLOCK=FLAT_BLOCK, num_warps=FLAT_WARPS
        )
    else:
        _bwd_h[(b, hp, triton.cdiv(wp, pixels))](
            dt, dacc, taps, hp, wp, width, C1=c + 1, CP=cp, R=r, BLOCK=pixels
        )
    del dt
    g_pay = torch.empty_like(payload, dtype=torch.float32)
    g_pos = torch.empty_like(pos)
    g_w = torch.empty_like(weight)
    _gather[(b, triton.cdiv(n, points))](
        payload, pos, weight, dacc, g_pay, g_pos, g_w,
        *payload.stride(), *pos.stride(), *weight.stride(), *g_pay.stride(), *g_pos.stride(), *g_w.stride(),
        n, hp, wp, float(r), C=c, CP=cp, BLOCK=points, num_warps=4,
    )  # fmt: skip
    return g_pay.to(payload.dtype), g_pos, g_w


@_splat_bwd.register_fake
def _(grad_x, grad_log, payload, pos, weight, x, cov, sigma):
    return torch.empty_like(payload), torch.empty_like(pos), torch.empty_like(weight)


def _setup_context(ctx, inputs, output):
    payload, pos, weight, _height, _width, sigma, _eps = inputs
    x, _log_cov, cov = output
    ctx.sigma = sigma
    ctx.save_for_backward(payload, pos, weight, x, cov)
    ctx.mark_non_differentiable(cov)


def _backward(ctx, grad_x, grad_log, _grad_cov):
    payload, pos, weight, x, cov = ctx.saved_tensors
    if grad_x is None:
        grad_x = torch.zeros_like(x)
    if grad_log is None:
        grad_log = x.new_empty(0)
    g_pay, g_pos, g_w = _splat_bwd(grad_x, grad_log, payload, pos, weight, x, cov, ctx.sigma)
    return g_pay, g_pos, g_w, None, None, None, None


_splat_fwd.register_autograd(_backward, setup_context=_setup_context)


def splat(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    hw: tuple[int, int],
    sigma: float = reference.SIGMA,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``reference.splat`` with the Triton kernels: ``(X [B, C, H, W], log_coverage [B, 1, H, W])``."""
    reference._check(payload, pos, weight)
    if pos.dtype != torch.float32 or weight.dtype != torch.float32:
        raise TypeError(
            f"the Triton splat takes FP32 positions and weights, got {pos.dtype} / {weight.dtype}"
        )
    with torch.autocast(pos.device.type, enabled=False):
        x, log_cov, _ = _splat_fwd(payload, pos, weight, hw[0], hw[1], float(sigma), float(eps))
    return x, log_cov
