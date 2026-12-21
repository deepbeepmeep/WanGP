# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fused Triton kernels for RVRT's guided deformable attention.

Same function as ``deform_attn.deform_attn_reference`` and the (patched) CUDA op:
for query frame b, head h and pixel p, the keys and values are sampled bilinearly (zero padding)
at the clip · K offset positions of their deformable groups, the query (scaled by (C / heads)^−½)
attends over the samples with a softmax and the output is the weighted sum of the values.

The CUDA op loops over the query frames, builds a [clip, 2C · K, H · W] FP32 column buffer per
frame (im2col), permutes it and runs batched 1 × d matrix products; its wrapper copies q, kv and
the offsets to contiguous FP32 first. Here one program handles (query frame, head, block of
pixels): it samples, attends with an online softmax and writes the output, without buffers or
copies. The backward pass recomputes the samples (flash-attention style, from the saved
log-sum-exp and output) and scatters the key / value gradients and the offset gradients with
atomic adds.

Numerics: inputs may be BF16 or FP32 and strided; they are converted to FP32 inside the kernel,
which gives the same values as ``.float()``. Positions, products, softmax and accumulation are
FP32; only the summation order differs from the CUDA op (~1e-6 relative). Gradients are returned
in the inputs' dtypes, as the ``.float()`` of the CUDA path does.

Supported: every head's key and value channels lie inside one deformable group each
(``(2C / groups) % (C / heads) == 0``), true for RVRT-90 / 96 / 128 (``supported``).

Backward with one head per deformable group (RVRT-128): ``_bwd_kernel_carry``. A pixel's
contributions to a sample's four corners are rank one (p · w_corner · dO for values, dl · w_corner · q
for keys, dO and q the same for all taps), so it carries the corner weights of the last footprint
from tap to tap as scalars (taps in serpentine order) and reduces a corner only once no later tap
shares it, and it gets the logit, dl and all offset gradients from four corner dot products per
sample instead of sampling the keys twice.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

BLOCK = 64  # pixels per program (forward)
WARPS_FWD = 4
# forward register cap: 279 us per call against 288 uncapped (96: 310), the same bits
MAXNREG_FWD = 128
BLOCK_BWD = 16  # pixels per program (backward; 32 before the offset-gradient stores)
WARPS_BWD = 4
# backward: offset gradients collected per pixel and stored (not atomically added) when every
# deformable group holds one head (RVRT-90 / 96 / 128); off: the atomic path (tests)
OWN_GROUP_STORES = True
# backward: horizontally adjacent pixels whose bilinear footprints share two corners (~88 % of the
# pairs on real offsets) add their contributions in registers (a warp shuffle) and send one
# reduction instead of two; off: every corner reduced separately (tests). The reductions were the
# bottleneck (SM-to-L2 crossbar 91 % busy): 206M -> 132M L2 red sectors per call on real offsets.
MERGE_SCATTER = True
# backward register cap: 142 -> 128 registers is 3 -> 4 blocks per SM, which the merged scatter needs
# (it is latency-bound once the L2 is not saturated): 1.31 -> 1.17 ms per call with both
MAXNREG_BWD = 128
# backward: _bwd_kernel_carry (corner dot products, the scatter carried across taps in serpentine
# order) instead of _bwd_kernel when every deformable group holds one head; off: _bwd_kernel
# (tests). On the dumped RVRT-128 calls of the 8k weights: 1020 -> 905 us per call, L2 reduction
# sectors 132M -> 60M; in the step -7 ms per 53-target update.
CARRY_SCATTER = True
# its register cap: 96 -> 5 blocks per SM (no cap 976 us, 128: 947, 120: 930, 92-96: 904-907, 64: 1108)
MAXNREG_CARRY = 96


@triton.jit
def _corner(base, ch_off, yy, xx, sh, sw, H, W, m2):
    valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
    ptr = base + ch_off[None, :] + (yy * sh + xx * sw)[:, None]
    return tl.load(ptr, mask=m2 & valid[:, None], other=0.0).to(tl.float32)


@triton.jit
def _sample(base, ch_off, y, x, sh, sw, H, W, m2):
    """Bilinear sample [BLOCK, DP] at (y, x) [BLOCK] with zero padding, and its four corners."""
    y0f = tl.floor(y)
    x0f = tl.floor(x)
    wy1 = y - y0f
    wx1 = x - x0f
    wy0 = 1.0 - wy1
    wx0 = 1.0 - wx1
    y0 = y0f.to(tl.int32)
    x0 = x0f.to(tl.int32)
    inside = (y > -1.0) & (y < H) & (x > -1.0) & (x < W)  # the CUDA op's whole-sample test
    m = m2 & inside[:, None]
    v00 = _corner(base, ch_off, y0, x0, sh, sw, H, W, m)
    v01 = _corner(base, ch_off, y0, x0 + 1, sh, sw, H, W, m)
    v10 = _corner(base, ch_off, y0 + 1, x0, sh, sw, H, W, m)
    v11 = _corner(base, ch_off, y0 + 1, x0 + 1, sh, sw, H, W, m)
    val = (wy0 * wx0)[:, None] * v00 + (wy0 * wx1)[:, None] * v01
    val += (wy1 * wx0)[:, None] * v10 + (wy1 * wx1)[:, None] * v11
    return val, v00, v01, v10, v11, wy0, wy1, wx0, wx1, y0, x0, inside


@triton.jit
def _scatter(base, ch_off, y0, x0, wy0, wy1, wx0, wx1, inside, g, sh, sw, H, W, m2):
    """Adjoint of the bilinear sample: adds ``g`` [BLOCK, DP] to the four corners."""
    m = m2 & inside[:, None]
    for dy in tl.static_range(2):
        for dx in tl.static_range(2):
            yy = y0 + dy
            xx = x0 + dx
            wy = wy1 if dy == 1 else wy0
            wx = wx1 if dx == 1 else wx0
            valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            ptr = base + ch_off[None, :] + (yy * sh + xx * sw)[:, None]
            tl.atomic_add(ptr, g * (wy * wx)[:, None], mask=m & valid[:, None], sem="relaxed")


@triton.jit
def _shfl_up_f32(x, LPP: tl.constexpr):
    """The value of the lane LPP below (the previous pixel's, see _scatter_merged); own value at the
    bottom of the warp."""
    if LPP == 8:
        return tl.inline_asm_elementwise(
            "shfl.sync.up.b32 $0, $1, 8, 0, -1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
        )
    else:
        return tl.inline_asm_elementwise(
            "shfl.sync.up.b32 $0, $1, 4, 0, -1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
        )


@triton.jit
def _shfl_up_i32(x, LPP: tl.constexpr):
    if LPP == 8:
        return tl.inline_asm_elementwise(
            "shfl.sync.up.b32 $0, $1, 8, 0, -1;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1
        )
    else:
        return tl.inline_asm_elementwise(
            "shfl.sync.up.b32 $0, $1, 4, 0, -1;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1
        )


@triton.jit
def _shfl_down_i32(x, LPP: tl.constexpr):
    if LPP == 8:
        return tl.inline_asm_elementwise(
            "shfl.sync.down.b32 $0, $1, 8, 31, -1;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1
        )
    else:
        return tl.inline_asm_elementwise(
            "shfl.sync.down.b32 $0, $1, 4, 31, -1;", "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1
        )


@triton.jit
def _scatter_merged(
    base, ch_off, y0, x0, wy0, wy1, wx0, wx1, inside, g, sh, sw, H, W, m2, ok,
    BLOCK: tl.constexpr, DP: tl.constexpr, LPP: tl.constexpr,
):  # fmt: skip
    """_scatter, with the right corners of pixel p added to the left corners of pixel p + 1 (and not
    reduced themselves) when they are the same two locations. Layout contract (checked by the host
    for the configuration it launches, see _bwd_lpp): a [BLOCK, DP] tile is spread as LPP lanes per
    pixel, 32 / LPP consecutive pixels per warp, so the previous pixel's value is LPP lanes down.
    ``ok`` [BLOCK]: the sample is inside and the pixel exists."""
    PPW: tl.constexpr = 32 // LPP
    pw = (tl.arange(0, BLOCK) % PPW)[:, None]
    zero = tl.zeros([BLOCK, DP], tl.int32)
    code = tl.where(ok, y0 * 65536 + x0, -1073741824)[:, None] + zero
    match = (_shfl_up_i32(code, LPP) + 1 == code) & (pw != 0)  # implies ok here and at p - 1
    keep_right = (_shfl_down_i32(match.to(tl.int32), LPP) == 0) | (pw == PPW - 1)
    c01 = g * (wy0 * wx1)[:, None]
    c11 = g * (wy1 * wx1)[:, None]
    c00 = g * (wy0 * wx0)[:, None] + tl.where(match, _shfl_up_f32(c01, LPP), 0.0)
    c10 = g * (wy1 * wx0)[:, None] + tl.where(match, _shfl_up_f32(c11, LPP), 0.0)
    m = m2 & inside[:, None]
    for dy in tl.static_range(2):
        for dx in tl.static_range(2):
            yy = y0 + dy
            xx = x0 + dx
            valid = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            ptr = base + ch_off[None, :] + (yy * sh + xx * sw)[:, None]
            if dx == 0:
                val = c10 if dy == 1 else c00
                tl.atomic_add(ptr, val, mask=m & valid[:, None], sem="relaxed")
            else:
                val = c11 if dy == 1 else c01
                tl.atomic_add(ptr, val, mask=m & valid[:, None] & keep_right, sem="relaxed")


@triton.jit
def _fwd_kernel(
    q_ptr, kv_ptr, off_ptr, out_ptr, lse_ptr,
    sq_n, sq_c, sq_h, sq_w,
    skv_b, skv_t, skv_c, skv_h, skv_w,
    so_n, so_c, so_h, so_w,
    H, W, scale,
    C: tl.constexpr, CLIP: tl.constexpr, G: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    HEADS: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, PER_GROUP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    n = tl.program_id(0)
    hd = tl.program_id(1)
    pix = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    hw = H * W
    pmask = pix < hw
    py = pix // W
    px = pix % W
    ch = tl.arange(0, DP)
    m2 = pmask[:, None] & (ch < D)[None, :]
    n64 = n.to(tl.int64)
    q = tl.load(
        q_ptr + n64 * sq_n + ((hd * D + ch) * sq_c)[None, :] + (py * sq_h + px * sq_w)[:, None],
        mask=m2,
        other=0.0,
    ).to(tl.float32)
    q = q * scale
    kch = (hd * D + ch) * skv_c
    vch = (C + hd * D + ch) * skv_c
    gk = (hd * D) // PER_GROUP
    gv = (C + hd * D) // PER_GROUP
    yb = py.to(tl.float32) - (KH // 2)
    xb = px.to(tl.float32) - (KW // 2)
    off = off_ptr + n64 * so_n + py * so_h + px * so_w
    m_i = tl.full([BLOCK], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK], tl.float32)
    acc = tl.zeros([BLOCK, DP], tl.float32)
    for t in tl.static_range(CLIP):
        frame = (n + t) % CLIP
        kv = kv_ptr + (n // CLIP).to(tl.int64) * skv_b + frame.to(tl.int64) * skv_t
        for k in tl.range(KH * KW):  # not unrolled: unrolling 9 taps × clip made compiles take minutes
            ck = ((t * G + gk) * KH * KW + k) * 2
            cv = ((t * G + gv) * KH * KW + k) * 2
            ky = yb + (k // KW) + tl.load(off + ck * so_c, mask=pmask, other=0.0).to(tl.float32)
            kx = xb + (k % KW) + tl.load(off + (ck + 1) * so_c, mask=pmask, other=0.0).to(tl.float32)
            vy = yb + (k // KW) + tl.load(off + cv * so_c, mask=pmask, other=0.0).to(tl.float32)
            vx = xb + (k % KW) + tl.load(off + (cv + 1) * so_c, mask=pmask, other=0.0).to(tl.float32)
            ks = _sample(kv, kch, ky, kx, skv_h, skv_w, H, W, m2)[0]
            vs = _sample(kv, vch, vy, vx, skv_h, skv_w, H, W, m2)[0]
            logit = tl.sum(q * ks, axis=1)
            m_new = tl.maximum(m_i, logit)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(logit - m_new)
            l_i = l_i * alpha + p
            acc = acc * alpha[:, None] + p[:, None] * vs
            m_i = m_new
    out = acc / l_i[:, None]
    tl.store(out_ptr + n64 * (C * hw) + ((hd * D + ch) * hw)[None, :] + pix[:, None], out, mask=m2)
    tl.store(lse_ptr + (n64 * HEADS + hd) * hw + pix, m_i + tl.log(l_i), mask=pmask)


@triton.jit
def _bwd_kernel(
    q_ptr, kv_ptr, off_ptr, out_ptr, lse_ptr, gout_ptr, gq_ptr, gkv_ptr, goff_ptr,
    sq_n, sq_c, sq_h, sq_w,
    skv_b, skv_t, skv_c, skv_h, skv_w,
    so_n, so_c, so_h, so_w,
    sg_n, sg_c, sg_h, sg_w,
    sgkv_b, sgkv_t, sgkv_c, sgkv_h, sgkv_w,
    sgo_n, sgo_c, sgo_h, sgo_w,
    H, W, scale,
    C: tl.constexpr, CLIP: tl.constexpr, G: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    HEADS: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, PER_GROUP: tl.constexpr, BLOCK: tl.constexpr,
    OWN_GROUP: tl.constexpr, TP: tl.constexpr, MERGE: tl.constexpr, LPP: tl.constexpr,
):  # fmt: skip
    """OWN_GROUP (every deformable group holds exactly one head's keys or values): each offset
    gradient has one contribution, so a frame's KH·KW (dy, dx) pairs of a group are collected in a
    [BLOCK, TP] tile and stored once per pixel (contiguous for channels-last offsets) instead of one
    scattered atomic add per value; GOFF need not be zeroed."""
    n = tl.program_id(0)
    hd = tl.program_id(1)
    pix = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    hw = H * W
    pmask = pix < hw
    py = pix // W
    px = pix % W
    ch = tl.arange(0, DP)
    col = tl.arange(0, TP)
    m2 = pmask[:, None] & (ch < D)[None, :]
    n64 = n.to(tl.int64)
    pq = (py * sq_h + px * sq_w)[:, None]
    q = tl.load(q_ptr + n64 * sq_n + ((hd * D + ch) * sq_c)[None, :] + pq, mask=m2, other=0.0).to(tl.float32)
    q = q * scale
    gout = tl.load(
        gout_ptr + n64 * sg_n + ((hd * D + ch) * sg_c)[None, :] + (py * sg_h + px * sg_w)[:, None],
        mask=m2,
        other=0.0,
    ).to(tl.float32)
    out = tl.load(out_ptr + n64 * (C * hw) + ((hd * D + ch) * hw)[None, :] + pix[:, None], mask=m2, other=0.0)
    lse = tl.load(lse_ptr + (n64 * HEADS + hd) * hw + pix, mask=pmask, other=0.0)
    delta = tl.sum(gout * out, axis=1)
    kch = (hd * D + ch) * skv_c
    vch = (C + hd * D + ch) * skv_c
    gkch = (hd * D + ch) * sgkv_c
    gvch = (C + hd * D + ch) * sgkv_c
    gk = (hd * D) // PER_GROUP
    gv = (C + hd * D) // PER_GROUP
    yb = py.to(tl.float32) - (KH // 2)
    xb = px.to(tl.float32) - (KW // 2)
    off = off_ptr + n64 * so_n + py * so_h + px * so_w
    goff = goff_ptr + n64 * sgo_n + py * sgo_h + px * sgo_w
    dq = tl.zeros([BLOCK, DP], tl.float32)
    for t in tl.static_range(CLIP):
        frame = (n + t) % CLIP
        kv = kv_ptr + (n // CLIP).to(tl.int64) * skv_b + frame.to(tl.int64) * skv_t
        gkv = gkv_ptr + (n // CLIP).to(tl.int64) * sgkv_b + frame.to(tl.int64) * sgkv_t
        tile_k = tl.zeros([BLOCK, TP], tl.float32)
        tile_v = tl.zeros([BLOCK, TP], tl.float32)
        for k in tl.range(KH * KW):  # not unrolled: unrolling 9 taps × clip made compiles take minutes
            ck = ((t * G + gk) * KH * KW + k) * 2
            cv = ((t * G + gv) * KH * KW + k) * 2
            ky = yb + (k // KW) + tl.load(off + ck * so_c, mask=pmask, other=0.0).to(tl.float32)
            kx = xb + (k % KW) + tl.load(off + (ck + 1) * so_c, mask=pmask, other=0.0).to(tl.float32)
            vy = yb + (k // KW) + tl.load(off + cv * so_c, mask=pmask, other=0.0).to(tl.float32)
            vx = xb + (k % KW) + tl.load(off + (cv + 1) * so_c, mask=pmask, other=0.0).to(tl.float32)
            # one sample's corners alive at a time (register pressure): key → logit, value → dl and
            # the value scatter, then the key corners again (cached) for the key scatter
            ks = _sample(kv, kch, ky, kx, skv_h, skv_w, H, W, m2)[0]
            p = tl.exp(tl.sum(q * ks, axis=1) - lse)
            vs, v00, v01, v10, v11, vwy0, vwy1, vwx0, vwx1, vy0, vx0, vin = _sample(
                kv, vch, vy, vx, skv_h, skv_w, H, W, m2
            )
            dl = p * (tl.sum(gout * vs, axis=1) - delta)
            dq += dl[:, None] * ks
            g_v = p[:, None] * gout  # d loss / d value sample
            if MERGE:
                _scatter_merged(
                    gkv, gvch, vy0, vx0, vwy0, vwy1, vwx0, vwx1, vin, g_v, sgkv_h, sgkv_w, H, W, m2,
                    vin & pmask, BLOCK, DP, LPP,
                )  # fmt: skip
            else:
                _scatter(gkv, gvch, vy0, vx0, vwy0, vwy1, vwx0, vwx1, vin, g_v, sgkv_h, sgkv_w, H, W, m2)
            # position gradients (zero outside the sampling range, as the CUDA op)
            vdy = tl.sum(g_v * (vwx0[:, None] * (v10 - v00) + vwx1[:, None] * (v11 - v01)), axis=1)
            vdx = tl.sum(g_v * (vwy0[:, None] * (v01 - v00) + vwy1[:, None] * (v11 - v10)), axis=1)
            if OWN_GROUP:
                tile_v = tl.where(col[None, :] == 2 * k, tl.where(vin, vdy, 0.0)[:, None], tile_v)
                tile_v = tl.where(col[None, :] == 2 * k + 1, tl.where(vin, vdx, 0.0)[:, None], tile_v)
            else:
                tl.atomic_add(goff + cv * sgo_c, tl.where(vin, vdy, 0.0), mask=pmask, sem="relaxed")
                tl.atomic_add(goff + (cv + 1) * sgo_c, tl.where(vin, vdx, 0.0), mask=pmask, sem="relaxed")
            _, k00, k01, k10, k11, kwy0, kwy1, kwx0, kwx1, ky0, kx0, kin = _sample(
                kv, kch, ky, kx, skv_h, skv_w, H, W, m2
            )
            g_k = dl[:, None] * q  # d loss / d key sample
            if MERGE:
                _scatter_merged(
                    gkv, gkch, ky0, kx0, kwy0, kwy1, kwx0, kwx1, kin, g_k, sgkv_h, sgkv_w, H, W, m2,
                    kin & pmask, BLOCK, DP, LPP,
                )  # fmt: skip
            else:
                _scatter(gkv, gkch, ky0, kx0, kwy0, kwy1, kwx0, kwx1, kin, g_k, sgkv_h, sgkv_w, H, W, m2)
            kdy = tl.sum(g_k * (kwx0[:, None] * (k10 - k00) + kwx1[:, None] * (k11 - k01)), axis=1)
            kdx = tl.sum(g_k * (kwy0[:, None] * (k01 - k00) + kwy1[:, None] * (k11 - k10)), axis=1)
            if OWN_GROUP:
                tile_k = tl.where(col[None, :] == 2 * k, tl.where(kin, kdy, 0.0)[:, None], tile_k)
                tile_k = tl.where(col[None, :] == 2 * k + 1, tl.where(kin, kdx, 0.0)[:, None], tile_k)
            else:
                tl.atomic_add(goff + ck * sgo_c, tl.where(kin, kdy, 0.0), mask=pmask, sem="relaxed")
                tl.atomic_add(goff + (ck + 1) * sgo_c, tl.where(kin, kdx, 0.0), mask=pmask, sem="relaxed")
        if OWN_GROUP:  # channels ((t·G + g)·KH·KW + k)·2 + (0: dy, 1: dx), k = col // 2
            tm = pmask[:, None] & (col < 2 * KH * KW)[None, :]
            base_k = (t * G + gk) * KH * KW * 2
            base_v = (t * G + gv) * KH * KW * 2
            tl.store(goff[:, None] + ((base_k + col) * sgo_c)[None, :], tile_k, mask=tm)
            tl.store(goff[:, None] + ((base_v + col) * sgo_c)[None, :], tile_v, mask=tm)
    # in q's dtype: the same round-to-nearest-even as the .to() of an FP32 buffer, without the buffer
    gq_val = (dq * scale).to(gq_ptr.dtype.element_ty)
    tl.store(gq_ptr + n64 * (C * hw) + ((hd * D + ch) * hw)[None, :] + pix[:, None], gq_val, mask=m2)


@triton.jit
def _corners(base, ch_off, y, x, sh, sw, H, W, m2):
    """The four corners [BLOCK, DP] (zero padding, zero for samples outside the sampling range) of a
    bilinear sample at (y, x), its weights, its integer origin and whether it is inside."""
    y0f = tl.floor(y)
    x0f = tl.floor(x)
    wy1 = y - y0f
    wx1 = x - x0f
    wy0 = 1.0 - wy1
    wx0 = 1.0 - wx1
    y0 = y0f.to(tl.int32)
    x0 = x0f.to(tl.int32)
    inside = (y > -1.0) & (y < H) & (x > -1.0) & (x < W)  # the CUDA op's whole-sample test
    m = m2 & inside[:, None]
    c00 = _corner(base, ch_off, y0, x0, sh, sw, H, W, m)
    c01 = _corner(base, ch_off, y0, x0 + 1, sh, sw, H, W, m)
    c10 = _corner(base, ch_off, y0 + 1, x0, sh, sw, H, W, m)
    c11 = _corner(base, ch_off, y0 + 1, x0 + 1, sh, sw, H, W, m)
    return c00, c01, c10, c11, wy0, wy1, wx0, wx1, y0, x0, inside


@triton.jit
def _flush(base, ch_off, cy, cx, c00, c01, c10, c11, f00, f01, f10, f11, vec, sh, sw, H, W, m2):
    """Adds c_ab · vec at (cy + a, cx + b) for the corners whose flag f_ab is set (inside the image)."""
    for a in tl.static_range(2):
        for b in tl.static_range(2):
            if a == 0:
                c = c01 if b == 1 else c00
                f = f01 if b == 1 else f00
            else:
                c = c11 if b == 1 else c10
                f = f11 if b == 1 else f10
            yy = cy + a
            xx = cx + b
            ok = f & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            ptr = base + ch_off[None, :] + (yy * sh + xx * sw)[:, None]
            tl.atomic_add(ptr, c[:, None] * vec, mask=m2 & ok[:, None], sem="relaxed")


@triton.jit
def _pick(c00, c01, c10, c11, r, s):
    return tl.where(r == 0, tl.where(s == 0, c00, c01), tl.where(s == 0, c10, c11))


@triton.jit
def _carry(
    base, ch_off, vec, cy, cx, cok, c00, c01, c10, c11, ny, nx, nok, o00, o01, o10, o11, sh, sw, H, W, m2,
):  # fmt: skip
    """One tap of the carried scatter of one sample type of a pixel. Its contributions to the four
    corners of a sample are rank one, scalar_ab · vec (vec: the pixel's dO for values, its scaled q
    for keys, the same for every tap), so the scalars of the last footprint (origin cy, cx) are
    carried from tap to tap: where the new footprint (ny, nx; nok: the sample is inside) covers a
    carried corner, the corner's scalar moves into the new one; the other carried corners are added
    to the gradient now. A sample outside the sampling range adds nothing and keeps the carry."""
    both = cok & nok
    ey = ny - cy
    ex = nx - cx
    r0 = (ey <= 0) & (ey >= -1)  # carried row 0 is a row of the new footprint
    r1 = (ey >= 0) & (ey <= 1)
    s0 = (ex <= 0) & (ex >= -1)
    s1 = (ex >= 0) & (ex <= 1)
    _flush(
        base, ch_off, cy, cx, c00, c01, c10, c11,
        both & ~(r0 & s0), both & ~(r0 & s1), both & ~(r1 & s0), both & ~(r1 & s1), vec, sh, sw, H, W, m2,
    )  # fmt: skip
    # new corner (a, b) is carried corner (a + ey, b + ex)
    n00 = o00 + tl.where(both & r1 & s1, _pick(c00, c01, c10, c11, ey, ex), 0.0)
    n01 = o01 + tl.where(both & r1 & s0, _pick(c00, c01, c10, c11, ey, ex + 1), 0.0)
    n10 = o10 + tl.where(both & r0 & s1, _pick(c00, c01, c10, c11, ey + 1, ex), 0.0)
    n11 = o11 + tl.where(both & r0 & s0, _pick(c00, c01, c10, c11, ey + 1, ex + 1), 0.0)
    return (
        tl.where(nok, ny, cy), tl.where(nok, nx, cx), cok | nok,
        tl.where(nok, n00, c00), tl.where(nok, n01, c01), tl.where(nok, n10, c10), tl.where(nok, n11, c11),
    )  # fmt: skip


@triton.jit
def _bwd_kernel_carry(
    q_ptr, kv_ptr, off_ptr, out_ptr, lse_ptr, gout_ptr, gq_ptr, gkv_ptr, goff_ptr,
    sq_n, sq_c, sq_h, sq_w,
    skv_b, skv_t, skv_c, skv_h, skv_w,
    so_n, so_c, so_h, so_w,
    sg_n, sg_c, sg_h, sg_w,
    sgkv_b, sgkv_t, sgkv_c, sgkv_h, sgkv_w,
    sgo_n, sgo_c, sgo_h, sgo_w,
    H, W, scale,
    C: tl.constexpr, CLIP: tl.constexpr, G: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
    HEADS: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, PER_GROUP: tl.constexpr, BLOCK: tl.constexpr,
    TP: tl.constexpr,
):  # fmt: skip
    """_bwd_kernel (OWN_GROUP) with the scatter carried across taps (_carry) in serpentine tap order
    (consecutive taps are neighbours in the window, so their footprints mostly overlap), and the four
    corner dot products q·k_c and dO·v_c giving the logit, dl and the offset gradients as scalar
    combinations (no second key sampling). The taps are unrolled (constant tap offsets), the clip's
    frames a loop. Only FP32 summation orders differ from _bwd_kernel."""
    n = tl.program_id(0)
    hd = tl.program_id(1)
    pix = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    hw = H * W
    pmask = pix < hw
    py = pix // W
    px = pix % W
    ch = tl.arange(0, DP)
    col = tl.arange(0, TP)
    m2 = pmask[:, None] & (ch < D)[None, :]
    n64 = n.to(tl.int64)
    pq = (py * sq_h + px * sq_w)[:, None]
    q = tl.load(q_ptr + n64 * sq_n + ((hd * D + ch) * sq_c)[None, :] + pq, mask=m2, other=0.0).to(tl.float32)
    q = q * scale
    gout = tl.load(
        gout_ptr + n64 * sg_n + ((hd * D + ch) * sg_c)[None, :] + (py * sg_h + px * sg_w)[:, None],
        mask=m2,
        other=0.0,
    ).to(tl.float32)
    out = tl.load(out_ptr + n64 * (C * hw) + ((hd * D + ch) * hw)[None, :] + pix[:, None], mask=m2, other=0.0)
    lse = tl.load(lse_ptr + (n64 * HEADS + hd) * hw + pix, mask=pmask, other=0.0)
    delta = tl.sum(gout * out, axis=1)
    kch = (hd * D + ch) * skv_c
    vch = (C + hd * D + ch) * skv_c
    gkch = (hd * D + ch) * sgkv_c
    gvch = (C + hd * D + ch) * sgkv_c
    gk = (hd * D) // PER_GROUP
    gv = (C + hd * D) // PER_GROUP
    yb = py.to(tl.float32) - (KH // 2)
    xb = px.to(tl.float32) - (KW // 2)
    off = off_ptr + n64 * so_n + py * so_h + px * so_w
    goff = goff_ptr + n64 * sgo_n + py * sgo_h + px * sgo_w
    dq = tl.zeros([BLOCK, DP], tl.float32)
    zi = tl.zeros([BLOCK], tl.int32)
    zf = tl.zeros([BLOCK], tl.float32)
    zb = pix < 0
    for t in tl.static_range(CLIP):
        frame = (n + t) % CLIP
        kv = kv_ptr + (n // CLIP).to(tl.int64) * skv_b + frame.to(tl.int64) * skv_t
        gkv = gkv_ptr + (n // CLIP).to(tl.int64) * sgkv_b + frame.to(tl.int64) * sgkv_t
        tile_k = tl.zeros([BLOCK, TP], tl.float32)
        tile_v = tl.zeros([BLOCK, TP], tl.float32)
        # carries of the key and value samples: origin, any sample yet, corner scalars
        kcy, kcx, kcok = zi, zi, zb
        vcy, vcx, vcok = zi, zi, zb
        k00, k01, k10, k11 = zf, zf, zf, zf
        v00, v01, v10, v11 = zf, zf, zf, zf
        for i in tl.range(KH * KW):  # not unrolled: 6x slower unrolled, and compiles take minutes
            row = i // KW
            c_ = i % KW
            k = row * KW + c_ + (row % 2) * (KW - 1 - 2 * c_)  # serpentine order
            ck = ((t * G + gk) * KH * KW + k) * 2
            cv = ((t * G + gv) * KH * KW + k) * 2
            ky = yb + (k // KW) + tl.load(off + ck * so_c, mask=pmask, other=0.0).to(tl.float32)
            kx = xb + (k % KW) + tl.load(off + (ck + 1) * so_c, mask=pmask, other=0.0).to(tl.float32)
            vy = yb + (k // KW) + tl.load(off + cv * so_c, mask=pmask, other=0.0).to(tl.float32)
            vx = xb + (k % KW) + tl.load(off + (cv + 1) * so_c, mask=pmask, other=0.0).to(tl.float32)
            a00, a01, a10, a11, kwy0, kwy1, kwx0, kwx1, ky0, kx0, kin = _corners(
                kv, kch, ky, kx, skv_h, skv_w, H, W, m2
            )
            ks = (kwy0 * kwx0)[:, None] * a00 + (kwy0 * kwx1)[:, None] * a01
            ks += (kwy1 * kwx0)[:, None] * a10 + (kwy1 * kwx1)[:, None] * a11
            e00 = tl.sum(q * a00, axis=1)
            e01 = tl.sum(q * a01, axis=1)
            e10 = tl.sum(q * a10, axis=1)
            e11 = tl.sum(q * a11, axis=1)
            logit = kwy0 * (kwx0 * e00 + kwx1 * e01) + kwy1 * (kwx0 * e10 + kwx1 * e11)
            p = tl.exp(logit - lse)
            b00, b01, b10, b11, vwy0, vwy1, vwx0, vwx1, vy0, vx0, vin = _corners(
                kv, vch, vy, vx, skv_h, skv_w, H, W, m2
            )
            d00 = tl.sum(gout * b00, axis=1)
            d01 = tl.sum(gout * b01, axis=1)
            d10 = tl.sum(gout * b10, axis=1)
            d11 = tl.sum(gout * b11, axis=1)
            gvs = vwy0 * (vwx0 * d00 + vwx1 * d01) + vwy1 * (vwx0 * d10 + vwx1 * d11)
            dl = p * (gvs - delta)
            dq += dl[:, None] * ks
            # offset gradients (zero outside the sampling range, as the CUDA op)
            vdy = p * (vwx0 * (d10 - d00) + vwx1 * (d11 - d01))
            vdx = p * (vwy0 * (d01 - d00) + vwy1 * (d11 - d10))
            kdy = dl * (kwx0 * (e10 - e00) + kwx1 * (e11 - e01))
            kdx = dl * (kwy0 * (e01 - e00) + kwy1 * (e11 - e10))
            tile_v = tl.where(col[None, :] == 2 * k, tl.where(vin, vdy, 0.0)[:, None], tile_v)
            tile_v = tl.where(col[None, :] == 2 * k + 1, tl.where(vin, vdx, 0.0)[:, None], tile_v)
            tile_k = tl.where(col[None, :] == 2 * k, tl.where(kin, kdy, 0.0)[:, None], tile_k)
            tile_k = tl.where(col[None, :] == 2 * k + 1, tl.where(kin, kdx, 0.0)[:, None], tile_k)
            # the value / key gradients: p · w_ab · dO and dl · w_ab · q at the corners, carried
            vcy, vcx, vcok, v00, v01, v10, v11 = _carry(
                gkv, gvch, gout, vcy, vcx, vcok, v00, v01, v10, v11, vy0, vx0, vin & pmask,
                p * vwy0 * vwx0, p * vwy0 * vwx1, p * vwy1 * vwx0, p * vwy1 * vwx1, sgkv_h, sgkv_w, H, W, m2,
            )  # fmt: skip
            kcy, kcx, kcok, k00, k01, k10, k11 = _carry(
                gkv, gkch, q, kcy, kcx, kcok, k00, k01, k10, k11, ky0, kx0, kin & pmask,
                dl * kwy0 * kwx0, dl * kwy0 * kwx1, dl * kwy1 * kwx0, dl * kwy1 * kwx1, sgkv_h, sgkv_w, H, W, m2,
            )  # fmt: skip
        # the last carried corners
        _flush(gkv, gvch, vcy, vcx, v00, v01, v10, v11, vcok, vcok, vcok, vcok, gout, sgkv_h, sgkv_w, H, W, m2)  # fmt: skip
        _flush(gkv, gkch, kcy, kcx, k00, k01, k10, k11, kcok, kcok, kcok, kcok, q, sgkv_h, sgkv_w, H, W, m2)  # fmt: skip
        tm = pmask[:, None] & (col < 2 * KH * KW)[None, :]
        base_k = (t * G + gk) * KH * KW * 2
        base_v = (t * G + gv) * KH * KW * 2
        tl.store(goff[:, None] + ((base_k + col) * sgo_c)[None, :], tile_k, mask=tm)
        tl.store(goff[:, None] + ((base_v + col) * sgo_c)[None, :], tile_v, mask=tm)
    gq_val = (dq * scale).to(gq_ptr.dtype.element_ty)
    tl.store(gq_ptr + n64 * (C * hw) + ((hd * D + ch) * hw)[None, :] + pix[:, None], gq_val, mask=m2)


def supported(channels: int, heads: int, groups: int) -> bool:
    """Every head's key and value channels inside one deformable group each."""
    per_group = 2 * channels // groups
    return channels % heads == 0 and (2 * channels) % groups == 0 and per_group % (channels // heads) == 0


def _meta(q: torch.Tensor, kernel_h: int, kernel_w: int, heads: int, groups: int, clip: int) -> dict:
    channels = q.shape[2]
    d = channels // heads
    return {
        "C": channels,
        "CLIP": clip,
        "G": groups,
        "KH": kernel_h,
        "KW": kernel_w,
        "HEADS": heads,
        "D": d,
        "DP": triton.next_power_of_2(d),
        "PER_GROUP": 2 * channels // groups,
        "BLOCK": BLOCK,
    }


def _strides(t: torch.Tensor, dims: tuple[int, ...]) -> list[int]:
    return [t.stride(i) for i in dims]


@torch.library.custom_op("wangp_obssplat::rvrt_deform_attn_triton", mutates_args=())
def _deform_attn_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    kernel_h: int,
    kernel_w: int,
    heads: int,
    groups: int,
    clip: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, _, channels, height, width = q.shape
    out = torch.empty(n, 1, channels, height, width, device=q.device, dtype=torch.float32)
    lse = torch.empty(n, heads, height * width, device=q.device, dtype=torch.float32)
    meta = _meta(q, kernel_h, kernel_w, heads, groups, clip)
    grid = (n, heads, triton.cdiv(height * width, BLOCK))
    interpreted = os.environ.get("TRITON_INTERPRET") == "1"  # no register caps there
    regs = {"maxnreg": MAXNREG_FWD} if MAXNREG_FWD and not interpreted else {}
    _fwd_kernel[grid](
        q, kv, offset, out, lse,
        *_strides(q, (0, 2, 3, 4)), *_strides(kv, (0, 1, 2, 3, 4)), *_strides(offset, (0, 1, 2, 3)),
        height, width, (channels // heads) ** -0.5, **meta, num_warps=WARPS_FWD, **regs,
    )  # fmt: skip
    return out, lse


@_deform_attn_fwd.register_fake
def _(q, kv, offset, kernel_h, kernel_w, heads, groups, clip):
    n, _, channels, height, width = q.shape
    out = q.new_empty((n, 1, channels, height, width), dtype=torch.float32)
    return out, q.new_empty((n, heads, height * width), dtype=torch.float32)


def _bwd_lpp(dp: int, block: int, warps: int) -> int | None:
    """Lanes per pixel of the backward's [BLOCK, DP] FP32 tiles, for the configuration whose layout
    was read off the compiled kernel (TTGIR #blocked: sizePerThread [1, 4], threadsPerWarp [4, 8],
    warpsPerCTA [4, 1]); None for any other, which then reduces every corner separately. Each
    compiled kernel is checked again before it runs (_merge_layout_ok)."""
    return 8 if (dp, block, warps) == (32, 16, 4) else None


_MERGE_LAYOUT_OK: dict = {}
LAST_BWD_MERGED = [False]  # whether the last backward launch merged corners (tests)


def _merge_layout_ok(kernel, lpp: int, warps: int) -> bool:
    """The warp shuffles of _scatter_merged assume LPP lanes per pixel row, consecutive pixels in a
    warp: read the layout of every inline-asm (shuffle) result off the compiled kernel's TTGIR (once
    per compiled specialisation). Triton picks layouts from the strides it specialises on (channels-
    last FP32 / BF16 inputs, as in the model, give the expected one; channel-first test inputs do not),
    and a kernel laid out otherwise would compute wrong gradients, so it is not launched."""
    import re

    key = id(kernel)
    if key not in _MERGE_LAYOUT_OK:
        ttgir = kernel.asm["ttgir"]
        layouts = dict(re.findall(r"^(#\w+) = (#ttg\.blocked<\{.*\}>)", ttgir, flags=re.MULTILINE))
        used = re.findall(r"elementwise_inline_asm.*-> tensor<[^,]*, (#\w+)>", ttgir)
        want = f"threadsPerWarp = [{32 // lpp}, {lpp}], warpsPerCTA = [{warps}, 1], order = [1, 0]"
        _MERGE_LAYOUT_OK[key] = bool(used) and all(
            u in layouts and want in layouts[u] and "sizePerThread = [1, " in layouts[u] for u in used
        )
    return _MERGE_LAYOUT_OK[key]


@torch.library.custom_op("wangp_obssplat::rvrt_deform_attn_triton_backward", mutates_args=())
def _deform_attn_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    kernel_h: int,
    kernel_w: int,
    heads: int,
    groups: int,
    clip: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, _, channels, height, width = q.shape
    gq = torch.empty(n, 1, channels, height, width, device=q.device, dtype=q.dtype)
    gkv = torch.zeros_like(kv, dtype=torch.float32)  # keeps kv's layout (atomics along channels)
    own_group = OWN_GROUP_STORES and 2 * channels // groups == channels // heads  # one head per group
    goff = (torch.empty_like if own_group else torch.zeros_like)(offset, dtype=torch.float32)
    taps2 = 2 * kernel_h * kernel_w
    meta = _meta(q, kernel_h, kernel_w, heads, groups, clip) | {
        "BLOCK": BLOCK_BWD,
        "OWN_GROUP": own_group,
        "TP": triton.next_power_of_2(taps2),
    }
    interpreted = os.environ.get("TRITON_INTERPRET") == "1"  # no inline asm, no register caps there
    lpp = _bwd_lpp(meta["DP"], BLOCK_BWD, WARPS_BWD)
    meta["MERGE"] = MERGE_SCATTER and lpp is not None and not interpreted
    meta["LPP"] = lpp or 8
    maxnreg = MAXNREG_BWD if meta["MERGE"] else None
    grid = (n, heads, triton.cdiv(height * width, BLOCK_BWD))
    args = (
        q, kv, offset, out, lse, grad_out, gq, gkv, goff,
        *_strides(q, (0, 2, 3, 4)), *_strides(kv, (0, 1, 2, 3, 4)), *_strides(offset, (0, 1, 2, 3)),
        *_strides(grad_out, (0, 2, 3, 4)), *_strides(gkv, (0, 1, 2, 3, 4)), *_strides(goff, (0, 1, 2, 3)),
        height, width, (channels // heads) ** -0.5,
    )  # fmt: skip
    regs = {"maxnreg": maxnreg} if maxnreg else {}
    if meta["MERGE"]:  # compile only, and look at the layout before anything runs
        compiled = _bwd_kernel.warmup(*args, grid=grid, **meta, num_warps=WARPS_BWD, **regs)
        if not _merge_layout_ok(compiled, meta["LPP"], WARPS_BWD):
            meta["MERGE"], regs = False, {}
    if CARRY_SCATTER and own_group and not interpreted:
        carry_meta = {k: v for k, v in meta.items() if k not in ("MERGE", "LPP", "OWN_GROUP")}
        carry_regs = {"maxnreg": MAXNREG_CARRY} if MAXNREG_CARRY else {}
        LAST_BWD_MERGED[0] = "carry"
        _bwd_kernel_carry[grid](*args, **carry_meta, num_warps=WARPS_BWD, **carry_regs)
        return gq, gkv.to(kv.dtype), goff.to(offset.dtype)
    LAST_BWD_MERGED[0] = meta["MERGE"]
    _bwd_kernel[grid](*args, **meta, num_warps=WARPS_BWD, **regs)
    return gq, gkv.to(kv.dtype), goff.to(offset.dtype)


@_deform_attn_bwd.register_fake
def _(grad_out, q, kv, offset, out, lse, kernel_h, kernel_w, heads, groups, clip):
    gq = q.new_empty(q.shape)  # contiguous, as the real kernel writes it
    return gq, torch.empty_like(kv), torch.empty_like(offset)


def _setup_context(ctx, inputs, output):
    q, kv, offset, *args = inputs
    out, lse = output
    ctx.args = args
    ctx.save_for_backward(q, kv, offset, out, lse)
    ctx.mark_non_differentiable(lse)


def _backward(ctx, grad_out, _grad_lse):
    q, kv, offset, out, lse = ctx.saved_tensors
    gq, gkv, goff = _deform_attn_bwd(grad_out, q, kv, offset, out, lse, *ctx.args)
    return gq, gkv, goff, None, None, None, None, None


_deform_attn_fwd.register_autograd(_backward, setup_context=_setup_context)


def deform_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    kernel: tuple[int, int] = (3, 3),
    heads: int = 12,
    groups: int = 12,
    clip: int = 2,
) -> torch.Tensor:
    """``[N, 1, C, H, W]`` FP32 (shapes as ``deform_attn.deform_attn``); CUDA only."""
    if not supported(q.shape[2], heads, groups):
        raise ValueError(f"C = {q.shape[2]}, {heads} heads, {groups} groups: a head spans several groups")
    return _deform_attn_fwd(q, kv, offset, kernel[0], kernel[1], heads, groups, clip)[0]
