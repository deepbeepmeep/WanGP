# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Paired inference path for the two IART warps in guided deformable alignment.

A K/V projection is the sum of a source-feature projection and a four-row patch-position
projection. Keep both in FP32 until their addition, then round once just as in the original
linear. All target pixels and both source orderings share the same projected source image.
``GuidedDeformAttn.offset_inputs_reference`` uses the separate, unfactored PyTorch linears.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack_query(X, F1, F2, QIN, BASE, OUT, H, W, N, C: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    frame = tl.program_id(1).to(tl.int64)
    direction = tl.program_id(2)
    hw = H * W
    valid = i < hw
    src = frame * hw + i
    dst = (direction * N + frame) * hw + i
    flow = F1 if direction == 0 else F2
    fx = tl.load(flow + src * 2, valid, other=0.0).to(tl.float32)
    fy = tl.load(flow + src * 2 + 1, valid, other=0.0).to(tl.float32)
    px = i % W + fx
    py = i // W + fy
    packed = OUT + src * (3 * C + 4)
    tl.store(packed + 3 * C + direction * 2, fx, valid)
    tl.store(packed + 3 * C + direction * 2 + 1, fy, valid)
    bx = tl.floor(px)
    by = tl.floor(py)
    # Preserve the distinction between a patch wholly outside and one straddling the border.
    tl.store(BASE + dst * 2, tl.minimum(tl.maximum(bx, -1.0), W - 1).to(tl.int32), valid)
    tl.store(BASE + dst * 2 + 1, tl.minimum(tl.maximum(by, -1.0), H - 1).to(tl.int32), valid)
    c = tl.arange(0, C)
    out = QIN + dst[:, None] * (C + P)
    feat = tl.load(X + src[:, None] * C + c[None, :], valid[:, None], other=0.0)
    tl.store(out + c[None, :], feat, valid[:, None])
    if direction == 0:
        tl.store(packed[:, None] + c[None, :], feat, valid[:, None])
    p = tl.arange(0, P)
    frac = tl.where(p[None, :] < P // 2, (py - by)[:, None], (px - bx)[:, None])
    freq = libdevice.pow(10000.0, (p % (P // 2) // 2).to(tl.float32) * (4.0 / P))
    angle = tl.div_rn(frac * (2.0 * math.pi / (2.0 + 1e-6)), freq[None, :])
    pe = tl.where((p % 2 == 0)[None, :], libdevice.sin(angle), libdevice.cos(angle))
    tl.store(out + C + p[None, :], pe, valid[:, None])


@triton.jit
def _paired_queries(X, F1, F2, QW, QB, BASE, OUT, H, W, N, B: tl.constexpr):
    # Share the target-feature part of both query linears. Only the 32
    # positional inputs differ. Keep the common accumulator in FP32.
    i = tl.program_id(0) * B + tl.arange(0, B)
    frame = tl.program_id(1).to(tl.int64)
    hw = H * W
    valid = i < hw
    src = frame * hw + i
    packed = OUT + src * 400
    ch = tl.arange(0, 128)
    x = tl.load(X + src[:, None] * 128 + ch[None, :], valid[:, None], 0.0).to(tl.bfloat16)
    tl.store(packed[:, None] + ch[None, :], x, valid[:, None])
    wt = tl.load(QW + ch[:, None] * 160 + ch[None, :])
    proj = tl.dot(x, tl.trans(wt))
    p = tl.arange(0, 16)
    # The eight distinct FP32 divisors of sine_dim_t(16) are constants.
    freq = tl.full((16,), 1.0, tl.float32)
    for j in tl.static_range(1, 8):
        freq = tl.where(p % 8 == j, tl.constexpr(10000.0 ** (j / 8)), freq)
    tail = tl.full((B, 16), 0.0, tl.float32)
    we = tl.load(QW + ch[:, None] * 160 + (128 + tl.arange(0, 32))[None, :])
    bias = tl.load(QB + ch).to(tl.bfloat16).to(tl.float32)
    for direction in tl.static_range(2):
        flow = F1 if direction == 0 else F2
        dst = (direction * N + frame) * hw + i
        fx = tl.load(flow + src * 2, valid, 0.0)
        fy = tl.load(flow + src * 2 + 1, valid, 0.0)
        tail = tl.where(p[None, :] == direction * 2, fx[:, None], tail)
        tail = tl.where(p[None, :] == direction * 2 + 1, fy[:, None], tail)
        px = i % W + fx
        py = i // W + fy
        bx = tl.floor(px)
        by = tl.floor(py)
        tl.store(BASE + dst * 2, tl.minimum(tl.maximum(bx, -1.0), W - 1).to(tl.int32), valid)
        tl.store(BASE + dst * 2 + 1, tl.minimum(tl.maximum(by, -1.0), H - 1).to(tl.int32), valid)
        # One angle per sine/cosine pair, y frequencies before x.
        frac = tl.where(p[None, :] < 8, (py - by)[:, None], (px - bx)[:, None])
        angle = tl.div_rn(frac * (2.0 * math.pi / (2.0 + 1e-6)), freq[None, :])
        pe = tl.reshape(tl.join(libdevice.sin(angle), libdevice.cos(angle)), (B, 32))
        q = tl.dot(pe.to(tl.bfloat16), tl.trans(we), proj) + bias[None, :]
        # A query and its aligned output have the same owner (pixel, direction, head).
        tl.store(packed[:, None] + (1 + direction) * 128 + ch[None, :], q, valid[:, None])
    # Write the entire 32-byte sector containing the four flow values.
    tl.store(packed[:, None] + 384 + p[None, :], tail, valid[:, None])


@triton.jit
def _attend(
    Q,
    KV,
    POS,
    BASE,
    OUT,
    H,
    W,
    N,
    T: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    PITCH: tl.constexpr,
    START,
    FIRST_HEAD=0,
    SINGLE: tl.constexpr = False,
):
    # Both directions share the projected K/V of the current head group.
    heads: tl.constexpr = 1 if SINGLE else C // D
    width: tl.constexpr = heads * D
    g = tl.program_id(0)
    i = (g // (heads * 2)) * B + tl.arange(0, B)
    ch = (g % heads) * D + tl.arange(0, D)
    cols = ch + FIRST_HEAD * D
    direction = g // heads % 2
    local = tl.program_id(1).to(tl.int64)
    src = local + START
    frame = tl.where(direction == 0, src, src // T * T + T - 1 - src % T)
    bf = direction * N + frame
    hw = H * W
    dst = bf * hw + i
    mask = i < hw
    bx = tl.load(BASE + dst * 2, mask, other=0)
    by = tl.load(BASE + dst * 2 + 1, mask, other=0)
    tap = tl.arange(0, 4)
    ix = tl.minimum(tl.maximum(bx[:, None] + tap[None, :] % 2, 0), W - 1)
    iy = tl.minimum(tl.maximum(by[:, None] + tap[None, :] // 2, 0), H - 1)
    neighbor = ((local * H + iy) * W + ix) * (2 * width)
    kp = KV + neighbor[:, :, None] + ch[None, None, :]
    bp = POS + tap[:, None] * (2 * C) + FIRST_HEAD * (2 * D) + ch[None, :]
    k = (tl.load(kp, mask[:, None, None], other=0.0) + tl.load(bp)[None, :, :]).to(tl.bfloat16)
    v = (tl.load(kp + width, mask[:, None, None], other=0.0) + tl.load(bp + width)[None, :, :]).to(
        tl.bfloat16
    )
    packed = OUT + (frame * hw + i) * PITCH + (1 + direction) * C
    queries = packed if PITCH == 400 else Q + dst * C
    q = tl.load(queries[:, None] + cols[None, :], mask[:, None], other=0.0)
    # CUDA autocast: the elementwise products round to BF16, but sum and softmax run in FP32.
    products = (q.to(tl.float32)[:, None, :] * k.to(tl.float32)).to(tl.bfloat16)
    logits = tl.sum(products.to(tl.float32), 2) * (D**-0.5)
    probs = tl.exp(logits - tl.max(logits, 1)[:, None])
    probs = (probs / tl.sum(probs, 1)[:, None]).to(tl.bfloat16)
    products = (probs.to(tl.float32)[:, :, None] * v.to(tl.float32)).to(tl.bfloat16)
    result = tl.sum(products.to(tl.float32), 1)
    tl.store(packed[:, None] + cols[None, :], result, mask[:, None])


_HAS_MM_OUT_DTYPE: bool | None = None


def _mm_bf16_f32(a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """BF16 matmul accumulated and returned in FP32; compatible with PyTorch < 2.10 without ``out_dtype``."""
    global _HAS_MM_OUT_DTYPE
    if _HAS_MM_OUT_DTYPE is not False:
        try:
            res = torch.mm(a, b, out_dtype=torch.float32, out=out)
            _HAS_MM_OUT_DTYPE = True
            return res
        except TypeError:
            _HAS_MM_OUT_DTYPE = False
    return torch.mm(a.float(), b.float(), out=out)


@torch.library.custom_op("wangp_obssplat::iart_pair", mutates_args=(), device_types="cuda")
def iart_pair(
    y: torch.Tensor,
    x: torch.Tensor,
    f1: torch.Tensor,
    f2: torch.Tensor,
    pe: torch.Tensor,
    qw: torch.Tensor,
    qb: torch.Tensor,
    kw: torch.Tensor,
    kb: torch.Tensor,
    vw: torch.Tensor,
    vb: torch.Tensor,
    heads: int,
    aligned: bool = False,
) -> torch.Tensor:
    """BF16 offset-conv input: [target, aligned source, aligned reversed source, flow1, flow2]."""
    batch, t, h, w, c = y.shape
    if c != 128 or heads != 4 or pe.shape != (4, 32) or min(batch, t, h, w) == 0:
        raise ValueError("paired IART needs nonempty 128-channel clips, 4 heads and a [4, 32] patch code")
    if x.shape != y.shape or f1.shape != (*x.shape[:-1], 2) or f2.shape != f1.shape:
        raise ValueError("feature and flow grids must match")
    if any(a.device != y.device for a in (x, f1, f2, pe, qw, qb, kw, kb, vw, vb)):
        raise ValueError("paired IART inputs must be on the same CUDA device")
    if f1.dtype != torch.float32 or f2.dtype != torch.float32:
        raise TypeError("paired IART requires FP32 flows")
    n, p = batch * t, pe.shape[-1]
    if any(wt.shape != (c, c + p) for wt in (qw, kw, vw)) or any(b.shape != (c,) for b in (qb, kb, vb)):
        raise ValueError("IART projection dimensions must match the features and patch code")
    with torch.cuda.device(y.device), torch.autocast("cuda", enabled=False):
        base = torch.empty((2, n, h, w, 2), device=x.device, dtype=torch.int32)
        # On Ada and sm_120 each head can write two whole 32-byte sectors. The
        # offset projection reads the logical channels with this same pitch.
        pitch = 400 if aligned else 3 * c + 4
        out = y.new_empty((*y.shape[:-1], pitch), dtype=torch.bfloat16)
        if aligned:
            q = out
            _paired_queries[(triton.cdiv(h * w, 16), n)](
                x.contiguous(),
                f1.contiguous(),
                f2.contiguous(),
                qw.bfloat16().contiguous(),
                qb.contiguous(),
                base,
                out,
                h,
                w,
                n,
                16,
                num_warps=4,
            )
        else:
            qin = torch.empty((2, n, h, w, c + p), device=x.device, dtype=torch.bfloat16)
            _pack_query[(triton.cdiv(h * w, 16), n, 2)](
                x.contiguous(), f1.contiguous(), f2.contiguous(), qin, base, out, h, w, n, c, p, 16
            )
            q = F.linear(qin, qw.bfloat16(), qb.bfloat16())
            del qin
        step = n
        single = False
        if aligned:
            # Both directions read the same projected frame. Even when a
            # single frame exceeds L2, avoid holding the next frame's FP32 K/V.
            cache = getattr(torch.cuda.get_device_properties(y.device), "L2_cache_size", 0)
            frame_bytes = h * w * 2 * c * 4
            capacity = (cache * 5 // 8) // frame_bytes if cache else 0
            if cache and n * frame_bytes > cache:
                step = max(1, capacity)
            if torch.cuda.get_device_capability(y.device) in ((8, 0), (8, 9)):
                # Keep the BF16 source and one FP32 K/V head in L2, reserving
                # half of the cache for queries, flow indices and output stores.
                single = frame_bytes <= cache and n * frame_bytes > cache // 2
        if single:
            step = 1
            # Pack K and V adjacently per head from the outset, including
            # the patch code, so no transposition of the filter is needed.
            shape = (heads, c // heads)
            weight = torch.stack((kw.unflatten(0, shape), vw.unflatten(0, shape)), 1).flatten(0, 2)
            bias = torch.stack((kb.unflatten(0, shape), vb.unflatten(0, shape)), 1).flatten()
            weight = weight.bfloat16()
            bias = bias.bfloat16()
        else:
            weight = torch.cat((kw, vw)).bfloat16()
            bias = torch.cat((kb, vb)).bfloat16().float()
        pos = _mm_bf16_f32(pe.bfloat16(), weight[:, c:].T) + bias
        source = y.reshape(-1, c).bfloat16()
        group_heads = 1 if single else heads
        panel_width = 2 * group_heads * (c // heads)
        panels = weight[:, :c].split(panel_width)
        # In the head-local schedule every GEMM has the same shape. The
        # sampler consumes both directions before the next same-stream write.
        scratch = source.new_empty((h * w, panel_width), dtype=torch.float32) if single else None
        for start in range(0, n, step):
            end = min(n, start + step)
            group = source[start * h * w : end * h * w]
            for index, panel in enumerate(panels):
                kv = _mm_bf16_f32(group, panel.T, out=scratch)
                _attend[(2 * group_heads * triton.cdiv(h * w, 4), end - start)](
                    q,
                    kv,
                    pos,
                    base,
                    out,
                    h,
                    w,
                    n,
                    t,
                    c,
                    c // heads,
                    4,
                    pitch,
                    start,
                    index,
                    single,
                    num_warps=1,
                )
                del kv
        torch.autograd.graph.increment_version(out)
        return out[..., : 3 * c + 4]


@iart_pair.register_fake
def _(y, x, f1, f2, pe, qw, qb, kw, kb, vw, vb, heads, aligned=False):
    channels = 3 * y.shape[-1] + 4
    return y.new_empty((*y.shape[:-1], 400 if aligned else channels), dtype=torch.bfloat16)[..., :channels]
