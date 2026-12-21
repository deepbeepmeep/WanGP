# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""BF16 convolution operands and FP32 state for RAFT-large's two axial GRUs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from postprocessing.obssplat.core.models.flow.correlation import _sample, lookup_reference

# Motion encoder, horizontal GRU (z/r, q), vertical GRU (z/r, q), flow head.
_SHAPES = (
    (256, 324, 1, 1),
    (192, 256, 3, 3),
    (128, 2, 7, 7),
    (64, 128, 3, 3),
    (126, 256, 3, 3),
    (256, 384, 1, 5),
    (128, 384, 1, 5),
    (256, 384, 5, 1),
    (128, 384, 5, 1),
    (256, 128, 3, 3),
    (2, 256, 3, 3),
)


def parameters(block: torch.nn.Module) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Prepare call-local parameters. z and r see exactly the same input."""
    motion, gru, head = block.motion_encoder, block.recurrent_block, block.flow_head
    layers = [
        [m[0]] for m in (motion.convcorr1, motion.convcorr2, motion.convflow1, motion.convflow2, motion.conv)
    ]
    for g in (gru.convgru1, gru.convgru2):
        layers.extend(([g.convz, g.convr], [g.convq]))
    layers.extend(([head.conv1], [head.conv2]))

    def pack(vals):
        return (vals[0] if len(vals) == 1 else torch.cat(vals)).bfloat16()

    return (
        [pack([m.weight for m in row]).contiguous(memory_format=torch.channels_last) for row in layers],
        [pack([m.bias for m in row]).contiguous() for row in layers],
    )


@triton.jit
def _flow_patch(
    F, WT, B, Y, PIX: tl.constexpr, H: tl.constexpr, W: tl.constexpr, M: tl.constexpr, N: tl.constexpr
):
    p = tl.program_id(0) * M + tl.arange(0, M)
    o = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, 128)
    i = (p // W % H)[:, None] + (k // 14 - 3)[None, :]
    j = (p % W)[:, None] + (k // 2 % 7 - 3)[None, :]
    addr = (p // (W * H) * H * W * 2)[:, None] + (i * W + j) * 2 + (k % 2)[None, :]
    mask = (p < PIX)[:, None] & (k < 98)[None, :] & (i >= 0) & (i < H) & (j >= 0) & (j < W)
    a = tl.load(F + addr, mask, 0)
    b = tl.load(WT + o[:, None] * 98 + k[None, :], (k < 98)[None, :], 0)
    v = (
        tl.dot(a, tl.trans(b), input_precision="ieee").to(tl.bfloat16).to(tl.float32)
        + tl.load(B + o).to(tl.float32)[None, :]
    )
    tl.store(Y + p[:, None] * 128 + o[None, :], tl.maximum(v, 0.0, tl.PropagateNan.ALL), (p < PIX)[:, None])


@triton.jit
def _corr_linear(X, W, B, Y, P: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    p = tl.program_id(0) * M + tl.arange(0, M)
    cols = tl.program_id(1) * N + tl.arange(0, N)
    k = tl.arange(0, 64)
    acc = tl.full((M, N), 0, tl.float32)
    for j in tl.static_range(6):
        a = tl.load(X + p[:, None] * 384 + j * 64 + k[None, :], (p < P)[:, None], 0)
        wt = tl.load(W + (j * 64 + k)[:, None] * 256 + cols[None, :])
        acc = tl.dot(a, wt, acc, input_precision="ieee")
    v = acc.to(tl.bfloat16).to(tl.float32) + tl.load(B + cols).to(tl.float32)[None, :]
    tl.store(Y + p[:, None] * 256 + cols[None, :], tl.maximum(v, 0.0, tl.PropagateNan.ALL), (p < P)[:, None])


@triton.jit
def _reset(H, G, BG, HX, N: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * K + tl.arange(0, K)
    pix, c = i // 128, i % 128
    g = tl.load(G + pix * 256 + 128 + c, i < N, 0).to(tl.float32)
    g = (g + tl.load(BG + 128 + c).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    r = (1.0 / (1.0 + libdevice.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(HX + pix * 384 + c, r * tl.load(H + i, i < N, 0), i < N)


@triton.jit
def _blend(H, G, BG, Q, BQ, HX, HBF, WRITE_BF: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * K + tl.arange(0, K)
    pix, c = i // 128, i % 128
    z = tl.load(G + pix * 256 + c, i < N, 0).to(tl.float32)
    z = (z + tl.load(BG + c).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    z = (1.0 / (1.0 + libdevice.exp(-z))).to(tl.bfloat16).to(tl.float32)
    q = tl.load(Q + i, i < N, 0).to(tl.float32)
    q = (q + tl.load(BQ + c).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    q = libdevice.tanh(q).to(tl.bfloat16).to(tl.float32)
    new = (1.0 - z).to(tl.bfloat16).to(tl.float32) * tl.load(H + i, i < N, 0) + (z * q).to(tl.bfloat16).to(
        tl.float32
    )
    tl.store(H + i, new, i < N)
    tl.store(HX + pix * 384 + c, new, i < N)
    if WRITE_BF:
        tl.store(HBF + i, new, i < N)


@triton.jit
def _act(
    A,
    BA,
    B,
    BB,
    OUT,
    PIXELS: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    PITCH: tl.constexpr,
    OFFSET: tl.constexpr,
    ACT_B: tl.constexpr,
    K: tl.constexpr,
):
    i = tl.program_id(0) * K + tl.arange(0, K)
    p, c = i // (C + D), i % (C + D)
    v = tl.load(A + p * C + c, (p < PIXELS) & (c < C), 0).to(tl.float32) + tl.load(BA + c, c < C, 0).to(
        tl.float32
    )
    v = tl.maximum(v, 0.0, tl.PropagateNan.ALL)
    if D:
        b = tl.load(B + p * D + c - C, (p < PIXELS) & (c >= C), 0).to(tl.float32)
        if ACT_B:
            b = tl.maximum(b + tl.load(BB + c - C, c >= C, 0).to(tl.float32), 0.0, tl.PropagateNan.ALL)
        v = tl.where(c < C, v, b)
    tl.store(OUT + p * PITCH + OFFSET + c, v, p < PIXELS)


@triton.jit
def _advance(D, B, XY, XY0, F, N: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * K + tl.arange(0, K)
    delta = (
        (tl.load(D + i, i < N, 0).to(tl.float32) + tl.load(B + i % 2).to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    xy = tl.load(XY + i, i < N, 0) + delta
    tl.store(XY + i, xy, i < N)
    tl.store(F + i, xy - tl.load(XY0 + i, i < N, 0), i < N)


def _motion(corr, flow, ws, bs):
    def act(x, i, pad):
        return F.conv2d(x, ws[i], bs[i], padding=pad).relu_()

    c = act(act(corr, 0, 0), 1, 1)
    f = act(act(flow, 2, 3), 3, 1)
    return act(torch.cat((c, f), 1), 4, 1)


def recurrence_reference(h, ctx, xy0, pyramid, ws, bs, iters):
    with torch.autocast(h.device.type, enabled=False):
        xy = xy0
        for _ in range(iters):
            corr = lookup_reference(xy, pyramid)
            flow = xy - xy0
            motion = _motion(corr, flow.bfloat16(), ws, bs)
            x = torch.cat((ctx, motion, flow), 1)
            for i, pad in ((5, (0, 2)), (7, (2, 0))):
                hx = torch.cat((h, x), 1).bfloat16()
                z, r = F.conv2d(hx, ws[i], bs[i], padding=pad).sigmoid().chunk(2, 1)
                q = F.conv2d(torch.cat((r * h, x), 1).bfloat16(), ws[i + 1], bs[i + 1], padding=pad).tanh()
                h = (1 - z) * h + z * q
            xy = (
                xy
                + F.conv2d(
                    F.conv2d(h.bfloat16(), ws[9], bs[9], padding=1).relu(), ws[10], bs[10], padding=1
                ).float()
            )
        return h, xy


@torch.library.custom_op("wangp_obssplat::raft_recurrence", mutates_args=(), device_types="cuda")
def recurrence(
    h: torch.Tensor,
    ctx: torch.Tensor,
    xy0: torch.Tensor,
    pyramid: list[torch.Tensor],
    ws: list[torch.Tensor],
    bs: list[torch.Tensor],
    iters: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, c, height, width = h.shape
    pixels = n * height * width
    if (
        h.dtype != torch.float32
        or c != 128
        or ctx.shape != h.shape
        or ctx.dtype != torch.float32
        or xy0.shape != (n, 2, height, width)
        or xy0.dtype != torch.float32
        or min(height, width) < 16
        or len(pyramid) != 4
        or any(
            p.dtype != torch.float32
            or not p.is_contiguous()
            or p.shape != (pixels, 1, height >> i, width >> i)
            for i, p in enumerate(pyramid)
        )
        or len(ws) != len(_SHAPES)
        or len(bs) != len(ws)
        or any(
            v.shape != s
            or v.dtype != torch.bfloat16
            or b.shape != (s[0],)
            or b.dtype != torch.bfloat16
            or not b.is_contiguous()
            for v, b, s in zip(ws, bs, _SHAPES, strict=True)
        )
        or any(v.device != h.device for v in (ctx, xy0, *ws, *bs, *pyramid))
        or iters < 1
    ):
        raise ValueError("invalid RAFT-large recurrence inputs")
    with torch.cuda.device(h.device), torch.autocast("cuda", enabled=False):
        h = h.clone(memory_format=torch.channels_last)

        def image(c):
            return torch.empty((n, height, width, c), dtype=torch.bfloat16, device=h.device).permute(
                0, 3, 1, 2
            )

        # hx is private. Context stays fixed in its middle channels. Only the hidden slice
        # changes between the reset and candidate convolutions, and only the motion slice
        # needs repacking at the start of each update.
        hx = image(384)
        hx[:, :128].copy_(h)
        hx[:, 128:256].copy_(ctx)
        xy0 = xy0.contiguous(memory_format=torch.channels_last)
        xy = xy0.clone()
        flow = image(2).zero_()
        corr, c1, f1, cf, hbf = image(384), image(256), image(128), image(256), image(128)

        # Each 81-sample level has a 96-wide aligned row for its tensor-core consumer.
        wc = F.pad(ws[0].reshape(256, 4, 81), (0, 15)).reshape(256, 384).T.contiguous()
        wf = ws[2].contiguous(memory_format=torch.channels_last)

        def act(v, bv, out, v2=None, bv2=None, offset=0):
            cc = v.shape[1]
            dd = 0 if v2 is None else v2.shape[1]
            _act[(triton.cdiv(pixels * (cc + dd), 1024),)](
                v,
                bv,
                v if v2 is None else v2,
                bv if bv2 is None else bv2,
                out,
                pixels,
                cc,
                dd,
                out.shape[1],
                offset,
                bv2 is not None,
                1024,
            )

        grid = (triton.cdiv(pixels * 128, 1024),)
        for _ in range(iters):
            _sample[(triton.cdiv(pixels, 16), 4)](
                xy, *pyramid, corr, pixels, height, width, *xy.stride(), 16, 96, enable_fp_fusion=False
            )
            _corr_linear[(triton.cdiv(pixels, 64), 4)](
                corr, wc, bs[0], c1, pixels, 64, 64, enable_fp_fusion=False
            )
            _flow_patch[(triton.cdiv(pixels, 64), 1)](
                flow, wf, bs[2], f1, pixels, height, width, 64, 128, enable_fp_fusion=False
            )
            act(F.conv2d(c1, ws[1], padding=1), bs[1], cf, F.conv2d(f1, ws[3], padding=1), bs[3])
            act(F.conv2d(cf, ws[4], padding=1), bs[4], hx, flow, offset=256)
            for i, pad in ((5, (0, 2)), (7, (2, 0))):
                gates = F.conv2d(hx, ws[i], padding=pad)
                _reset[grid](h, gates, bs[i], hx, pixels * 128, 1024, enable_fp_fusion=False)
                q = F.conv2d(hx, ws[i + 1], padding=pad)
                _blend[grid](
                    h, gates, bs[i], q, bs[i + 1], hx, hbf, i == 7, pixels * 128, 1024, enable_fp_fusion=False
                )
            act(F.conv2d(hbf, ws[9], padding=1), bs[9], c1)
            delta = F.conv2d(c1, ws[10], padding=1)
            _advance[(triton.cdiv(2 * pixels, 1024),)](delta, bs[10], xy, xy0, flow, pixels * 2, 1024)
        return h, xy


@recurrence.register_fake
def _(h, ctx, xy0, pyramid, ws, bs, iters):
    return torch.empty_like(h, memory_format=torch.channels_last), torch.empty_like(
        xy0, memory_format=torch.channels_last
    )
