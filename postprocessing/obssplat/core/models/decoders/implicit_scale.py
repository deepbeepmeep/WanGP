# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Tiled FP32 evaluation of the local implicit scale head."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


def implicit_reference(f, base, ys, xs, pw, pb, w1, b1, w2, b2):
    h, w = f.shape[-2:]
    iy, ix = ys.round().clamp(0, h - 1), xs.round().clamp(0, w - 1)
    cell = torch.full((len(ys), len(xs)), h / len(ys), device=f.device, dtype=torch.float32)
    rel = torch.stack(((xs - ix)[None, :].expand_as(cell), (ys - iy)[:, None].expand_as(cell), cell), -1)
    with torch.autocast(f.device.type, enabled=False):
        a = f[:, :, iy.long()][:, :, :, ix.long()].permute(0, 2, 3, 1) + F.linear(rel, pw, pb)
        return base + F.linear(F.linear(a.relu(), w1, b1).relu(), w2, b2).permute(0, 3, 1, 2)


@triton.jit
def _hidden(
    F,
    YS,
    XS,
    PW,
    PB,
    Y,
    START,
    ROWS,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    M: tl.constexpr,
):
    row = tl.program_id(0) * M + tl.arange(0, M)
    i = START.to(tl.int64) + row
    b = i // (OH * OW)
    y = i // OW % OH
    x = i % OW
    yy = tl.load(YS + y)
    xx = tl.load(XS + x)
    iy = tl.minimum(tl.maximum(libdevice.rint(yy).to(tl.int32), 0), H - 1)
    ix = tl.minimum(tl.maximum(libdevice.rint(xx).to(tl.int32), 0), W - 1)
    d = tl.arange(0, 64)
    dx = xx - ix
    dy = yy - iy
    pos = tl.fma(dy[:, None], tl.load(PW + 3 * d + 1)[None, :], dx[:, None] * tl.load(PW + 3 * d)[None, :])
    pos = tl.fma(tl.load(PW + 3 * d + 2)[None, :], H / OH, pos) + tl.load(PB + d)[None, :]
    f = tl.load(F + (b * S0 + iy * S2 + ix * S3)[:, None] + d[None, :] * S1, (row < ROWS)[:, None], 0.0)
    tl.store(
        Y + row[:, None] * 64 + d[None, :],
        tl.maximum(f + pos, 0.0, tl.PropagateNan.ALL),
        (row < ROWS)[:, None],
    )


@triton.jit
def _rgb(
    X,
    B1,
    W2,
    B2,
    BASE,
    OUT,
    START,
    ROWS,
    H: tl.constexpr,
    W: tl.constexpr,
    BS0: tl.constexpr,
    BS1: tl.constexpr,
    BS2: tl.constexpr,
    BS3: tl.constexpr,
    M: tl.constexpr,
):
    r = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 64)
    v = tl.load(X + r[:, None] * 64 + d[None, :], (r < ROWS)[:, None], 0.0) + tl.load(B1 + d)[None, :]
    v = tl.maximum(v, 0.0, tl.PropagateNan.ALL)
    i = START.to(tl.int64) + r
    b = i // (H * W)
    y = i // W % H
    x = i % W
    for c in tl.static_range(3):
        delta = tl.sum(v * tl.load(W2 + c * 64 + d)[None, :], axis=1) + tl.load(B2 + c)
        base = tl.load(BASE + b * BS0 + c * BS1 + y * BS2 + x * BS3, r < ROWS, 0.0)
        tl.store(OUT + ((b * 3 + c) * H + y) * W + x, delta + base, r < ROWS)


@torch.library.custom_op("wangp_obssplat::implicit_scale", mutates_args=(), device_types="cuda")
def implicit_scale(
    f: torch.Tensor,
    base: torch.Tensor,
    ys: torch.Tensor,
    xs: torch.Tensor,
    pw: torch.Tensor,
    pb: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    n, c, h, w = f.shape
    oh, ow = base.shape[-2:]
    if (
        min(n, h, w, oh, ow) <= 0
        or c != 64
        or base.shape != (n, 3, oh, ow)
        or ys.shape != (oh,)
        or xs.shape != (ow,)
        or pw.shape != (64, 3)
        or pb.shape != (64,)
        or w1.shape != (64, 64)
        or b1.shape != (64,)
        or w2.shape != (3, 64)
        or b2.shape != (3,)
        or any(
            t.dtype != torch.float32 or t.device != f.device
            for t in (f, base, ys, xs, pw, pb, w1, b1, w2, b2)
        )
    ):
        raise ValueError("invalid FP32 scale head inputs")
    ys, xs, pw, pb, w1, b1, w2, b2 = (t.contiguous() for t in (ys, xs, pw, pb, w1, b1, w2, b2))
    total = n * oh * ow
    block = min(1 << 20, total)
    out = f.new_empty((n, 3, oh, ow))
    with torch.cuda.device(f.device), torch.autocast("cuda", enabled=False):
        from postprocessing.obssplat.core.utils.triton_compat import gluon_supported

        if (
            torch.cuda.get_device_capability(f.device) in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0))
            and gluon_supported()
        ):
            try:
                from postprocessing.obssplat.core.models.decoders.scale_tile import eval_tiled
            except (ImportError, AttributeError):
                pass
            else:
                return eval_tiled(f, base, ys, xs, pw, pb, w1, b1, w2, b2, out)
        a = f.new_empty((block, 64))
        mid = torch.empty_like(a)
        for start in range(0, total, block):
            rows = min(block, total - start)
            _hidden[(triton.cdiv(rows, 32),)](
                f, ys, xs, pw, pb, a, start, rows, h, w, oh, ow, *f.stride(), 32, enable_fp_fusion=False
            )
            torch.mm(a[:rows], w1.T, out=mid[:rows])
            _rgb[(triton.cdiv(rows, 32),)](
                mid, b1, w2, b2, base, out, start, rows, oh, ow, *base.stride(), 32, enable_fp_fusion=False
            )
    return out


@implicit_scale.register_fake
def _(f, base, ys, xs, pw, pb, w1, b1, w2, b2):
    return torch.empty_like(base, memory_format=torch.contiguous_format)
