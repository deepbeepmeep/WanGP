# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Row-local consumer of spatial window attention in a width-128 RVRT block."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from postprocessing.obssplat.core.models.encoders.rvrt.norm_triton import _normalize

# Output projection, FC1 and FC2 matrices, then their biases. The serialized model
# still uses the original separate FP32 parameters; this packing is per forward.
TAIL_SHAPES = ((128, 128), (256, 128), (128, 256), (128,), (256,), (128,))
TAIL_SIZE = 82432


def gelu_table(device: torch.device) -> torch.Tensor:
    """The exact released GELU at every BF16 input, in raw-bit order (call-local)."""
    with torch.autocast(device.type, enabled=False):
        bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
        return F.gelu(bits.view(torch.bfloat16), approximate="tanh")


def window_tail_reference(
    x,
    base,
    params,
    nw,
    nb,
    eps,
    cw,
    cb,
    normalize,
    next_eps,
    skip=None,
    bw=None,
    bb=None,
    beps=0.0,
    final=False,
    post=None,
):
    with torch.autocast(x.device.type, enabled=False):
        tiled = params.ndim == 2
        if tiled:
            if not normalize:
                cw = params[644:]
            params = params[:644].flatten()
        wp, w1, w2, bp, b1, b2 = (
            a.reshape(shape)
            for a, shape in zip(params.split([16384, 32768, 32768, 128, 256, 128]), TAIL_SHAPES, strict=True)
        )
        if tiled:
            wp, w2 = wp.T, w2.view(256, 128).T
        r = base + F.linear(x, wp, bp)
        z = F.layer_norm(r, (128,), nw, nb, eps).bfloat16()
        h = F.gelu(F.linear(z, w1, b1), approximate="tanh")
        v = r + F.linear(h, w2, b2)
        if normalize:
            return F.layer_norm(v, (128,), cw, cb, next_eps).bfloat16(), v
        update = F.linear(v.bfloat16(), cw.bfloat16(), cb.bfloat16())
        if skip is None:
            return update, base.new_empty(0)
        summed = skip + update
        normed = F.layer_norm(summed, (128,), bw, bb, beps)
        if final:
            return normed if post is None else normed + post, base.new_empty(0)
        return normed.bfloat16(), summed


@triton.jit
def _tail_kernel(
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
    EPS: tl.constexpr,
    NEXT_EPS: tl.constexpr,
    NORM: tl.constexpr,
    SKIP,
    BW,
    BB,
    POST,
    BEPS: tl.constexpr,
    FINAL: tl.constexpr,
    GELU,
    SMALL: tl.constexpr,
    SLABS=None,
    HIDDEN=None,
    BLOCK: tl.constexpr = 64,
):
    tile = tl.program_id(0)
    if not SMALL:
        tile = tile.to(tl.int64)
    row = tile * BLOCK + tl.arange(0, BLOCK)
    ch = tl.arange(0, 128)
    off = row[:, None] * 128 + ch[None, :]
    mask = (row < rows)[:, None]
    a = tl.load(X + off, mask, 0.0)
    if SLABS is not None:
        w = tl.trans(SLABS.load([0, 0]))
    else:
        w = tl.load(P + ch[:, None] * 128 + ch[None, :])
    proj = (tl.dot(a, tl.trans(w)) + tl.load(P + 81920 + ch)[None, :].to(tl.float32)).to(tl.bfloat16)
    r = tl.load(BASE + off, mask, 0.0) + proj.to(tl.float32)
    z = _normalize(r, NW, NB, EPS).to(tl.bfloat16)
    # Keep the expansion local. On sm_120, stream 64 hidden channels at a time
    # to reduce spills while the residual and FP32 FC2 accumulator are live.
    K: tl.constexpr = 64 if HIDDEN is not None or BLOCK == 32 else 128
    acc = tl.full((BLOCK, 128), 0.0, tl.float32)
    for i in tl.static_range(256 // K):
        c = i * K + tl.arange(0, K)
        if HIDDEN is not None:
            w1 = HIDDEN.load([128 + i * K, 0])
        elif SLABS is not None:
            w1 = SLABS.load([128 * (1 + i), 0])
            w2 = tl.trans(SLABS.load([128 * (3 + i), 0]))
        else:
            w1 = tl.load(P + 16384 + c[:, None] * 128 + ch[None, :])
            w2 = tl.load(P + 49152 + ch[:, None] * 256 + c[None, :])
        # For 64-wide strips put the reusable z on the right: distribute its
        # rows over the warp columns rather than replicating it in every warp.
        if HIDDEN is not None:
            linear = tl.trans(tl.dot(w1, tl.trans(z)))
        else:
            linear = tl.dot(z, tl.trans(w1))
        u = (linear + tl.load(P + 82048 + c)[None, :].to(tl.float32)).to(tl.bfloat16)
        h = tl.load(GELU + u.to(tl.uint16, bitcast=True).to(tl.int32))
        if HIDDEN is not None:
            w2 = tl.trans(HIDDEN.load([384 + i * K, 0]))
        acc = tl.dot(h, tl.trans(w2), acc)
    v = r + (acc + tl.load(P + 82304 + ch)[None, :].to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if NORM:
        tl.store(RES + off, v, mask)
        y = _normalize(v, CW, CB, NEXT_EPS)
    else:
        if SLABS is None:
            w = tl.load(CW + ch[:, None] * 128 + ch[None, :]).to(tl.bfloat16)
        else:
            w = SLABS.load([644, 0])
        y = tl.dot(v.to(tl.bfloat16), tl.trans(w)) + tl.load(CB + ch)[None, :].to(tl.bfloat16).to(tl.float32)
        if SKIP is not None:
            summed = tl.load(SKIP + off, mask, 0.0) + y.to(tl.bfloat16).to(tl.float32)
            y = _normalize(summed, BW, BB, BEPS)
            if not FINAL:
                tl.store(RES + off, summed, mask)
            if POST is not None:
                y += tl.load(POST + off, mask, 0.0).to(tl.float32)
    tl.store(Y + off, y, mask)


def _outputs(base, normalize, skip, final):
    return base.new_empty(base.shape, dtype=torch.float32 if final else torch.bfloat16), base.new_empty(
        base.shape if normalize or (skip is not None and not final) else (0,)
    )


@torch.library.custom_op("wangp_obssplat::rvrt_window_tail", mutates_args=(), device_types="cuda")
def window_tail(
    x: torch.Tensor,
    base: torch.Tensor,
    params: torch.Tensor,
    nw: torch.Tensor,
    nb: torch.Tensor,
    eps: float,
    cw: torch.Tensor,
    cb: torch.Tensor,
    normalize: bool,
    next_eps: float,
    skip: torch.Tensor | None = None,
    bw: torch.Tensor | None = None,
    bb: torch.Tensor | None = None,
    beps: float = 0.0,
    final: bool = False,
    post: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        x.shape != base.shape
        or x.shape[-1] != 128
        or params.shape != (TAIL_SIZE,)
        or cw.shape != ((128,) if normalize else (128, 128))
        or any(a.shape != (128,) for a in (nw, nb, cb))
        or not (x.dtype == params.dtype == torch.bfloat16)
        or any(a.dtype != torch.float32 for a in (base, nw, nb, cw, cb))
        or any(not a.is_contiguous() or a.device != x.device for a in (x, base, params, nw, nb, cw, cb))
    ):
        raise ValueError("incompatible window tail inputs")
    if skip is not None:
        if (
            normalize
            or skip.shape != base.shape
            or bw is None
            or bb is None
            or bw.shape != (128,)
            or bb.shape != (128,)
            or any(
                t.dtype != torch.float32 or not t.is_contiguous() or t.device != x.device
                for t in (skip, bw, bb)
            )
        ):
            raise ValueError("invalid outer group normalization")
    elif bw is not None or bb is not None or final:
        raise ValueError("outer group skip required")
    if post is not None and (
        not final or post.shape != base.shape or not post.is_contiguous() or post.device != x.device
    ):
        raise ValueError("invalid post-normalization skip")
    out, res = _outputs(base, normalize, skip, final)
    rows = x.numel() // 128
    with torch.cuda.device(x.device):
        _tail_kernel[(triton.cdiv(rows, 64),)](
            x,
            base,
            params,
            nw,
            nb,
            cw,
            cb,
            out,
            res,
            rows,
            eps,
            next_eps,
            normalize,
            skip,
            bw,
            bb,
            post,
            beps,
            final,
            gelu_table(x.device),
            rows <= (1 << 24),
        )
    return out, res


@window_tail.register_fake
def _(
    x,
    base,
    params,
    nw,
    nb,
    eps,
    cw,
    cb,
    normalize,
    next_eps,
    skip=None,
    bw=None,
    bb=None,
    beps=0.0,
    final=False,
    post=None,
):
    return _outputs(base, normalize, skip, final)
