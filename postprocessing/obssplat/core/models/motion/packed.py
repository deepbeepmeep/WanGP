# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Prepare both motion-head directions directly in convolution order."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from postprocessing.obssplat.core.models.motion.trajectory_head import backward_inputs, direction_inputs


def pack_reference(feat, fwd, bwd, alpha, beta, scale, consistency, aligned=False):
    xs, fs, es, cs = [], [], [], []
    for inputs in (direction_inputs(feat, fwd, bwd), backward_inputs(feat, fwd, bwd)):
        parts = [inputs.feat, inputs.aligned]
        parts.extend((v * scale).to(feat.dtype) for v in (inputs.flow, inputs.flow_other, inputs.flow_next))
        parts.extend(v.log1p().to(feat.dtype) for v in (inputs.err, inputs.var))
        xs.append(torch.cat(parts, 1))
        fs.append(inputs.flow)
        es.append(inputs.err[:, 0])
        s = 0.5 / (1 + alpha * inputs.err[:, 0]) + 0.5 / (1 + beta * inputs.var[:, 0])
        cs.append(s if consistency else torch.ones_like(s))
    x = torch.cat(xs).contiguous(memory_format=torch.channels_last)
    if aligned:
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 24))[:, :136]
    return (
        x,
        torch.stack(fs),
        torch.stack(es),
        torch.stack(cs),
    )


@triton.jit
def _interp(P, base, i0, i1, i2, i3, w0, w1, w2, w3, mask):
    v = tl.load(P + base + i0, mask, 0.0).to(tl.float32) * w0
    v = tl.fma(tl.load(P + base + i1, mask, 0.0).to(tl.float32), w1, v)
    v = tl.fma(tl.load(P + base + i2, mask, 0.0).to(tl.float32), w2, v)
    return tl.fma(tl.load(P + base + i3, mask, 0.0).to(tl.float32), w3, v)


@triton.jit
def _direction(
    FEAT,
    F,
    G,
    ALPHA,
    BETA,
    X,
    FLOW,
    ERR,
    CONS,
    B: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    FS0: tl.constexpr,
    FS1: tl.constexpr,
    FS2: tl.constexpr,
    FS3: tl.constexpr,
    FS4: tl.constexpr,
    SCALE: tl.constexpr,
    CONSISTENCY: tl.constexpr,
    BACK: tl.constexpr,
    M: tl.constexpr,
    PITCH: tl.constexpr,
):
    p = tl.program_id(0) * M + tl.arange(0, M)
    idx_bt = tl.program_id(1)
    clip = idx_bt // T
    t = idx_bt % T
    n = idx_bt
    area: tl.constexpr = H * W
    step: tl.constexpr = -1 if BACK else 1
    edge = t - 1 if BACK else t
    other = t if BACK else t - 1
    there = tl.minimum(tl.maximum(t + step, 0), T - 1)
    nx = edge + step
    active = (edge >= 0) & (edge < T - 1) & (p < area)
    opposite = (other >= 0) & (other < T - 1) & (p < area)
    nextok = (nx >= 0) & (nx < T - 1) & (p < area)
    start = (clip * (T - 1) + edge) * 2 * area
    prev = (clip * (T - 1) + other) * 2 * area
    after = (clip * (T - 1) + nx) * 2 * area
    fx = tl.load(F + start + p, active, 0.0)
    fy = tl.load(F + start + area + p, active, 0.0)
    ox = tl.load(G + prev + p, opposite, 0.0)
    oy = tl.load(G + prev + area + p, opposite, 0.0)
    x, y = p % W, p // W
    # Absolute -> align_corners normalized -> absolute, as in grid_sample.
    lx = ((2.0 * (x + fx)) * (1.0 / (W - 1)) - 1.0 + 1.0) * (0.5 * (W - 1))
    ly = ((2.0 * (y + fy)) * (1.0 / (H - 1)) - 1.0 + 1.0) * (0.5 * (H - 1))
    lx = tl.minimum(tl.maximum(lx, 0.0), W - 1)
    ly = tl.minimum(tl.maximum(ly, 0.0), H - 1)
    x0 = lx.to(tl.int32)
    y0 = ly.to(tl.int32)
    x1 = tl.minimum(x0 + 1, W - 1)
    y1 = tl.minimum(y0 + 1, H - 1)
    dx, dy = lx - x0, ly - y0
    w0 = (1.0 - dx) * (1.0 - dy)
    w1 = dx * (1.0 - dy)
    w2 = (1.0 - dx) * dy
    w3 = dx * dy
    i0 = y0 * W + x0
    i1 = y0 * W + x1
    i2 = y1 * W + x0
    i3 = y1 * W + x1
    nxv = _interp(F, after, i0, i1, i2, i3, w0, w1, w2, w3, nextok)
    nyv = _interp(F, after + area, i0, i1, i2, i3, w0, w1, w2, w3, nextok)
    bx = fx + _interp(G, start, i0, i1, i2, i3, w0, w1, w2, w3, active)
    by = fy + _interp(G, start + area, i0, i1, i2, i3, w0, w1, w2, w3, active)
    err = tl.sqrt_rn(bx * bx + by * by)
    var = tl.full((M,), 0, tl.float32)
    for c in tl.static_range(2):
        sm = tl.full((M,), 0, tl.float32)
        ss = tl.full((M,), 0, tl.float32)
        for k in tl.static_range(9):
            j = tl.minimum(tl.maximum(y + k // 3 - 1, 0), H - 1) * W + tl.minimum(
                tl.maximum(x + k % 3 - 1, 0), W - 1
            )
            v = tl.load(F + start + c * area + j, active, 0.0)
            sm += v
            ss += v * v
        mean = tl.div_rn(sm, 9.0)
        var += tl.maximum(tl.div_rn(ss, 9.0) - mean * mean, 0.0)
    if CONSISTENCY:
        rel = tl.div_rn(0.5, 1.0 + tl.load(ALPHA) * err) + tl.div_rn(0.5, 1.0 + tl.load(BETA) * var)
    else:
        rel = 1.0
    pix = n.to(tl.int64) * area + p
    tl.store(ERR + pix, err, p < area)
    tl.store(CONS + pix, rel, p < area)
    tl.store(FLOW + n * 2 * area + p, fx, p < area)
    tl.store(FLOW + (n * 2 + 1) * area + p, fy, p < area)
    dest = pix * PITCH + 128
    if PITCH > 136:
        # Interleave the three (x, y) pairs and the two statistics into a
        # single vector store. Fill the padding too: leaving gaps in each
        # output row makes partial-sector writes expensive on sm_120.
        even = tl.join(tl.join(fx * SCALE, nxv * SCALE), tl.join(ox * SCALE, libdevice.log1p(err)))
        odd = tl.join(tl.join(fy * SCALE, nyv * SCALE), tl.join(oy * SCALE, libdevice.log1p(var)))
        aux = tl.reshape(tl.join(even, odd), (M, 8))
        fields = dest[:, None] + tl.arange(0, 8)[None, :]
        tl.store(X + fields, aux, (p < area)[:, None])
        for j in tl.static_range(8, PITCH - 128, 8):
            tl.store(X + fields + j, 0.0, (p < area)[:, None])
    else:
        tl.store(X + dest, fx * SCALE, p < area)
        tl.store(X + dest + 1, fy * SCALE, p < area)
        tl.store(X + dest + 2, ox * SCALE, p < area)
        tl.store(X + dest + 3, oy * SCALE, p < area)
        tl.store(X + dest + 4, nxv * SCALE, p < area)
        tl.store(X + dest + 5, nyv * SCALE, p < area)
        tl.store(X + dest + 6, libdevice.log1p(err), p < area)
        tl.store(X + dest + 7, libdevice.log1p(var), p < area)
    ch = tl.arange(0, 64)
    lane = ch[None, :] * FS2
    src = clip * FS0 + t * FS1
    local = tl.load(FEAT + src + lane + (y * FS3 + x * FS4)[:, None], (p < area)[:, None], 0.0)
    tl.store(X + (pix * PITCH)[:, None] + ch[None, :], local, (p < area)[:, None])
    dst = clip * FS0 + there * FS1 + lane
    aligned = _interp(
        FEAT,
        dst,
        (y0 * FS3 + x0 * FS4)[:, None],
        (y0 * FS3 + x1 * FS4)[:, None],
        (y1 * FS3 + x0 * FS4)[:, None],
        (y1 * FS3 + x1 * FS4)[:, None],
        w0[:, None],
        w1[:, None],
        w2[:, None],
        w3[:, None],
        (p < area)[:, None],
    )
    tl.store(X + (pix * PITCH + 64)[:, None] + ch[None, :], aligned, (p < area)[:, None])


@torch.library.custom_op("wangp_obssplat::pack_motion", mutates_args=(), device_types="cuda")
def pack_motion(
    feat: torch.Tensor,
    fwd: torch.Tensor,
    bwd: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    consistency: bool,
    aligned: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pack_motion(feat, fwd, bwd, alpha, beta, scale, consistency, aligned)


def _pack_motion(feat, fwd, bwd, alpha, beta, scale, consistency, aligned, project=None):
    """Optionally consume one direction at a time with the first motion convolution."""
    b, t, c, h, w = feat.shape
    if (
        c != 64
        or feat.dtype != torch.bfloat16
        or min(h, w) < 2
        or t < 2
        or any(v.shape != (b, t - 1, 2, h, w) for v in (fwd, bwd))
        or any(v.numel() != 1 for v in (alpha, beta))
        or any(v.device != feat.device or v.dtype != torch.float32 for v in (alpha, beta, fwd, bwd))
    ):
        raise ValueError("invalid motion head inputs")
    # Keep 136 logical channels. Align pixel starts to 64 bytes when the
    # downstream convolution reads 32-channel TMA strips.
    pitch = 160 if aligned else 136
    x = feat.new_empty((2 if project is None else 1, b * t, h, w, pitch))
    f = fwd.new_empty((2, b * t, 2, h, w))
    e = fwd.new_empty((2, b * t, h, w))
    c = torch.empty_like(e)
    fwd_c, bwd_c = fwd.contiguous(), bwd.contiguous()
    fs = feat.stride()
    grid = (triton.cdiv(h * w, 32), b * t)
    projected = []
    with torch.cuda.device(feat.device):
        for i, (src, dst) in enumerate(((fwd_c, bwd_c), (bwd_c, fwd_c))):
            slot = i if project is None else 0
            _direction[grid](
                feat, src, dst, alpha, beta, x[slot], f[i], e[i], c[i],
                b, t, h, w, *fs, scale, consistency, bool(i), 32, pitch, enable_fp_fusion=False,
            )
            if project is not None:
                # The second launch reuses private storage on the same stream.
                torch.autograd.graph.increment_version(x)
                projected.append(project(x[slot, ..., :136].permute(0, 3, 1, 2), 0))
    if project is None:
        return x.flatten(0, 1)[..., :136].permute(0, 3, 1, 2), f, e, c
    del x
    return torch.cat(projected), f, e, c


@pack_motion.register_fake
def _(feat, fwd, bwd, alpha, beta, scale, consistency, aligned=False):
    b, t, _, h, w = feat.shape
    return (
        feat.new_empty((2 * b * t, h, w, 160 if aligned else 136))[..., :136].permute(0, 3, 1, 2),
        fwd.new_empty((2, b * t, 2, h, w)),
        fwd.new_empty((2, b * t, h, w)),
        fwd.new_empty((2, b * t, h, w)),
    )
