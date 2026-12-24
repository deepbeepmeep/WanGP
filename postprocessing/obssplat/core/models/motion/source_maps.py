# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Evaluate indexed motion-head outputs straight into the two-source splat layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


def source_reference(payload, directions, indices, dt, valid, basis, vis_basis, clamp):
    # directions is [flow, coeff, vis, importance, consistency, error] for each source.
    _, _, h, w = payload.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=dt.device), torch.arange(w, device=dt.device), indexing="ij"
    )
    grid = torch.stack((xx, yy)).float()
    values, positions, weights = [], [], []
    for d in range(2):
        index = indices[:, d]
        flow, coeff, vis, z, con, err = (x.index_select(0, index) for x in directions[6 * d : 6 * d + 6])
        coeff, vis, z = coeff.float(), vis.float(), z.float()
        residual = torch.zeros_like(flow)
        for k in range(coeff.shape[-1]):
            residual = residual + basis[:, d, k, None, None, None] * coeff[..., k]
        disp = dt[:, d, None, None, None] * flow + residual
        pos = 4.0 * (grid + disp) + 1.5
        positions.append(pos.flatten(2).transpose(1, 2))
        logit = torch.zeros_like(z)
        for k in range(vis.shape[-1]):
            logit = logit + vis_basis[:, d, k, None, None] * vis[..., k]
        weights.append(
            (logit.sigmoid() * z.clamp(-clamp, clamp).exp() * con * valid[:, d, None, None]).flatten(1)
        )
        values.append(torch.cat((payload.index_select(0, index).float(), err), 1).flatten(2).transpose(1, 2))
    return tuple(torch.stack(v, 1).flatten(0, 1).contiguous() for v in (values, positions, weights))


@triton.jit
def _source(
    P,
    F,
    A,
    V,
    Z,
    C,
    E,
    I,
    DT,
    VALID,
    BASIS,
    VB,
    OUT,
    POS,
    WEIGHT,
    FRAMES: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CH: tl.constexpr,
    CHP: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    VK: tl.constexpr,
    VKP: tl.constexpr,
    PS0: tl.constexpr,
    PS1: tl.constexpr,
    PS2: tl.constexpr,
    PS3: tl.constexpr,
    FS0: tl.constexpr,
    FS1: tl.constexpr,
    FS2: tl.constexpr,
    FS3: tl.constexpr,
    AS0: tl.constexpr,
    AS1: tl.constexpr,
    AS2: tl.constexpr,
    AS3: tl.constexpr,
    AS4: tl.constexpr,
    VS0: tl.constexpr,
    VS1: tl.constexpr,
    VS2: tl.constexpr,
    VS3: tl.constexpr,
    ZS0: tl.constexpr,
    ZS1: tl.constexpr,
    ZS2: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    ES0: tl.constexpr,
    ES1: tl.constexpr,
    ES2: tl.constexpr,
    ES3: tl.constexpr,
    CLAMP: tl.constexpr,
    D: tl.constexpr,
    M: tl.constexpr,
):
    p = tl.program_id(0) * M + tl.arange(0, M)
    s = tl.program_id(1) * 2 + D
    idx = tl.minimum(tl.maximum(tl.load(I + s), 0), FRAMES - 1).to(tl.int64)
    dt = tl.load(DT + s)
    x, y = p % W, p // W
    mask = p < H * W
    i = s.to(tl.int64) * H * W + p
    k = tl.arange(0, KP)
    basis = tl.load(BASIS + s * K + k, k < K, 0.0)
    ap = (idx * AS0 + y * AS2 + x * AS3)[:, None] + k[None, :] * AS4
    for c in tl.static_range(2):
        a = tl.load(A + ap + c * AS1, mask[:, None] & (k < K)[None, :], 0.0).to(tl.float32)
        residual = tl.sum(a * basis[None, :], axis=1)
        f = tl.load(F + idx * FS0 + c * FS1 + y * FS2 + x * FS3, mask, 0.0)
        disp = dt * f + residual
        tl.store(POS + i * 2 + c, 4.0 * ((x if c == 0 else y) + disp) + 1.5, mask)
    v = tl.arange(0, VKP)
    vp = (idx * VS0 + y * VS1 + x * VS2)[:, None] + v[None, :] * VS3
    logits = tl.load(V + vp, mask[:, None] & (v < VK)[None, :], 0.0).to(tl.float32)
    lg = tl.sum(logits * tl.load(VB + s * VK + v, v < VK, 0.0)[None, :], 1)
    z = tl.load(Z + idx * ZS0 + y * ZS1 + x * ZS2, mask, 0.0).to(tl.float32)
    con = tl.load(C + idx * CS0 + y * CS1 + x * CS2, mask, 0.0)
    weight = (
        tl.div_rn(1.0, 1.0 + libdevice.exp(-lg))
        * libdevice.exp(tl.minimum(tl.maximum(z, -CLAMP), CLAMP))
        * con
    )
    tl.store(WEIGHT + i, weight * tl.load(VALID + s), mask)
    ch = tl.arange(0, CHP)
    pp = (idx * PS0 + y * PS2 + x * PS3)[:, None] + ch[None, :] * PS1
    v = tl.load(P + pp, mask[:, None] & (ch < CH)[None, :], 0.0).to(tl.float32)
    err = tl.load(E + idx * ES0 + y * ES2 + x * ES3, mask, 0.0)
    tl.store(
        OUT + i[:, None] * (CH + 1) + ch[None, :],
        tl.where(ch[None, :] == CH, err[:, None], v),
        mask[:, None] & (ch <= CH)[None, :],
    )


@torch.library.custom_op("wangp_obssplat::source_maps", mutates_args=(), device_types="cuda")
def source_maps(
    payload: torch.Tensor,
    directions: list[torch.Tensor],
    indices: torch.Tensor,
    dt: torch.Tensor,
    valid: torch.Tensor,
    basis: torch.Tensor,
    vis_basis: torch.Tensor,
    clamp: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, ch, h, w = payload.shape
    m, d = dt.shape
    k, vk = basis.shape[-1], vis_basis.shape[-1]
    shapes = [(n, 2, h, w), (n, 2, h, w, k), (n, h, w, vk), (n, h, w), (n, h, w), (n, 1, h, w)] * 2
    if (
        ch < 1
        or ch >= 64
        or k < 1
        or k > 64
        or vk < 1
        or vk > 64
        or d != 2
        or n == 0
        or indices.shape != dt.shape
        or valid.shape != dt.shape
        or indices.dtype != torch.int64
        or basis.shape != (m, d, k)
        or vis_basis.shape != (m, d, vk)
        or len(directions) != 12
        or any(v.shape != shape for v, shape in zip(directions, shapes, strict=True))
        or any(v.dtype != torch.float32 for v in (valid, dt, basis, vis_basis))
        or any(
            v.dtype != torch.float32 and not (i % 6 in (1, 2, 3) and v.dtype == torch.bfloat16)
            for i, v in enumerate(directions)
        )
        or any(v.device != payload.device for v in (*directions, indices, dt, valid, basis, vis_basis))
    ):
        raise ValueError("invalid source maps")
    indices, dt, valid, basis, vis_basis = (x.contiguous() for x in (indices, dt, valid, basis, vis_basis))
    out = dt.new_empty((m * d, h * w, ch + 1))
    pos = dt.new_empty((m * d, h * w, 2))
    weight = dt.new_empty((m * d, h * w))
    chp = triton.next_power_of_2(ch + 1)
    kp = triton.next_power_of_2(k)
    vkp = triton.next_power_of_2(vk)
    with torch.cuda.device(payload.device):
        for side in range(2):
            maps = directions[6 * side : 6 * side + 6]
            strides = [s for v in (payload, *maps) for s in v.stride()]
            _source[(triton.cdiv(h * w, 64), m)](
                payload,
                *maps,
                indices,
                dt,
                valid,
                basis,
                vis_basis,
                out,
                pos,
                weight,
                n,
                h,
                w,
                ch,
                chp,
                k,
                kp,
                vk,
                vkp,
                *strides,
                clamp,
                side,
                64,
                enable_fp_fusion=False,
            )
    return out, pos, weight


@source_maps.register_fake
def _(payload, directions, indices, dt, valid, basis, vis_basis, clamp):
    _, ch, h, w = payload.shape
    n = dt.numel()
    return dt.new_empty((n, h * w, ch + 1)), dt.new_empty((n, h * w, 2)), dt.new_empty((n, h * w))
