# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Two-source inference from splat tokens to decoder features and the FP32 RGB base.

The packed route stores the splat tokens in (sub-row, channel, sub-column) order.
Only the small first-layer weight needs the matching permutation; the last
projection consumes the four BF16-rounded set statistics without a feature map.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def pair_reference(
    tokens: torch.Tensor, rgb: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n = rgb.shape[:2]
    with torch.autocast(tokens.device.type, enabled=False):
        w0, w1, wl = (t.bfloat16() for t in weights[:3])
        b0, b1, bl = (t.bfloat16() for t in biases[:3])
        if rgb.ndim == 6:
            features = w0[:, :-1].unflatten(1, (-1, 4, 4)).transpose(1, 2).flatten(1, 3)
            w0 = torch.cat((features, w0[:, -1:]), 1)
        w0 = F.pad(w0, (0, 0, 0, 0, 0, tokens.shape[1] - w0.shape[1]))
        e = F.conv2d(F.leaky_relu(F.conv2d(tokens, w0, b0), 0.1), w1, b1)
        logits = F.conv2d(e, wl, bl).float()
        w = logits[:, :1].unflatten(0, (b, n)).softmax(1)
        ef = e.float().unflatten(0, (b, n))
        fused = torch.cat(((ef * w).sum(1), ef.mean(1), ef.var(1, unbiased=False), ef.amax(1)), 1)
        hr_w = F.pixel_shuffle(logits[:, 1:], 4).unflatten(0, (b, n)).softmax(1)
        fused = fused.bfloat16().contiguous(memory_format=torch.channels_last)
        if len(weights) == 4:
            fused = F.conv2d(fused, weights[3].bfloat16(), biases[3].bfloat16())
        if rgb.ndim == 6:
            _, _, h, width, _, _ = rgb.shape
            hr_w = F.pixel_unshuffle(hr_w.flatten(0, 1), 4).permute(0, 2, 3, 1).reshape(b, n, h, width, 1, 16)
        return fused, (rgb * hr_w).sum(1)


@triton.jit
def _weights(a, b):
    m = tl.maximum(a, b)
    x, y = tl.exp(a - m), tl.exp(b - m)
    inv = 1.0 / (x + y)
    return x * inv, y * inv


@triton.jit
def _pair(
    E,
    RGB,
    WEIGHT,
    BIAS,
    OUT,
    BASE,
    H: tl.constexpr,
    W: tl.constexpr,
    M: tl.constexpr,
    W0,
    B0,
    W1,
    B1,
    IC: tl.constexpr,
    BK: tl.constexpr,
    WP,
    BP,
    PACKED: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    i = tl.program_id(0) * M + tl.arange(0, M)
    valid = i < H * W
    ch = tl.arange(0, 64)

    # Stack the same spatial tile from both sources along the GEMM row axis.
    r = tl.arange(0, 2 * M)
    sp = tl.program_id(0) * M + r % M
    mask = sp < H * W
    src = (batch * 2 + r // M) * H * W + sp
    k = tl.arange(0, BK)
    CT: tl.constexpr = ((IC + 8 - 1) // 8) * 8
    acc = tl.full((2 * M, 64), 0, tl.float32)
    for j in tl.static_range(((IC + BK - 1) // BK)):
        u = j * BK + k
        x = tl.load(E + src[:, None] * CT + u[None, :], mask[:, None] & (u < CT)[None, :], 0.0)
        # The weight packer pads to 64 columns regardless of the reduction tile.
        w = tl.load(W0 + ch[:, None] * tl.cdiv(IC, 64) * 64 + u[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    # CUDA convolutions round their output before the separate BF16 bias add.
    v = (
        (acc.to(tl.bfloat16).to(tl.float32) + tl.load(B0 + ch)[None, :].to(tl.bfloat16).to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    x = tl.where(v > 0, v, v * 0.1).to(tl.bfloat16)
    w = tl.load(W1 + ch[:, None] * 64 + ch[None, :]).to(tl.bfloat16)
    e = (
        tl.dot(x, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
        + tl.load(B1 + ch)[None, :].to(tl.bfloat16).to(tl.float32)
    ).to(tl.bfloat16)
    z = tl.arange(0, 32)
    k = tl.where(z < 16, z + 1, 0)
    w = tl.load(WEIGHT + k[:, None] * 64 + ch[None, :]).to(tl.bfloat16)
    bias = tl.load(BIAS + k).to(tl.bfloat16).to(tl.float32)
    l = (tl.dot(e, tl.trans(w)).to(tl.bfloat16).to(tl.float32) + bias[None, :]).to(tl.bfloat16)
    a, b = tl.split(tl.permute(tl.reshape(e, (2, M, 64)), (1, 2, 0)))
    la, lb = tl.split(tl.permute(tl.reshape(l, (2, M, 32)), (1, 2, 0)))
    wa, wb = _weights(la.to(tl.float32), lb.to(tl.float32))
    ha, _ = tl.split(tl.permute(tl.reshape(wa, (M, 2, 16)), (0, 2, 1)))
    hb, _ = tl.split(tl.permute(tl.reshape(wb, (M, 2, 16)), (0, 2, 1)))
    ta = tl.sum(tl.where(z[None, :] == 16, wa, 0.0), 1)
    tb = tl.sum(tl.where(z[None, :] == 16, wb, 0.0), 1)
    a, b = a.to(tl.float32), b.to(tl.float32)
    pix = ((batch * H * W + i) * 256)[:, None] + ch[None, :]
    mean = (a + b) * 0.5
    d = (a - b) * 0.5
    if WP is None:
        tl.store(OUT + pix, a * ta[:, None] + b * tb[:, None], valid[:, None])
        tl.store(OUT + pix + 64, mean, valid[:, None])
        tl.store(OUT + pix + 128, d * d, valid[:, None])
        tl.store(OUT + pix + 192, tl.maximum(a, b, tl.PropagateNan.ALL), valid[:, None])
    else:
        v0 = (a * ta[:, None] + b * tb[:, None]).to(tl.bfloat16)
        v1 = mean.to(tl.bfloat16)
        v2 = (d * d).to(tl.bfloat16)
        v3 = tl.maximum(a, b).to(tl.bfloat16)
        # The smaller row tile uses three full 64-column projections,
        # avoiding a half-empty 128-column tile on the final pass.
        NP: tl.constexpr = 64 if M == 32 else 128
        for part in tl.static_range(((192 + NP - 1) // NP)):
            oc = part * NP + tl.arange(0, NP)
            wp = WP + oc[:, None] * 64 + ch[None, :]
            cm = (oc < 192)[:, None]
            u = tl.dot(v0, tl.trans(tl.load(wp, cm, 0.0).to(tl.bfloat16)))
            u = tl.dot(v1, tl.trans(tl.load(wp + 192 * 64, cm, 0.0).to(tl.bfloat16)), u)
            u = tl.dot(v2, tl.trans(tl.load(wp + 2 * 192 * 64, cm, 0.0).to(tl.bfloat16)), u)
            u = tl.dot(v3, tl.trans(tl.load(wp + 3 * 192 * 64, cm, 0.0).to(tl.bfloat16)), u)
            z = (
                u.to(tl.bfloat16).to(tl.float32)
                + tl.load(BP + oc, oc < 192, 0.0).to(tl.bfloat16).to(tl.float32)[None, :]
            )
            tl.store(
                OUT + ((batch * H * W + i) * 192)[:, None] + oc[None, :],
                z,
                valid[:, None] & (oc < 192)[None, :],
            )
    s = tl.arange(0, 16)
    xy = ((i // W) * (16 * W) + (i % W) * 4)[:, None] + (s // 4 * (4 * W) + s % 4)[None, :]
    plane: tl.constexpr = 16 * H * W
    for c in tl.static_range(3):
        src = RGB + (batch * 6 + c) * plane + xy
        dst = (batch * 3 + c) * plane + xy
        if PACKED:
            sub = (i * 48)[:, None] + (c * 16 + s)[None, :]
            src = RGB + batch * 6 * plane + sub
            dst = batch * 3 * plane + sub
        r0 = tl.load(src, valid[:, None], 0.0)
        r1 = tl.load(src + 3 * plane, valid[:, None], 0.0)
        tl.store(BASE + dst, r0 * ha + r1 * hb, valid[:, None])


def _outputs(e, rgb, projected):
    bn, _, h, w = e.shape
    b = bn // 2
    fused = torch.empty(
        (b, 192 if projected else 256, h, w),
        dtype=e.dtype,
        device=e.device,
        memory_format=torch.channels_last,
    )
    return fused, rgb.new_empty((b, *rgb.shape[2:]))


def packed_weights_reference(
    w: torch.Tensor, projection: torch.Tensor | None, packed: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    # Make each 64-element K tile contiguous in both projection matrices.
    # All values are autocast operands; neither matrix outlives this render.
    w = w.flatten(1).bfloat16()
    if packed:
        features = w[:, :-1].unflatten(1, (-1, 4, 4)).transpose(1, 2).flatten(1, 3)
        w = torch.cat((features, w[:, -1:]), 1)
    w = F.pad(w, (0, -w.shape[1] % 64))
    if projection is not None:
        projection = projection.bfloat16().reshape(192, 4, 64).transpose(0, 1).contiguous()
    return w, projection if projection is not None else w.new_empty(0)


@triton.jit
def _pack_kernel(W, PROJ, FIRST, LAST, IC: tl.constexpr, PAD: tl.constexpr, PACKED: tl.constexpr):
    pid = tl.program_id(0)
    first_tiles: tl.constexpr = PAD * 64 // 256
    r = tl.arange(0, 256)
    if pid < first_tiles:
        ix = pid * 256 + r
        col = ix % PAD
        src = col
        if PACKED:
            span: tl.constexpr = (IC - 1) // 4
            sub = col % span
            src = tl.where(col < IC - 1, sub // 4 * 16 + col // span * 4 + sub % 4, col)
        tl.store(FIRST + ix, tl.load(W + (ix // PAD) * IC + src, col < IC, 0.0))
    elif PROJ is not None:
        ix = (pid - first_tiles) * 256 + r
        tile = ix // (192 * 64)
        pos = ix % (192 * 64)
        tl.store(LAST + ix, tl.load(PROJ + (pos // 64) * 256 + tile * 64 + pos % 64))


def _weight_outputs(w, projection):
    return (
        w.new_empty((64, triton.cdiv(w.shape[1], 64) * 64), dtype=torch.bfloat16),
        w.new_empty((4, 192, 64) if projection is not None else (0,), dtype=torch.bfloat16),
    )


@torch.library.custom_op("wangp_obssplat::pack_fusion_pair", mutates_args=(), device_types="cuda")
def _packed_weights(
    w: torch.Tensor, projection: torch.Tensor | None, packed: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    ic = w.shape[1]
    if (
        w.shape != (64, ic, 1, 1)
        or not 0 < ic <= 1024
        or w.dtype != torch.float32
        or (packed and (ic < 17 or (ic - 1) % 16))
        or (
            projection is not None
            and (
                projection.shape != (192, 256, 1, 1)
                or projection.device != w.device
                or projection.dtype != w.dtype
            )
        )
    ):
        raise ValueError("incompatible embedding or decoder input weight")
    first, last = _weight_outputs(w, projection)
    with torch.cuda.device(w.device):
        _pack_kernel[((first.numel() + last.numel()) // 256,)](
            w.contiguous(),
            projection.contiguous() if projection is not None else None,
            first,
            last,
            ic,
            first.shape[1],
            packed,
        )
    return first, last


@_packed_weights.register_fake
def _(w, projection, packed):
    return _weight_outputs(w, projection)


def _check_layers(weights, biases, ic, device):
    shapes = ((64, ic), (64, 64), (17, 64), (192, 256))
    if (
        len(weights) not in (3, 4)
        or len(weights) != len(biases)
        or not 0 < ic <= 1024
        or any(
            a.shape != (co, ci, 1, 1) or b.shape != (co,)
            for a, b, (co, ci) in zip(weights, biases, shapes[: len(weights)], strict=True)
        )
        or any(t.device != device or t.dtype != torch.float32 for t in (*weights, *biases))
    ):
        raise ValueError("incompatible pair projections")


@torch.library.custom_op("wangp_obssplat::fusion_pair", mutates_args=(), device_types="cuda")
def fusion_pair(
    tokens: torch.Tensor, rgb: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    bn, ct, h, w = tokens.shape
    if len(weights) not in (3, 4) or len(weights) != len(biases):
        raise ValueError("expected embedding and logit projections")
    ic = weights[0].shape[1]
    _check_layers(weights, biases, ic, tokens.device)
    if (
        (rgb.ndim == 6 and (ic < 17 or (ic - 1) % 16))
        or ct != triton.cdiv(ic, 8) * 8
        or bn % 2
        or rgb.shape not in ((bn // 2, 2, 3, 4 * h, 4 * w), (bn // 2, 2, h, w, 3, 16))
        or tokens.dtype != torch.bfloat16
        or not tokens.is_contiguous(memory_format=torch.channels_last)
        or rgb.device != tokens.device
        or rgb.dtype != torch.float32
    ):
        raise ValueError("invalid two-source fusion inputs")
    fused, base = _outputs(tokens, rgb, len(weights) == 4)
    w0, w1, wl = (t.contiguous() for t in weights[:3])
    b0, b1, bl = (t.contiguous() for t in biases[:3])
    w0, wp = _packed_weights(w0, weights[3] if len(weights) == 4 else None, rgb.ndim == 6)
    with torch.cuda.device(tokens.device):
        # Keep both sources, set statistics and projection accumulators in
        # registers on Ada and sm_120 by processing fewer spatial rows per CTA.
        projected_pair = len(weights) == 4 and rgb.ndim == 6
        rows = (
            32
            if projected_pair
            and torch.cuda.get_device_capability(tokens.device) in ((8, 0), (8, 6), (8, 9), (12, 0))
            else 64
        )
        _pair[(triton.cdiv(h * w, rows), bn // 2)](
            tokens,
            rgb.contiguous(),
            wl,
            bl,
            fused,
            base,
            h,
            w,
            rows,
            w0,
            b0,
            w1,
            b1,
            ic,
            64,
            wp if len(weights) == 4 else None,
            biases[3].contiguous() if len(weights) == 4 else None,
            rgb.ndim == 6,
        )
    return fused, base


@fusion_pair.register_fake
def _(tokens, rgb, weights, biases):
    return _outputs(tokens, rgb, len(weights) == 4)


def splat_pair_reference(payload, pos, weight, dt, h, w, rgb_start, weights, biases):
    """Full-frame PyTorch equivalent of the banded packed projection."""
    from postprocessing.obssplat.core.models.splat.token_blur import tokens_reference

    tokens, rgb = tokens_reference(payload, pos, weight, dt, h, w, rgb_start, True)
    return pair_reference(tokens, rgb, weights, biases)


def _splat_outputs(dt, h, w):
    n = dt.shape[0]
    features = torch.empty(
        (n, 192, h, w), device=dt.device, dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    return features, dt.new_empty((n, h, w, 3, 16))


def _band_rows(h, w, c, device=None):
    from postprocessing.obssplat.core.models.splat.reference import RADIUS

    props = torch.cuda.get_device_properties(device)
    # Both sources' FP32 scatter and horizontal grids have six halo rows.
    # Leave part of L2 for inputs, weights and final writes.
    halo = 2 * RADIUS
    grid_row = 2 * (8 * w + halo) * (c + 1) * 4
    token_row = 2 * w * (((c + 1) * 16 + 8) * 2 + 48 * 4)
    l2_size = getattr(props, "L2_cache_size", 0) or (4 << 20)
    budget = l2_size * 5 // 6 - halo * grid_row
    # The register-bound projection fits two 32-pixel CTAs per SM. Avoid
    # a short second wave, then balance the last band without extra launches.
    wave = 2 * props.multi_processor_count * 32
    limit = max(1, min(wave // w, budget // (4 * grid_row + token_row)))
    return triton.cdiv(h, triton.cdiv(h, limit))


@torch.library.custom_op("wangp_obssplat::splat_fusion_pair", mutates_args=(), device_types="cuda")
def splat_pair(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    dt: torch.Tensor,
    h: int,
    w: int,
    rgb_start: int,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter, blur and consume full-width row bands of one source pair at a time."""
    from postprocessing.obssplat.core.models.fusion import LOG_COVERAGE_RANGE
    from postprocessing.obssplat.core.models.splat import kernels, reference
    from postprocessing.obssplat.core.models.splat.token_blur import _blur_tokens

    reference._check(payload, pos, weight)
    bn, points, c = payload.shape
    ic = (c + 1) * 16 + 1
    if (
        min(h, w) < 1
        or bn % 2
        or dt.shape != (bn // 2, 2)
        or not 0 <= rgb_start <= c - 3
        or len(weights) != 4
        or any(t.dtype != torch.float32 or t.device != payload.device for t in (payload, pos, weight, dt))
    ):
        raise ValueError("invalid projected splat pair inputs")
    _check_layers(weights, biases, ic, payload.device)
    fused, base = _splat_outputs(dt, h, w)
    step = _band_rows(h, w, c, payload.device)
    cp = triton.next_power_of_2(c + 1)
    with torch.cuda.device(payload.device), torch.autocast("cuda", enabled=False):
        taps = kernels._taps(reference.SIGMA, payload.device)
        # Both blur passes have radius three in HR pixels. Recompute the
        # overlapping scatter rows at each boundary to keep the full filter.
        halo = 2 * reference.RADIUS
        padded_width = 4 * w + halo
        acc = payload.new_empty((2, 4 * step + halo, padded_width, c + 1))
        horizontal = acc.new_empty((2, 4 * step + halo, w, (c + 1) * 4))
        tokens = fused.new_empty((2, step, w, ic + 7))
        rgb = base.new_empty((2, step, w, 3, 16))
        dt = dt.contiguous()
        w0, wp = _packed_weights(weights[0], weights[3], True)
        ada = torch.cuda.get_device_capability(payload.device) in ((8, 0), (8, 6), (8, 9))
        w1, wl = (a.contiguous() for a in weights[1:3])
        scatter_warps = 1 if ada and cp <= 32 else 4
        if ada:
            acc.zero_()
        b0, b1, bl, bp = (a.contiguous() for a in biases)
        for i in range(bn // 2):
            distances = dt[i]
            sources = slice(2 * i, 2 * i + 2)
            scatter_args = (
                payload[sources],
                pos[sources],
                weight[sources],
                acc,
                *payload.stride(),
                *pos.stride(),
                *weight.stride(),
                points,
            )
            for y in range(0, h, step):
                rows = min(step, h - y)
                high = 4 * rows + halo
                # Use compact pitches throughout, including on the final
                # shorter band. The scratch allocations are reused in stream order.
                if not ada:
                    acc.zero_()
                kernels._scatter[(triton.cdiv(points, 16), 2)](
                    *scatter_args,
                    high,
                    padded_width,
                    float(reference.RADIUS),
                    c,
                    cp,
                    16,
                    True,
                    4 * y,
                    num_warps=scatter_warps,
                )
                kernels._blur_quads[(triton.cdiv(w, 8), high, 2)](
                    acc, horizontal, taps, high, w, c + 1, cp, 8, num_warps=1
                )
                _blur_tokens[(triton.cdiv(w, 4), rows, 2)](
                    horizontal,
                    tokens,
                    rgb,
                    taps,
                    distances,
                    rows,
                    w,
                    1e-6,
                    *LOG_COVERAGE_RANGE,
                    c,
                    rgb_start,
                    cp,
                    4,
                    True,
                    GATHER=ada and hasattr(tl, "gather"),
                    RESET=acc if ada and (i + 1 < bn // 2 or y + rows < h) else None,
                    num_warps=4 if ada else 2,
                )
                _pair[(triton.cdiv(rows * w, 32), 1)](
                    tokens,
                    rgb,
                    wl,
                    bl,
                    fused[i, :, y : y + rows],
                    base[i, y : y + rows],
                    rows,
                    w,
                    32,
                    w0,
                    b0,
                    w1,
                    b1,
                    ic,
                    32 if ada else 64,
                    wp,
                    bp,
                    True,
                )
    return fused, base


@splat_pair.register_fake
def _(payload, pos, weight, dt, h, w, rgb_start, weights, biases):
    return _splat_outputs(dt, h, w)
