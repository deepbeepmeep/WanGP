# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Native-layout sampling for the two-frame, one-group-per-head RVRT aligner.

The last offset convolution produces FP32 positions in pixel tiles. Q is channels-last;
K and V are projected directly into zero-bordered spatial planes per head. Only the
input to the next autocast linear rounds the FP32 attention result back to BF16.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from postprocessing.obssplat.core.models.encoders.rvrt.deform_attn import deform_attn_reference


def _tap_base(h, w, device):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    tap = torch.arange(9, device=device)
    return torch.stack((x[..., None] + tap % 3 - 1, y[..., None] + tap // 3 - 1), -1)


def guided_positions_reference(hidden, weight, bias, f1, f2, residue, need_mean):
    b, t, h, w, _ = hidden.shape
    with torch.autocast(hidden.device.type, enabled=False):
        # Channels-last BF16 convolution, including its BF16 bias addition.
        x = hidden.contiguous().flatten(0, 1).permute(0, 3, 1, 2)
        r = F.conv2d(x, weight.bfloat16(), bias.bfloat16()).permute(0, 2, 3, 1)
        offset = r.reshape(b, t, h, w, 2, 16, 9, 2).float().tanh() * residue
        xy = offset.flip(-1) + torch.stack((f1, f2), -2)[..., None, None, :]
        pos = xy + _tap_base(h, w, x.device).view(1, 1, h, w, 1, 1, 9, 2)
        pos = torch.stack((pos[..., 0].clamp(-1, w), pos[..., 1].clamp(-1, h)), -1)
        tiles = triton.cdiv(h * w, 64)
        packed = F.pad(pos.reshape(b, t, h * w, 576), (0, 0, 0, tiles * 64 - h * w)).view(
            b, t, tiles, 64, 2, 16, 9, 2
        )
        means = xy.mean((5, 6)).unbind(4) if need_mean else (f1.new_empty(0), f2.new_empty(0))
        return packed.permute(0, 1, 2, 4, 5, 6, 7, 3).contiguous(), *means


@triton.jit
def _tile_pixels(tile, lane, H: tl.constexpr, W: tl.constexpr, TW: tl.constexpr):
    # The standalone ops use flat strips. Inside the alignment op, the
    # projection and the sampler can instead agree on a spatial tile.
    if TW:
        across: tl.constexpr = ((W + TW - 1) // TW)
        x = tile % across * TW + lane % TW
        y = tile // across * (64 // TW) + lane // TW
        return y * W + x, (x < W) & (y < H)
    pix = tile * 64 + lane
    return pix, pix < H * W


@triton.jit
def _spatial_offset(frame, tile, group, tap, heads: tl.constexpr = 8):
    # Private workspace: [frame, source * (2 * heads) + group, tap, tile, xy, lane].
    # Neighboring CTAs of the same head see consecutive 64-pixel records.
    return (((frame * (4 * heads) + group) * 9 + tap) * tl.num_programs(0) + tile) * 128


@triton.jit
def _positions_kernel(
    X,
    WEIGHT,
    BIAS,
    F1,
    F2,
    POS,
    M1,
    M2,
    H: tl.constexpr,
    W: tl.constexpr,
    RESIDUE: tl.constexpr,
    MEAN: tl.constexpr,
    TW: tl.constexpr = 0,
    START=0,
    HEADS: tl.constexpr = 8,
    FIRST=0,
):
    # 64 pixels x two consecutive groups. Pad each group's 18 output channels to a
    # 32-wide GEMM tile; store only its nine (x, y) pairs, in tap-major order.
    frame = tl.program_id(2).to(tl.int64)
    tile = tl.program_id(0)
    local = tl.program_id(1)
    # K and V each have eight groups for each flow. Keep the mean partials
    # at their original indices so their final FP32 reduction is unchanged.
    pair = (local // (HEADS // 2)) * 4 + local % (HEADS // 2) + FIRST // 2
    src = pair // 8
    row = tl.arange(0, 64)
    pix, valid = _tile_pixels(tile + START, row, H, W, TW)
    lane = tl.arange(0, 64)
    col = (pair * 2 + lane // 32) * 18 + lane % 32
    d = tl.arange(0, 64)
    x = tl.load(X + frame * H * W * 64 + pix[:, None] * 64 + d[None, :], valid[:, None], 0.0)
    w = tl.load(WEIGHT + col[:, None] * 64 + d[None, :], (lane % 32 < 18)[:, None], 0.0).to(tl.bfloat16)
    # cuDNN's convolution result rounds to BF16 *before* its BF16 bias add.
    conv = tl.dot(x, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
    bias = tl.load(BIAS + col, lane % 32 < 18, 0.0).to(tl.bfloat16).to(tl.float32)
    raw = (conv + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    oy, ox = tl.split(tl.reshape(RESIDUE * libdevice.tanh(raw), (64, 32, 2)))
    flow = tl.where(src == 0, F1, F2) + frame * H * W * 2 + pix * 2
    ox += tl.load(flow, valid, 0.0)[:, None]
    oy += tl.load(flow + 1, valid, 0.0)[:, None]
    col2 = tl.arange(0, 32)
    tap = col2 % 16
    if MEAN:
        partial = tl.where(src == 0, M1, M2) + ((frame * 8 + pair % 8) * H * W + pix) * 2
        tl.store(partial, tl.sum(tl.where((tap < 9)[None, :], ox, 0.0), 1) / 144.0, valid)
        tl.store(partial + 1, tl.sum(tl.where((tap < 9)[None, :], oy, 0.0), 1) / 144.0, valid)
    xx = tl.minimum(tl.maximum(((pix % W - 1)[:, None] + (tap % 3)[None, :]) + ox, -1.0), W)
    yy = tl.minimum(tl.maximum(((pix // W - 1)[:, None] + (tap // 3)[None, :]) + oy, -1.0), H)
    if TW:
        offset = _spatial_offset(frame, tile, local * 2 + col2 // 16, tap, HEADS)
        addr = POS + offset[:, None] + row[None, :]
    else:
        base = POS + ((frame * tl.cdiv(H * W, 64) + tile) * 32 + pair * 2) * 9 * 2 * 64
        addr = base + ((col2 // 16 * 9 + tap) * 2 * 64)[:, None] + row[None, :]
    tl.store(addr, tl.trans(tl.where(valid[:, None], xx, 0.0)), (tap < 9)[:, None])
    tl.store(addr + 64, tl.trans(tl.where(valid[:, None], yy, 0.0)), (tap < 9)[:, None])


@triton.jit
def _ada_positions(
    X,
    WEIGHT,
    BIAS,
    F1,
    F2,
    POS,
    M1,
    M2,
    H: tl.constexpr,
    W: tl.constexpr,
    RESIDUE: tl.constexpr,
    TW: tl.constexpr,
    START,
):
    # Four groups need 72 columns: 64 for their first eight taps and
    # eight for the ninth. Both MMAs share the same 64-pixel input tile.
    frame = tl.program_id(2).to(tl.int64)
    tile = tl.program_id(0)
    block = tl.program_id(1)
    src = block // 4
    row = tl.arange(0, 64)
    pix, valid = _tile_pixels(tile + START, row, H, W, TW)
    d = tl.arange(0, 64)
    x = tl.load(X + frame * H * W * 64 + pix[:, None] * 64 + d[None, :], valid[:, None], 0.0)
    flow = tl.where(src == 0, F1, F2) + frame * H * W * 2 + pix * 2
    fx = tl.load(flow, valid, 0.0)[:, None]
    fy = tl.load(flow + 1, valid, 0.0)[:, None]
    for i in tl.static_range(2):
        lane = tl.arange(0, 64 if i == 0 else 8)
        if i == 0:
            col = (block * 4 + lane // 16) * 18 + lane % 16
            z = tl.arange(0, 32)
            tap = z % 8
            group = block * 4 + z // 8
        else:
            col = (block * 4 + lane // 2) * 18 + 16 + lane % 2
            z = tl.arange(0, 4)
            tap = tl.full((4,), 8, tl.int32)
            group = block * 4 + z
        w = tl.load(WEIGHT + col[:, None] * 64 + d[None, :]).to(tl.bfloat16)
        bias = tl.load(BIAS + col).to(tl.bfloat16).to(tl.float32)
        conv = tl.dot(x, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
        raw = (conv + bias[None, :]).to(tl.bfloat16).to(tl.float32)
        oy, ox = tl.split(tl.reshape(RESIDUE * libdevice.tanh(raw), (64, 32 if i == 0 else 4, 2)))
        ox += fx
        oy += fy
        xx = tl.minimum(tl.maximum(((pix % W - 1)[:, None] + (tap % 3)[None, :]) + ox, -1.0), W)
        yy = tl.minimum(tl.maximum(((pix // W - 1)[:, None] + (tap // 3)[None, :]) + oy, -1.0), H)
        addr = POS + _spatial_offset(frame, tile, group, tap)[:, None] + row[None, :]
        tl.store(addr, tl.trans(tl.where(valid[:, None], xx, 0.0)))
        tl.store(addr + 64, tl.trans(tl.where(valid[:, None], yy, 0.0)))
        # Keep one FP32 partial mean per consecutive pair of groups, as
        # in _positions_kernel. The final sum still includes all 144 taps.
        if i == 0:
            sx = tl.sum(tl.reshape(ox, (64, 2, 16)), 2)
            sy = tl.sum(tl.reshape(oy, (64, 2, 16)), 2)
        else:
            sx += tl.sum(tl.reshape(ox, (64, 2, 2)), 2)
            sy += tl.sum(tl.reshape(oy, (64, 2, 2)), 2)
    partial = (
        tl.where(src == 0, M1, M2)
        + ((frame * 8 + block % 4 * 2 + tl.arange(0, 2)[None, :]) * H * W + pix[:, None]) * 2
    )
    tl.store(partial, sx / 144.0, valid[:, None])
    tl.store(partial + 1, sy / 144.0, valid[:, None])


@triton.jit
def _tap_positions_kernel(
    X,
    WEIGHT,
    BIAS,
    F1,
    F2,
    POS,
    H: tl.constexpr,
    W: tl.constexpr,
    RESIDUE: tl.constexpr,
    TW: tl.constexpr = 0,
    START=0,
    HEADS: tl.constexpr = 8,
    FIRST=0,
):
    # 64 pixels x one tap of each group: the GEMM columns are exactly the (y, x)
    # offsets of that tap, so no padded column runs the convolution epilogue or tanh.
    # Every value is computed as in _positions_kernel (per-column dot, BF16 roundings).
    frame = tl.program_id(2).to(tl.int64)
    tile = tl.program_id(0)
    tap = tl.program_id(1)
    row = tl.arange(0, 64)
    pix, valid = _tile_pixels(tile + START, row, H, W, TW)
    lane = tl.arange(0, 8 * HEADS)
    group = tl.arange(0, 4 * HEADS)
    source_group = (lane // (2 * HEADS)) * 8 + (lane // 2) % HEADS + FIRST
    col = source_group * 18 + tap * 2 + lane % 2
    d = tl.arange(0, 64)
    x = tl.load(X + frame * H * W * 64 + pix[:, None] * 64 + d[None, :], valid[:, None], 0.0)
    w = tl.load(WEIGHT + col[:, None] * 64 + d[None, :]).to(tl.bfloat16)
    conv = tl.dot(x, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
    bias = tl.load(BIAS + col).to(tl.bfloat16).to(tl.float32)
    raw = (conv + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    oy, ox = tl.split(tl.reshape(RESIDUE * libdevice.tanh(raw), (64, 4 * HEADS, 2)))
    # Each flow supplies one K and one V group per head.
    flow = frame * H * W * 2 + pix * 2
    first = (group < 2 * HEADS)[None, :]
    ox += tl.where(first, tl.load(F1 + flow, valid, 0.0)[:, None], tl.load(F2 + flow, valid, 0.0)[:, None])
    oy += tl.where(
        first, tl.load(F1 + flow + 1, valid, 0.0)[:, None], tl.load(F2 + flow + 1, valid, 0.0)[:, None]
    )
    xx = tl.minimum(tl.maximum((pix % W - 1 + tap % 3)[:, None] + ox, -1.0), W)
    yy = tl.minimum(tl.maximum((pix // W - 1 + tap // 3)[:, None] + oy, -1.0), H)
    if TW:
        offset = _spatial_offset(frame, tile, group, tap, HEADS)
        addr = POS + offset[:, None] + row[None, :]
    else:
        addr = (
            POS
            + ((frame * tl.cdiv(H * W, 64) + tile) * 32 + group[:, None]) * (9 * 2 * 64)
            + tap * 128
            + row[None, :]
        )
    tl.store(addr, tl.trans(tl.where(valid[:, None], xx, 0.0)))
    tl.store(addr + 64, tl.trans(tl.where(valid[:, None], yy, 0.0)))


def _positions_output(x):
    b, t, h, w, _ = x.shape
    return x.new_empty((b, t, triton.cdiv(h * w, 64), 2, 16, 9, 2, 64), dtype=torch.float32)


def _spatial_workspace(hidden, count, heads=8):
    b, t = hidden.shape[:2]
    return hidden.new_empty((b, t, 2, 2 * heads, 9, count, 2, 64), dtype=torch.float32)


def _position_inputs(hidden, weight, bias, f1, f2, need_mean):
    b, t, h, w, c = hidden.shape
    if (
        c != 64
        or t != 2
        or weight.shape != (576, 64, 1, 1)
        or bias.shape != (576,)
        or any(a.device != hidden.device for a in (weight, bias, f1, f2))
        or hidden.dtype != torch.bfloat16
        or f1.shape != (*hidden.shape[:-1], 2)
        or f2.shape != f1.shape
        or not (f1.dtype == f2.dtype == torch.float32)
    ):
        raise ValueError("invalid guided offset projection inputs")
    shape = (b, t, 8, h, w, 2) if need_mean else (0,)
    m1, m2 = (f.new_empty(shape) for f in (f1, f2))
    args = tuple(a.contiguous() for a in (hidden, weight, bias, f1, f2))
    return args, m1, m2


def _write_positions(args, pos, m1, m2, residue, need_mean, tile_width, start, count, heads=8, first=0):
    b, t, h, w, _ = args[0].shape
    if need_mean:
        # Partial sums are indexed by absolute pixel, even when the position
        # workspace is reused for successive batches of tiles.
        _positions_kernel[(count, 2 * heads, b * t)](
            *args, pos, m1, m2, h, w, residue, True, tile_width, start, heads, first, enable_fp_fusion=False
        )
    else:
        _tap_positions_kernel[(count, 9, b * t)](
            *args, pos, h, w, residue, tile_width, start, heads, first, enable_fp_fusion=False
        )


def _guided_positions(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    f1: torch.Tensor,
    f2: torch.Tensor,
    residue: float,
    need_mean: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.cuda.device(hidden.device):
        args, m1, m2 = _position_inputs(hidden, weight, bias, f1, f2, need_mean)
        pos = _positions_output(hidden)
        _write_positions(args, pos, m1, m2, residue, need_mean, 0, 0, pos.shape[2])
    return (pos, m1.sum(2), m2.sum(2)) if need_mean else (pos, m1, m2)


guided_positions = torch.library.custom_op(
    "wangp_obssplat::rvrt_guided_positions", mutates_args=(), device_types="cuda"
)(_guided_positions)


@guided_positions.register_fake
def _(hidden, weight, bias, f1, f2, residue, need_mean):
    shape = f1.shape if need_mean else (0,)
    return _positions_output(hidden), f1.new_empty(shape), f2.new_empty(shape)


def guided_sample_reference(q, k, v, positions):
    b, t, h, w, c = q.shape
    with torch.autocast(q.device.type, enabled=False):
        k, v = (x[:, :, :, 1 : h + 1, 1 : w + 1, :].permute(0, 1, 3, 4, 2, 5).reshape_as(q) for x in (k, v))
        query = q.reshape(b * t, h, w, c).permute(0, 3, 1, 2).unsqueeze(1).float()
        kv = torch.cat((k, v), -1).permute(0, 1, 4, 2, 3).float()
        pos = (
            positions.permute(0, 1, 2, 7, 3, 4, 5, 6)
            .flatten(2, 3)[:, :, : h * w]
            .reshape(b, t, h, w, 2, 16, 9, 2)
        )
        xy = pos - _tap_base(h, w, q.device).view(1, 1, h, w, 1, 1, 9, 2)
        offset = xy.flip(-1).reshape(b * t, h, w, -1).permute(0, 3, 1, 2)
        out = deform_attn_reference(query, kv, offset, (3, 3), 8, 16, t)
        return out.squeeze(1).permute(0, 2, 3, 1).reshape_as(q).bfloat16()


@triton.jit
def _project_kernel(
    X,
    WEIGHT,
    BIAS,
    O,
    H: tl.constexpr,
    W: tl.constexpr,
    IC: tl.constexpr,
    OC: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BK: tl.constexpr,
    PAD: tl.constexpr,
    SKIP=None,
    GELU: tl.constexpr = False,
    GROUPED: tl.constexpr = False,
    BAND: tl.constexpr = 0,
):
    frame = tl.program_id(2).to(tl.int64)
    if GROUPED:
        frame = frame // 3
    tile, panel = tl.program_id(0), tl.program_id(1)
    if BAND:
        # Visit all output panels before moving to the next band of rows.
        tile, panel = panel * BAND + tile % BAND, tile // BAND
    row = tile * M + tl.arange(0, M)
    col = panel * N + tl.arange(0, N)
    if PAD:
        y = row // (W + 3) - 1
        x = row % (W + 3) - 1
        valid = (y >= 0) & (x >= 0) & (y < H) & (x < W)
        pix = y * W + x
    else:
        valid = row < H * W
        pix = row
    acc = tl.full((M, N), 0.0, tl.float32)
    for j in tl.static_range(IC // BK):
        d = j * BK + tl.arange(0, BK)
        act = tl.load(X + frame * H * W * IC + pix[:, None] * IC + d[None, :], valid[:, None], other=0.0).to(
            tl.bfloat16
        )
        weight = tl.load(WEIGHT + col[:, None] * IC + d[None, :]).to(tl.bfloat16)
        acc = tl.dot(act, tl.trans(weight), acc)
    acc += tl.load(BIAS + col).to(tl.bfloat16).to(tl.float32)[None, :]
    if PAD:
        plane: tl.constexpr = (W + 3) * (H + 3)
        ptr = O + frame * plane * OC + row[:, None] * 32 + ((col // 32) * plane * 32 + col % 32)[None, :]
        tl.store(ptr, tl.where(valid[:, None], acc, 0.0), (row < plane)[:, None])
    else:
        offset = (frame * H * W + row[:, None]) * OC + col[None, :]
        if GELU:
            a = acc.to(tl.bfloat16).to(tl.float32)
            acc = (0.5 * a) * (1.0 + libdevice.tanh(0.7978845608028654 * (a + 0.044715 * a * a * a)))
        if SKIP is not None:
            acc = acc.to(tl.bfloat16).to(tl.float32) + tl.load(SKIP + offset, valid[:, None], 0.0).to(
                tl.float32
            )
        tl.store(O + offset, acc, valid[:, None])


@triton.jit
def _qkv_kernel(
    Q, K, V, WQ, WK, WV, BQ, BK, BV, OQ, OK, OV, H: tl.constexpr, W: tl.constexpr, BAND: tl.constexpr, KV: tl.constexpr = 256
):
    stream = tl.program_id(2) % 3
    if stream == 0:
        _project_kernel(Q, WQ, BQ, OQ, H, W, 128, 256, 64, 128, 64, False, GROUPED=True, BAND=BAND)
    elif stream == 1:
        _project_kernel(K, WK, BK, OK, H, W, 128, KV, 64, 128, 64, True, GROUPED=True, BAND=BAND)
    else:
        _project_kernel(V, WV, BV, OV, H, W, 128, KV, 64, 128, 64, True, GROUPED=True, BAND=BAND)


def project_qkv_reference(q, k, v, weights, biases):
    with torch.autocast(q.device.type, enabled=False):
        query, key, value = (
            F.linear(x.bfloat16(), w.bfloat16(), b.bfloat16())
            for x, w, b in zip((q, k, v), weights, biases, strict=True)
        )
    planes = [
        F.pad(x.unflatten(-1, (-1, 32)).permute(0, 1, 4, 2, 3, 5), (0, 0, 1, 2, 1, 2)).contiguous()
        for x in (key, value)
    ]
    return query, *planes


def _projection_outputs(x, heads=8):
    b, t, h, w, _ = x.shape
    return (
        x.new_empty((b, t, h, w, 256), dtype=torch.bfloat16),
        *(x.new_empty((b, t, heads, h + 3, w + 3, 32), dtype=torch.bfloat16) for _ in range(2)),
    )


def _check_projections(q, k, v, weights, biases):
    c = q.shape[-1]
    if (
        not all(x.is_contiguous() for x in (q, k, v))
        or any(a.device != q.device for a in (k, v, *weights, *biases))
        or c != 128
        or q.shape != k.shape
        or q.shape != v.shape
        or len(weights) != 3
        or len(biases) != 3
        or any(x.shape != (256, 128) for x in weights)
        or any(x.shape != (256,) for x in biases)
    ):
        raise ValueError("expected three width-128 inputs with width-256 projection parameters")


def _project_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, h, w, c = q.shape
    _check_projections(q, k, v, weights, biases)
    outputs = _projection_outputs(q)
    # All three projections have the same GEMM shape. Select the independent
    # projection per CTA; each 128-channel tile writes four complete heads.
    # Only K/V store padded planes.
    with torch.cuda.device(q.device):
        tiles = triton.cdiv((h + 3) * (w + 3), 64)
        band = 0
        if torch.cuda.get_device_capability(q.device) in ((8, 0), (8, 6), (8, 9), (12, 0)):
            weights = [weight.bfloat16() for weight in weights]
            # If the input and one BF16 output panel won't fit comfortably
            # in L2, bring the two consumers of the same input closer together.
            footprint = h * w * c * (max(a.element_size() for a in (q, k, v)) + 2)
            l2_size = getattr(torch.cuda.get_device_properties(q.device), "L2_cache_size", 0)
            if l2_size and footprint > l2_size * 3 // 4:
                band = 64
        grid = (band * 2, triton.cdiv(tiles, band)) if band else (tiles, 2)
        _qkv_kernel[(*grid, b * t * 3)](
            q, k, v, *(a.contiguous() for a in (*weights, *biases)), *outputs, h, w, band
        )
    return outputs


project_qkv = torch.library.custom_op("wangp_obssplat::rvrt_guided_project", mutates_args=(), device_types="cuda")(
    _project_qkv
)


@project_qkv.register_fake
def _(q, k, v, weights, biases):
    return _projection_outputs(q)


@triton.jit
def _padded_bilinear(X, xf, yf, H: tl.constexpr, W: tl.constexpr, CLAMPED: tl.constexpr):
    # Only private spatial tiles are guaranteed to come directly from the
    # clamping projection above. The standalone sampler accepts arbitrary grids.
    if not CLAMPED:
        xf = tl.minimum(tl.maximum(xf, -1.0), W)
        yf = tl.minimum(tl.maximum(yf, -1.0), H)
    xx = tl.floor(xf)
    yy = tl.floor(yf)
    ax = xf - xx
    ay = yf - yy
    index = (yy.to(tl.int32) + 1) * (W + 3) + xx.to(tl.int32) + 1
    addr = X + index[:, None] * 32 + tl.arange(0, 32)[None, :]
    val = tl.full((xf.shape[0], 32), 0.0, tl.float32)
    for dy in tl.static_range(2):
        for dx in tl.static_range(2):
            corner = tl.load(addr + (dy * (W + 3) + dx) * 32).to(tl.float32)
            val += corner * ((ay if dy else 1.0 - ay) * (ax if dx else 1.0 - ax))[:, None]
    return val


@triton.jit
def _sample_kernel(
    Q,
    K,
    V,
    POS,
    O,
    H: tl.constexpr,
    W: tl.constexpr,
    HEADS: tl.constexpr,
    P: tl.constexpr,
    TW: tl.constexpr = 0,
    START=0,
    UNROLL: tl.constexpr = 1,
):
    frame = tl.program_id(2).to(tl.int64)
    hw: tl.constexpr = H * W
    # The grouped path offsets Q/O to the first head of this panel.
    c: tl.constexpr = 256
    if TW:
        # Consecutive CTAs gather from nearby parts of the same K/V plane.
        tl.static_assert(P == 64)
        tile = tl.program_id(0)
        hd = tl.program_id(1)
        lane = tl.arange(0, P)
    else:
        hd = tl.program_id(0)
        tile = tl.program_id(1) // (64 // P)
        lane = tl.program_id(1) % (64 // P) * P + tl.arange(0, P)
    pix, valid = _tile_pixels(tile + START, lane, H, W, TW)
    base = frame * hw * c + pix[:, None] * c
    idx = hd * 32 + tl.arange(0, 32)
    q = tl.load(Q + base + idx[None, :], valid[:, None], other=0.0).to(tl.float32) * (32**-0.5)
    score = tl.full((P,), -float("inf"), tl.float32)
    acc = tl.full((P, 32), 0.0, tl.float32)
    denom = tl.full((P,), 0.0, tl.float32)
    for t in tl.static_range(2):
        src = frame ^ t
        if not TW:
            pos = POS + ((frame * tl.cdiv(hw, 64) + tile) * 2 + t) * (2 * HEADS * 9 * 2 * 64)
        for tap in tl.range(9, loop_unroll_factor=UNROLL):
            for kv in tl.static_range(2):
                if TW:
                    group = (t * 2 + kv) * HEADS + hd
                    addr = POS + _spatial_offset(frame, tile, group, tap, HEADS) + lane
                else:
                    addr = pos + ((kv * HEADS + hd) * 9 + tap) * 2 * 64 + lane
                xx = tl.load(addr)
                yy = tl.load(addr + 64)
                sample = _padded_bilinear(
                    (K if kv == 0 else V) + (src * HEADS + hd) * ((H + 3) * (W + 3) * 32),
                    xx,
                    yy,
                    H,
                    W,
                    TW > 0,
                )
                if kv == 0:
                    logit = tl.sum(q * sample, 1)
                    m = tl.maximum(score, logit)
                    a = tl.exp(score - m)
                    b = tl.exp(logit - m)
                    denom = denom * a + b
                    score = m
                else:
                    acc = acc * a[:, None] + sample * b[:, None]
    tl.store(O + base + idx[None, :], acc / denom[:, None], valid[:, None])


def _guided_sample(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    b, t, h, w, c = q.shape
    tiles = triton.cdiv(h * w, 64)
    if (
        t != 2
        or c != 256
        or k.shape != (b, t, 8, h + 3, w + 3, 32)
        or v.shape != k.shape
        or positions.shape != (b, t, tiles, 2, 16, 9, 2, 64)
        or any(a.device != q.device for a in (k, v, positions))
        or positions.dtype != torch.float32
        or not (q.dtype == k.dtype == v.dtype == torch.bfloat16)
    ):
        raise ValueError("expected two projected BF16 frames and FP32 sampling positions")
    out = q.new_empty(q.shape)
    with torch.cuda.device(q.device):
        _sample_kernel[(8, tiles, b * t)](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            positions.contiguous(),
            out,
            h,
            w,
            8,
            64,
            num_warps=8,
        )
    return out


guided_sample = torch.library.custom_op("wangp_obssplat::rvrt_guided_sample", mutates_args=(), device_types="cuda")(
    _guided_sample
)


@guided_sample.register_fake
def _(q, k, v, positions):
    return q.new_empty(q.shape)


def _spatial_sample(q, k, v, hidden, weight, bias, f1, f2, residue, need_mean, panels=None):
    """Project and consume private 16x4 position tiles in the same stream.

    Full-width projections and four-head panels use the same position
    budget. A half-width panel can cover twice as many spatial tiles in
    one launch. The final, shorter band has the launch grid's tap stride.
    """
    b, t, h, w, _ = q.shape
    width = 16
    tiles = triton.cdiv(h, 64 // width) * triton.cdiv(w, width)
    capability = torch.cuda.get_device_capability(q.device)
    ada = capability in ((8, 0), (8, 6), (8, 9))
    band = {(8, 0): 512, (8, 6): 160, (8, 9): 80}.get(capability, 136)
    heads = k.shape[2]
    step = max(1, min(tiles, band * (8 // heads) // max(1, b)))
    # Round the filter once per call rather than in each projection tile.
    args, m1, m2 = _position_inputs(hidden, weight.bfloat16(), bias, f1, f2, need_mean)
    scratch = _spatial_workspace(hidden, step, heads)
    # Every query row is consumed exactly once. Only K/V need to remain
    # accessible across the entire image. Refill their planes per head panel.
    out = q
    for first in range(0, 8, heads):
        panel = q[..., first * 32:(first + heads) * 32]
        if panels is not None:
            inputs, weights, biases = panels
            start_row = first * 32
            params = [x[start_row:start_row + heads * 32] for x in (*weights, *biases)]
            _qkv_kernel[(triton.cdiv((h + 3) * (w + 3), 64), 1, b * t * 3)](
                *inputs, *params, panel, k, v, h, w, 0, heads * 32
            )
        for start in range(0, tiles, step):
            count = min(step, tiles - start)
            if ada and need_mean:
                _ada_positions[(count, 8, b * t)](
                    *args, scratch, m1, m2, h, w, residue, width, start, num_warps=4, enable_fp_fusion=False
                )
            else:
                _write_positions(args, scratch, m1, m2, residue, need_mean, width, start, count, heads, first)
            _sample_kernel[(count, heads, b * t)](
                panel, k, v, scratch, panel, h, w, heads, 64, width, start, UNROLL=9 if ada else 1, num_warps=8
            )
    torch.autograd.graph.increment_version(out)
    return (out, m1.sum(2), m2.sum(2)) if need_mean else (out, m1, m2)


def guided_output_reference(x, weights, biases):
    with torch.autocast(x.device.type, enabled=False):

        def linear(a, i):
            return F.linear(a, weights[i].bfloat16(), biases[i].bfloat16())

        skip = linear(x, 0)
        return skip + linear(F.gelu(linear(skip, 1), approximate="tanh"), 2)


def _guided_output(
    x: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor], *, reuse: bool = False
) -> torch.Tensor:
    """Output projection, GELU MLP, and skip. Each linear output rounds to BF16."""
    channels = (256, 128, 256, 128)
    if x.shape[-1] != 256 or x.dtype != torch.bfloat16 or len(weights) != 3 or len(biases) != 3:
        raise ValueError("invalid guided output projection inputs")
    rows = x.numel() // 256
    v = x.contiguous()
    skip = None
    with torch.cuda.device(x.device):
        for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
            ic, oc = channels[i : i + 2]
            if w.shape != (oc, ic) or b.shape != (oc,) or not (w.device == b.device == x.device):
                raise ValueError("guided output: mismatched projection shape/device")
        from postprocessing.obssplat.core.utils.triton_compat import gluon_supported

        if (
            gluon_supported()
            and torch.cuda.get_device_capability(x.device) in ((8, 0), (8, 6), (8, 9), (12, 0))
            and rows < (1 << 23)
        ):
            try:
                from postprocessing.obssplat.core.models.encoders.rvrt.guided_sm120 import project_output
            except (ImportError, AttributeError):  # Triton versions without Gluon warp MMA
                pass
            else:
                return project_output(v, weights, biases)
        for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
            ic, oc = channels[i : i + 2]
            # Inside guided_alignment the sampled tensor belongs to this
            # call. FC1 can reuse it after the first projection. FC2 reads
            # and replaces exactly the skip rows owned by its program.
            if reuse and i == 1:
                out = x
            elif reuse and i == 2:
                out = skip
            else:
                out = x.new_empty((*x.shape[:-1], oc))
            _project_kernel[(triton.cdiv(rows, 64), oc // 128, 1)](
                v,
                w.contiguous(),
                b.contiguous(),
                out,
                1,
                rows,
                ic,
                oc,
                64,
                128,
                128,
                False,
                skip if i == 2 else None,
                i == 1,
            )
            if reuse and i:
                torch.autograd.graph.increment_version(out)
            if i == 0:
                skip = out
            v = out
    return v


@torch.library.custom_op("wangp_obssplat::rvrt_guided_output", mutates_args=(), device_types="cuda")
def guided_output(x: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> torch.Tensor:
    return _guided_output(x, weights, biases)


@guided_output.register_fake
def _(x, weights, biases):
    return x.new_empty((*x.shape[:-1], 128))


def guided_alignment_reference(hidden, q, k, v, f1, f2, weights, biases, residue, need_mean):
    """Reference for alignment from the offset features."""
    pos, mean1, mean2 = guided_positions_reference(hidden, weights[0], biases[0], f1, f2, residue, need_mean)
    query, key, value = project_qkv_reference(q, k, v, weights[1:4], biases[1:4])
    sample = guided_sample_reference(query, key, value, pos)
    return guided_output_reference(sample, weights[4:], biases[4:]), mean1, mean2


@torch.library.custom_op("wangp_obssplat::rvrt_guided_alignment", mutates_args=(), device_types="cuda")
def guided_alignment(
    hidden: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    f1: torch.Tensor,
    f2: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    residue: float,
    need_mean: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-frame alignment. Keep the tile-local intermediates within a single dispatch."""
    b, t, h, w, _ = q.shape
    if (
        len(weights) != 7
        or len(biases) != 7
        or hidden.shape != (b, t, h, w, 64)
        or any(a.device != q.device for a in (hidden, k, v, f1, f2, *weights, *biases))
    ):
        raise ValueError("incompatible guided alignment inputs or parameters")
    with torch.cuda.device(q.device):
        capability = torch.cuda.get_device_capability(q.device)
        if capability in ((8, 0), (8, 6), (8, 9), (12, 0)):
            panels = None
            if capability == (12, 0):
                _check_projections(q, k, v, weights[1:4], biases[1:4])
                query, key, value = _projection_outputs(q, 4)
                panels = (
                    (q, k, v),
                    [a.bfloat16().contiguous() for a in weights[1:4]],
                    [a.contiguous() for a in biases[1:4]],
                )
            else:
                query, key, value = _project_qkv(q, k, v, weights[1:4], biases[1:4])
            sampled, mean1, mean2 = _spatial_sample(
                query, key, value, hidden, weights[0], biases[0], f1, f2, residue, need_mean, panels
            )
        else:
            pos, mean1, mean2 = _guided_positions(hidden, weights[0], biases[0], f1, f2, residue, need_mean)
            query, key, value = _project_qkv(q, k, v, weights[1:4], biases[1:4])
            sampled = _guided_sample(query, key, value, pos)
            del pos
        del query, key, value
        return _guided_output(sampled, weights[4:], biases[4:], reuse=True), mean1, mean2


@guided_alignment.register_fake
def _(hidden, q, k, v, f1, f2, weights, biases, residue, need_mean):
    shape = f1.shape if need_mean else (0,)
    return q.new_empty(q.shape, dtype=torch.bfloat16), f1.new_empty(shape), f2.new_empty(shape)
