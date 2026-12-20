# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Inference-only splat blur directly into the ×4 decoder's source-token layout.

Starting at the horizontal blur grid, one program evaluates the vertical blur and
normalization for neighbouring 4×4 blocks, then packs its features directly in token order.
The only FP32 HR output needed by inference is the three-channel RGB map.
The PyTorch equivalent is ``tokens_reference``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from postprocessing.obssplat.core.models.fusion import LOG_COVERAGE_RANGE, source_tokens
from postprocessing.obssplat.core.models.splat import kernels, reference


@triton.jit
def _blur_tokens(
    grid, tok, rgb, taps, dt, H, W, eps, lo, hi,
    C: tl.constexpr, RGB: tl.constexpr, CP: tl.constexpr, BW: tl.constexpr, PACKED: tl.constexpr = False,
    GATHER: tl.constexpr = False, RESET=None,
):  # fmt: skip
    if RESET is not None:
        # The horizontal kernel finished reading the scatter scratch. Zero
        # the full active prefix, including the halo, for reuse by the next
        # band. The remainder was cleared by the preceding wider band.
        rows = tl.num_programs(1).to(tl.int64)
        blocks = tl.num_programs(0) * rows
        block = (tl.program_id(2) * rows + tl.program_id(1)) * tl.num_programs(0) + tl.program_id(0)
        count = (rows * 4 + 6) * (4 * W + 6) * (C + 1) * 2
        for start in range(block * 1024, count, 2 * blocks * 1024):
            offsets = start + tl.arange(0, 1024)
            tl.store(RESET + offsets, 0.0, offsets < count)
    b = tl.program_id(2).to(tl.int64)
    y = tl.program_id(1)
    x = tl.program_id(0) * BW + tl.arange(0, BW)
    ch = tl.arange(0, CP)
    h4 = 4 * H
    w4 = 4 * W
    k = tl.arange(0, CP * 4)
    stride = w4 * (C + 1)
    CT: tl.constexpr = (C + 1) * 16 + 8
    pix = ((b * H + y) * W + x) * CT
    row = grid + (((b * (h4 + 6) + y * 4) * W + x) * ((C + 1) * 4))[:, None] + k[None, :]
    mask = (x < W)[:, None] & (k < (C + 1) * 4)[None, :]
    # Four adjacent vertical windows span ten input rows. Keep their six
    # overlapping rows in registers rather than issuing 28 independent loads.
    a0 = tl.load(row + 0 * stride, mask, 0.0)
    a1 = tl.load(row + 1 * stride, mask, 0.0)
    a2 = tl.load(row + 2 * stride, mask, 0.0)
    a3 = tl.load(row + 3 * stride, mask, 0.0)
    a4 = tl.load(row + 4 * stride, mask, 0.0)
    a5 = tl.load(row + 5 * stride, mask, 0.0)
    for sy in tl.static_range(4):
        a6 = tl.load(row + (sy + 6) * stride, mask, 0.0)
        a = (
            tl.load(taps) * a0
            + tl.load(taps + 1) * a1
            + tl.load(taps + 2) * a2
            + tl.load(taps + 3) * a3
            + tl.load(taps + 4) * a4
            + tl.load(taps + 5) * a5
            + tl.load(taps + 6) * a6
        )
        a0, a1, a2, a3, a4, a5 = a1, a2, a3, a4, a5, a6
        vals = tl.reshape(a, (BW, CP, 4))
        if GATHER:
            # Each pixel ends with four adjacent coverage values. Select the
            # four lanes directly rather than reducing masked channels.
            idx = tl.full((BW, 4), C * 4, tl.int32) + tl.arange(0, 4)[None, :]
            cov = tl.gather(a, idx, axis=1) + eps
        else:
            cov = tl.sum(tl.where(ch[None, :, None] == C, vals, 0.0), 1) + eps
        v = vals / cov[:, None, :]
        offset = (((b * 3 + k // 4 - RGB) * h4 + y * 4 + sy) * w4 + k % 4)[None, :] + (x * 4)[:, None]
        if PACKED:
            offset = (((b * H + y) * W + x) * 48)[:, None] + ((k // 4 - RGB) * 16 + sy * 4 + k % 4)[None, :]
        tl.store(
            rgb + offset,
            tl.reshape(v, (BW, CP * 4)),
            (x < W)[:, None] & ((k // 4 >= RGB) & (k // 4 < RGB + 3))[None, :],
        )
        lc = tl.minimum(tl.maximum(tl.log(cov), lo, tl.PropagateNan.ALL), hi, tl.PropagateNan.ALL)
        v = tl.where(ch[None, :, None] == C, lc[:, None, :], v).to(tl.bfloat16)
        # In the packed route, each sub-row writes a contiguous channel span.
        offset = sy * (C + 1) * 4 + k if PACKED else k // 4 * 16 + sy * 4 + k % 4
        tl.store(tok + pix[:, None] + offset[None, :], tl.reshape(v, (BW, CP * 4)), mask)
    pad = tl.arange(0, 8)
    tl.store(
        tok + pix[:, None] + CT - 8 + pad[None, :],
        tl.where(pad == 0, tl.load(dt + b), 0.0)[None, :],
        (x < W)[:, None],
    )


def tokens_reference(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    dt: torch.Tensor,
    h: int,
    w: int,
    rgb_start: int,
    packed_pair: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference, including the padding channels of the first convolution."""
    maps, lc = reference.splat(payload, pos, weight, (h * 4, w * 4))
    maps, lc = (x.unflatten(0, dt.shape) for x in (maps, lc))
    tokens = source_tokens(maps, lc, dt, 4, True).bfloat16()
    tokens = F.pad(tokens, (0, 0, 0, 0, 0, -tokens.shape[1] % 8))
    rgb = maps[:, :, rgb_start : rgb_start + 3]
    if packed_pair:
        feats = tokens[:, :-8].unflatten(1, (-1, 4, 4)).transpose(1, 2).flatten(1, 3)
        tokens = torch.cat((feats, tokens[:, -8:]), 1)
        rgb = (
            F.pixel_unshuffle(rgb.flatten(0, 1), 4)
            .permute(0, 2, 3, 1)
            .reshape(*dt.shape, h, w, 3, 16)
            .contiguous()
        )
    return tokens, rgb


def _outputs(payload, dt, h, w, packed_pair):
    bn, _, c = payload.shape
    ct = (c + 1) * 16 + 8
    tokens = torch.empty(
        (bn, ct, h, w), dtype=torch.bfloat16, device=payload.device, memory_format=torch.channels_last
    )
    return tokens, payload.new_empty(
        (*dt.shape, h, w, 3, 16) if packed_pair else (*dt.shape, 3, 4 * h, 4 * w), dtype=torch.float32
    )


@torch.library.custom_op("wangp_obssplat::splat_source_tokens", mutates_args=())
def splat_source_tokens(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    dt: torch.Tensor,
    h: int,
    w: int,
    rgb_start: int,
    packed_pair: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    reference._check(payload, pos, weight)
    bn, _, c = payload.shape
    if dt.ndim != 2 or dt.numel() != bn or not 0 <= rgb_start <= c - 3:
        raise ValueError("invalid source batch or RGB slice")
    if pos.dtype != torch.float32 or weight.dtype != torch.float32 or dt.dtype != torch.float32:
        raise TypeError("splat geometry, weights and temporal distances must be float32")
    t, taps = kernels._scatter_horizontal(payload, pos, weight, h * 4, w * 4, reference.SIGMA, subpixels=True)
    tokens, rgb = _outputs(payload, dt, h, w, packed_pair)
    block_width = 4
    _blur_tokens[(triton.cdiv(w, block_width), h, bn)](
        t,
        tokens,
        rgb,
        taps,
        dt.contiguous(),
        h,
        w,
        1e-6,
        *LOG_COVERAGE_RANGE,
        C=c,
        RGB=rgb_start,
        CP=triton.next_power_of_2(c + 1),
        BW=block_width,
        PACKED=packed_pair,
        num_warps=2,
    )
    return tokens, rgb


@splat_source_tokens.register_fake
def _(payload, pos, weight, dt, h, w, rgb_start, packed_pair=False):
    return _outputs(payload, dt, h, w, packed_pair)
