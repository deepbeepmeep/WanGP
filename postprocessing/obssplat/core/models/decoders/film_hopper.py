# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Direct 3×3 FiLM convolutions with architecture-specific tile loaders.

The registered ops share parameter checks and scratch management between
the Hopper kernel here and the warp-level kernels in film_ada and film_sm120.
On Hopper a CTA owns 128 flattened output pixels and all 192 output channels. Two
warpgroups process adjacent bands of 64 pixels, sharing filter tiles for
128 and 64 output channels. Only direct BF16
products are used, accumulating into FP32 over the 3×3×192 receptive field.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    NVMMADistributedLayout,
    NVMMASharedLayout,
    SliceLayout,
)
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma, warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor, TensorDescriptorIm2Col


@gluon.jit
def _load(A, W, V, ab, wb, vb, bar, b, y, x, stage: gl.constexpr, step: gl.constexpr):
    tap = step // 3
    k = step % 3 * 64
    mbarrier.expect(bar, (128 + 192) * 64 * 2)
    tma.async_load_im2col(
        A, [b, y - 1, x - 1, k], [(tap // 3).to(gl.int16), (tap % 3).to(gl.int16)], bar, ab.index(stage)
    )
    tma.async_load(W, [0, tap * 192 + k], bar, wb.index(stage))
    tma.async_load(V, [128, tap * 192 + k], bar, vb.index(stage))


@gluon.jit
def _store(
    acc,
    BIAS,
    OPERAND,
    OUT,
    b,
    m,
    H: gl.constexpr,
    WIDTH: gl.constexpr,
    MODULATE: gl.constexpr,
    OFFSET: gl.constexpr,
    N: gl.constexpr,
):
    L: gl.constexpr = BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    r = m + gl.arange(0, 128, layout=gl.constexpr(SliceLayout(1, L)))
    ch = OFFSET + gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, L)))
    value = gl.convert_layout(acc, L).to(gl.bfloat16).to(gl.float32)
    value = (
        (value + gl.load(BIAS + ch).to(gl.bfloat16).to(gl.float32)[None, :]).to(gl.bfloat16).to(gl.float32)
    )
    address = ((b.to(gl.int64) * H * WIDTH + r) * 192)[:, None] + ch[None, :]
    if MODULATE:
        gamma = gl.load(OPERAND + b * 384 + ch).to(gl.float32)
        beta = gl.load(OPERAND + b * 384 + 192 + ch).to(gl.float32)
        scale = (1.0 + gamma).to(gl.bfloat16).to(gl.float32)
        value = (value * scale[None, :]).to(gl.bfloat16).to(gl.float32) + beta[None, :]
        value = gl.where(value < 0.0, 0.0, value)
    else:
        value += gl.load(OPERAND + address, (r < H * WIDTH)[:, None], 0.0).to(gl.float32)
    gl.store(OUT + address, value, (r < H * WIDTH)[:, None])


@gluon.jit
def _conv(
    A,
    WF,
    BIAS,
    OPERAND,
    OUT,
    H: gl.constexpr,
    WIDTH: gl.constexpr,
    MODULATE: gl.constexpr,
    STAGES: gl.constexpr = 2,
    LAG: gl.constexpr = False,
):
    # LAG keeps one step's MMAs in flight: the slot of the previous step is refilled once
    # it retires, with STAGES - 1 loads ahead. The products and their order are unchanged.
    b = gl.program_id(1)
    m = gl.program_id(0) * 128
    y, x = m // WIDTH, m % WIDTH
    W, V = WF
    # Both warpgroups see the same filter slab; only their im2col rows differ.
    ab = gl.allocate_shared_memory(gl.bfloat16, (STAGES, 128, 64), A.layout)
    wb = gl.allocate_shared_memory(gl.bfloat16, (STAGES, 128, 64), W.layout)
    vb = gl.allocate_shared_memory(gl.bfloat16, (STAGES, 64, 64), V.layout)
    bars = mbarrier.allocate_mbarrier(STAGES)
    for i in gl.static_range(STAGES):
        mbarrier.init(bars.index(i), count=1)
        _load(A, W, V, ab, wb, vb, bars.index(i), b, y, x, i, i)
    ML: gl.constexpr = NVMMADistributedLayout(version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, 128, 16])
    MS: gl.constexpr = NVMMADistributedLayout(version=[3, 0], warps_per_cta=[8, 1], instr_shape=[16, 64, 16])
    acc = gl.full((128, 128), 0, gl.float32, layout=gl.constexpr(ML))
    tail = gl.full((128, 64), 0, gl.float32, layout=gl.constexpr(MS))
    for ik in gl.static_range(27):
        slot = ik % STAGES
        mbarrier.wait(bars.index(slot), ik // STAGES % 2)
        a = ab.index(slot)
        acc = warpgroup_mma(a, wb.index(slot).permute((1, 0)), acc, precision="ieee", is_async=True)
        tail = warpgroup_mma(a, vb.index(slot).permute((1, 0)), tail, precision="ieee", is_async=True)
        if LAG:
            if ik >= 1:
                acc, tail = warpgroup_mma_wait(2, deps=[acc, tail])
                prev = (ik - 1) % STAGES
                if ik - 1 + STAGES < 27:
                    _load(A, W, V, ab, wb, vb, bars.index(prev), b, y, x, prev, ik - 1 + STAGES)
        else:
            acc, tail = warpgroup_mma_wait(0, deps=[acc, tail])
            if ik + STAGES < 27:
                _load(A, W, V, ab, wb, vb, bars.index(slot), b, y, x, slot, ik + STAGES)
    acc, tail = warpgroup_mma_wait(0, deps=[acc, tail])
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bars.index(i))
    _store(acc, BIAS, OPERAND, OUT, b, m, H, WIDTH, MODULATE, 0, 128)
    _store(tail, BIAS, OPERAND, OUT, b, m, H, WIDTH, MODULATE, 128, 64)


def _pipeline(h: int, w: int, modulate: bool) -> tuple[int, bool]:
    """(stages, lagged retirement). Residual convolutions reload their skip operand after the
    main loop and gain from a deeper, lagged pipeline at every size; FiLM-modulated ones only on
    large frames, where fewer, longer-lived CTAs amortize the single CTA per SM."""
    if not modulate or h * w >= 1 << 17:
        return 4, True
    return 2, False


def _image(x, rows=128, k=64):
    if k is None:  # Ada uses pointer loads, not a TMA descriptor.
        return x
    # Position starts at -1 and ends at size - 2 in both spatial dimensions.
    nhwc = x.permute(0, 2, 3, 1)
    # A singleton axis can have any stride even on a contiguous tensor.
    # Canonicalize those strides for the descriptor without copying data.
    nhwc = nhwc.view(-1).view(nhwc.shape)
    return TensorDescriptorIm2Col.from_tensor(
        nhwc,
        [rows, k],
        NVMMASharedLayout(k * 2, 16, 2),
        pixel_box_lower_corner=[-1, -1],
        pixel_box_upper_corner=[-1, -1],
    )


def _filter(weight, k=64):
    filt = (
        weight.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
        .permute(0, 2, 3, 1)
        .reshape(192, 9 * 192)
    )
    if filt.data_ptr() % 16:
        filt = filt.clone()
    if k is None:
        return filt
    return tuple(
        TensorDescriptor.from_tensor(filt, [n, k], NVMMASharedLayout(k * 2, 16, 2)) for n in (128, 64)
    )


def _tile(device):
    capability = torch.cuda.get_device_capability(device)
    if capability in ((8, 0), (8, 6), (8, 9)):
        return 64, None
    if capability == (12, 0):
        return 64, 32
    return 128, 64


def _launch(tile, image, weight, bias, operand, out, modulate):
    rows, k = tile
    n, _, h, w = out.shape
    args = (image, _filter(weight, k), bias.contiguous(), operand, out, h, w, modulate)
    if k is None:
        capability = torch.cuda.get_device_capability(out.device)
        wide_sm80 = capability == (8, 0)
        wide_sm86 = capability == (8, 6) and n * h * w >= 500_000
        if wide_sm80 or wide_sm86:
            from postprocessing.obssplat.core.models.decoders.film_ada import conv_wide

            # On sm_80 (164 KiB SMEM), K=64 (120 KiB) wins on smaller spatial grids while K=32 (60 KiB,
            # 2 CTAs/SM) hides HBM latency better on large 480x480 tiles and fits sm_86 (100 KiB SMEM).
            amp_k = 64 if wide_sm80 and h * w < 120_000 else 32
            conv_wide[(triton.cdiv(h * w, 128), n)](*args, out.numel() > (1 << 31), amp_k, num_warps=8)
            return
        from postprocessing.obssplat.core.models.decoders.film_ada import conv

        conv[(triton.cdiv(h * w, rows), n)](*args, out.numel() > (1 << 31), num_warps=4)
    elif k == 32:
        from postprocessing.obssplat.core.models.decoders.film_sm120 import conv

        conv[(triton.cdiv(h * w, rows), n)](*args, num_warps=4)
    else:
        _conv[(triton.cdiv(h * w, rows), n)](*args, *_pipeline(h, w, modulate), num_warps=8)


def conv_reference(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, operand: torch.Tensor, modulate: bool
) -> torch.Tensor:
    from postprocessing.obssplat.core.models.decoders.film import epilogue_reference

    with torch.autocast(x.device.type, enabled=False):
        return epilogue_reference(F.conv2d(x, weight.bfloat16(), padding=1), bias, operand, modulate)


@torch.library.custom_op("wangp_obssplat::film_conv_hopper", mutates_args=(), device_types="cuda")
def film_conv(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, operand: torch.Tensor, modulate: bool
) -> torch.Tensor:
    n, c, h, w = x.shape
    if (
        c != 192
        or x.dtype != torch.bfloat16
        or not x.is_contiguous(memory_format=torch.channels_last)
        or weight.shape != (c, c, 3, 3)
        or weight.dtype not in (torch.float32, torch.bfloat16)
        or bias.shape != (c,)
        or bias.dtype != torch.float32
        or operand.shape != ((n, 2 * c) if modulate else x.shape)
        or operand.dtype != x.dtype
        or any(t.device != x.device for t in (weight, bias, operand))
    ):
        raise ValueError("invalid width-192 FiLM convolution")
    operand = operand.contiguous() if modulate else operand.contiguous(memory_format=torch.channels_last)
    out = torch.empty_like(x, memory_format=torch.channels_last)
    with torch.cuda.device(x.device):
        if x.data_ptr() % 16:
            x = x.clone(memory_format=torch.channels_last)
        tile = _tile(x.device)
        _launch(tile, _image(x, *tile), weight, bias, operand, out, modulate)
    return out


@film_conv.register_fake
def _(x, weight, bias, operand, modulate):
    return torch.empty_like(x, memory_format=torch.channels_last)


def stack_reference(x, cond, weights, biases, film_weights, film_biases):
    with torch.autocast(x.device.type, enabled=False):
        for i, (w, b) in enumerate(zip(film_weights, film_biases, strict=True)):
            film = F.linear(cond, w.bfloat16(), b.bfloat16())
            h = conv_reference(x, weights[2 * i], biases[2 * i], film, True)
            x = conv_reference(h, weights[2 * i + 1], biases[2 * i + 1], x, False)
    return x


@torch.library.custom_op("wangp_obssplat::film_stack", mutates_args=(), device_types="cuda")
def film_stack(
    x: torch.Tensor,
    cond: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    film_weights: list[torch.Tensor],
    film_biases: list[torch.Tensor],
) -> torch.Tensor:
    """Execute the residual stack with private storage for h and the updated skip."""
    n, c, h, w = x.shape
    count = len(film_weights)
    params = (*weights, *biases, *film_weights, *film_biases)
    if (
        c != 192
        or not count
        or len(weights) != 2 * count
        or len(biases) != len(weights)
        or len(film_biases) != count
        or cond.ndim != 2
        or cond.shape[0] != n
        or x.dtype != torch.bfloat16
        or cond.dtype != x.dtype
        or cond.device != x.device
        or not x.is_contiguous(memory_format=torch.channels_last)
        or any(t.shape != (c, c, 3, 3) for t in weights)
        or any(t.shape != (c,) for t in biases)
        or any(t.shape != (2 * c, cond.shape[1]) for t in film_weights)
        or any(t.shape != (2 * c,) for t in film_biases)
        or any(t.device != x.device or t.dtype != torch.float32 for t in params)
    ):
        raise ValueError("invalid FiLM block stack parameters")
    with torch.cuda.device(x.device):
        if x.data_ptr() % 16:
            x = x.clone(memory_format=torch.channels_last)
        hidden = torch.empty_like(x, memory_format=torch.channels_last)
        out = torch.empty_like(hidden)
        tile = _tile(x.device)
        initial, inner, skip = (_image(t, *tile) for t in (x, hidden, out))
        with torch.autocast(x.device.type, enabled=False):
            coeff = F.linear(cond, torch.cat(film_weights).bfloat16(), torch.cat(film_biases).bfloat16())
        coeff = coeff.reshape(n, count, 2 * c).transpose(0, 1).contiguous()
        for i in range(count):
            _launch(tile, initial if i == 0 else skip, weights[2 * i], biases[2 * i], coeff[i], hidden, True)
            # The neighbor loads are all from hidden. The skip is pointwise,
            # so each CTA can overwrite its own complete rows of private out.
            _launch(tile, inner, weights[2 * i + 1], biases[2 * i + 1], x if i == 0 else out, out, False)
    return out


@film_stack.register_fake
def _(x, cond, weights, biases, film_weights, film_biases):
    return torch.empty_like(x, memory_format=torch.channels_last)
