# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Input convolution over separately stored BF16 feature planes.

A CTA owns 128 pixels × 128 output channels. Three TMA stages stream each
spatial tap in strips of 64 channels on Hopper or 32 channels on sm_120,
accumulating across all input planes.
Bit i of ``flips`` selects the within-clip frame reversal for plane i.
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
def _load(X, W, aa, bb, bars, n, y, x, plane, i: gl.constexpr, S: gl.constexpr, BM: gl.constexpr):
    s = i % S
    k = (i % 2) * 64
    tap = i // 2 % 9
    bar = bars.index(s)
    mbarrier.expect(bar, (BM + 128) * 64 * 2)
    tma.async_load_im2col(
        X, [n, y - 1, x - 1, k], [(tap // 3).to(gl.int16), (tap % 3).to(gl.int16)], bar, aa.index(s)
    )
    tma.async_load(W, [0, (plane * 18 + i) * 64], bar, bb.index(s))


@gluon.jit
def _conv(
    X,
    W,
    B,
    Y,
    H,
    WIDTH,
    BR: gl.constexpr,
    D: gl.constexpr,
    FLIPS: gl.constexpr,
    BM: gl.constexpr,
    S: gl.constexpr,
    A: gl.constexpr,
    NW: gl.constexpr,
):
    p = gl.program_id(0) * BM
    n = gl.program_id(1)
    rev = n // D * D + (D - 1 - n % D)
    y, x = p // WIDTH, p % WIDTH
    iters: gl.constexpr = 18
    aa = gl.allocate_shared_memory(gl.bfloat16, (S, BM, 64), X.layout)
    bb = gl.allocate_shared_memory(gl.bfloat16, (S, 128, 64), W.layout)
    bars = mbarrier.allocate_mbarrier(S)
    for i in gl.static_range(S):
        mbarrier.init(bars.index(i), count=1)
    ML: gl.constexpr = NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 128, 16]
    )
    acc = gl.full((BM, 128), 0, gl.float32, layout=gl.constexpr(ML))
    for plane in range(BR):
        nf = gl.where(((FLIPS >> plane) & 1) != 0, rev, n) + plane * gl.num_programs(1)
        for i in gl.static_range(S):
            _load(X, W, aa, bb, bars, nf, y, x, plane, i, S, BM)
        for i in gl.static_range(iters):
            s = i % S
            mbarrier.wait(bars.index(s), (i // S + plane * (18 // S)) % 2)
            acc = warpgroup_mma(
                aa.index(s), bb.index(s).permute((1, 0)), acc, precision="ieee", is_async=True
            )
            if i >= A:
                acc = warpgroup_mma_wait(A, deps=[acc])
                j = i + S - A
                if j < iters:
                    _load(X, W, aa, bb, bars, nf, y, x, plane, j, S, BM)
        if A:
            acc = warpgroup_mma_wait(0, deps=[acc])
    for i in gl.static_range(S):
        mbarrier.invalidate(bars.index(i))
    L: gl.constexpr = BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    r = p + gl.arange(0, BM, layout=gl.constexpr(SliceLayout(1, L)))
    c = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, L)))
    val = gl.convert_layout(acc, L).to(gl.bfloat16).to(gl.float32)
    if B is not None:
        val += gl.load(B + c).to(gl.bfloat16).to(gl.float32)[None, :]
    gl.store(
        Y + ((n.to(gl.int64) * H * WIDTH + r) * 128)[:, None] + c[None, :], val, (r < H * WIDTH)[:, None]
    )


def planes_reference(planes, weight, bias, d, flips):
    xs = [
        p.unflatten(0, (-1, d)).flip(1).flatten(0, 1) if (flips >> i) & 1 else p
        for i, p in enumerate(planes.unbind(0))
    ]
    x = torch.cat(xs, -1)
    with torch.autocast(planes.device.type, enabled=False):
        return F.conv2d(
            x.permute(0, 3, 1, 2), weight.bfloat16(), bias.bfloat16() if bias is not None else None, padding=1
        ).permute(0, 2, 3, 1)


@torch.library.custom_op("wangp_obssplat::rvrt_plane_conv", mutates_args=(), device_types="cuda")
def convolve(
    planes: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, d: int, flips: int
) -> torch.Tensor:
    """Read the 128 channels of each earlier branch from its own bank of images."""
    k, n, h, w, c = planes.shape
    capability = torch.cuda.get_device_capability(planes.device)
    ada = capability in ((8, 0), (8, 6), (8, 9))
    # A temporal slice of the original bank leaves a gap between planes.
    cropped = ada and k > 0 and planes[0].is_contiguous() and planes.stride(0) % 8 == 0
    if (
        c != 128
        or not (planes.is_contiguous() or cropped)
        or planes.dtype != torch.bfloat16
        or not 1 <= k <= 5
        or weight.shape != (128, k * 128, 3, 3)
        or weight.device != planes.device
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or d < 1
        or n % d
        or (
            bias is not None
            and (bias.shape != (128,) or bias.device != planes.device or not bias.is_contiguous())
        )
    ):
        raise ValueError("expected 128-channel contiguous BF16 planes and matching convolution parameters")
    sm120 = capability == (12, 0)
    if not planes.numel() or planes.data_ptr() % 16 or (capability[0] != 9 and not sm120 and not ada):
        return planes_reference(planes, weight, bias, d, flips)
    packed = (
        weight.reshape(128, k, 128, 3, 3)
        .permute(0, 1, 3, 4, 2)
        .to(dtype=torch.bfloat16, memory_format=torch.contiguous_format)
        .reshape(128, -1)
    )
    if packed.data_ptr() % 16:
        packed = packed.clone()
    if ada:
        from postprocessing.obssplat.core.models.encoders.rvrt.branch_ada import conv

        # Smaller recurrent projections benefit from finer spatial tiles on sm_86/sm_89.
        bm = 128 if capability == (8, 0) else (64 if k == 1 else 128)
        out = torch.empty_like(planes[0])
        with torch.cuda.device(planes.device):
            conv[(triton.cdiv(h * w, bm), n)](
                planes,
                packed,
                bias,
                out,
                h,
                w,
                k,
                d,
                flips,
                bm,
                h * w > (1 << 24),
                planes.stride(0) if not planes.is_contiguous() else None,
                num_warps=4,
                enable_fp_fusion=False,
            )
        return out
    bm, s, nw = 128, 3, 4
    bk = 32 if sm120 else 64
    layout = NVMMASharedLayout(2 * bk, 16, 2)
    imgs = TensorDescriptorIm2Col.from_tensor(
        planes.view(-1).view(k * n, h, w, c),
        [bm, bk],
        layout,
        pixel_box_lower_corner=[-1, -1],
        pixel_box_upper_corner=[-1, -1],
    )
    rhs = TensorDescriptor.from_tensor(packed, [128, bk], layout)
    out = torch.empty_like(planes[0])
    with torch.cuda.device(planes.device):
        grid = (triton.cdiv(h * w, bm), n)
        if sm120:
            from postprocessing.obssplat.core.models.encoders.rvrt.branch_sm120 import conv

            conv[grid](imgs, rhs, bias, out, h, w, k, d, flips, bm, s, num_warps=nw, enable_fp_fusion=False)
        else:
            _conv[grid](
                imgs, rhs, bias, out, h, w, k, d, flips, bm, s, 1, nw, num_warps=nw, enable_fp_fusion=False
            )
    return out


@convolve.register_fake
def _(planes, weight, bias, d, flips):
    return planes.new_empty(planes.shape[1:])
