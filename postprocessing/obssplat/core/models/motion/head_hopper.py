# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Direct 3x3 BF16 convolutions of the frame heads on Hopper."""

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
def _load(X, W, aa, bb, bars, s: gl.constexpr, n, y, x, i: gl.constexpr, IC: gl.constexpr, BM: gl.constexpr):
    nb: gl.constexpr = triton.cdiv(IC, 64)
    k = i % nb * 64
    tap = i // nb
    bar = bars.index(s)
    mbarrier.expect(bar, (BM + 64) * 64 * 2)
    tma.async_load_im2col(
        X, [n, y - 1, x - 1, k], [(tap // 3).to(gl.int16), (tap % 3).to(gl.int16)], bar, aa.index(s)
    )
    tma.async_load(W, [0, i * 64], bar, bb.index(s))


@gluon.jit
def _conv(
    X,
    W,
    B,
    Y,
    H: gl.constexpr,
    WIDTH: gl.constexpr,
    IC: gl.constexpr,
    O: gl.constexpr,
    BM: gl.constexpr,
    S: gl.constexpr,
    A: gl.constexpr,
    NW: gl.constexpr,
):
    n = gl.program_id(1)
    p = gl.program_id(0) * BM
    y, x = p // WIDTH, p % WIDTH
    iters: gl.constexpr = triton.cdiv(IC, 64) * 9
    aa = gl.allocate_shared_memory(gl.bfloat16, (S, BM, 64), X.layout)
    bb = gl.allocate_shared_memory(gl.bfloat16, (S, 64, 64), W.layout)
    bars = mbarrier.allocate_mbarrier(S)
    for i in gl.static_range(S):
        mbarrier.init(bars.index(i), count=1)
        _load(X, W, aa, bb, bars, i, n, y, x, i, IC, BM)
    ML: gl.constexpr = NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, 64, 16])
    acc = gl.full((BM, 64), 0, gl.float32, layout=gl.constexpr(ML))
    for i in gl.static_range(iters):
        s = i % S
        mbarrier.wait(bars.index(s), i // S % 2)
        acc = warpgroup_mma(aa.index(s), bb.index(s).permute((1, 0)), acc, precision="ieee", is_async=True)
        if i >= A:
            acc = warpgroup_mma_wait(A, deps=[acc])
            j = i + S - A
            if j < iters:
                _load(X, W, aa, bb, bars, j % S, n, y, x, j, IC, BM)
    if A:
        acc = warpgroup_mma_wait(0, deps=[acc])
    for i in gl.static_range(S):
        mbarrier.invalidate(bars.index(i))
    L: gl.constexpr = BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    r = p + gl.arange(0, BM, layout=gl.constexpr(SliceLayout(1, L)))
    d = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, L)))
    v = (
        gl.convert_layout(acc, L).to(gl.bfloat16).to(gl.float32)
        + gl.load(B + d, d < O, 0.0).to(gl.bfloat16).to(gl.float32)[None, :]
    )
    v = v.to(gl.bfloat16).to(gl.float32)
    if O == 64:
        v = gl.where(v >= 0.0, v, v * 0.1)
    gl.store(
        Y + ((n.to(gl.int64) * H * WIDTH + r) * O)[:, None] + d[None, :],
        v,
        (r < H * WIDTH)[:, None] & (d < O)[None, :],
    )


def convolution(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Rounded BF16 conv+bias, with leaky ReLU for hidden layers and FP32 storage for the final maps."""
    n, c, h, w = x.shape
    out_ch = weight.shape[0]
    image = x.contiguous(memory_format=torch.channels_last)
    if image.data_ptr() % 16:
        image = image.clone(memory_format=torch.channels_last)
    image = image.permute(0, 2, 3, 1)
    packed = weight.permute(0, 2, 3, 1).to(torch.bfloat16)
    if c % 64 or out_ch % 64:
        packed = F.pad(packed, (0, -c % 64, 0, 0, 0, 0, 0, -out_ch % 64))
    packed = packed.reshape(64, -1).contiguous()
    layout = NVMMASharedLayout(128, 16, 2)
    lhs = TensorDescriptorIm2Col.from_tensor(
        image, [128, 64], layout, pixel_box_lower_corner=[-1, -1], pixel_box_upper_corner=[-1, -1]
    )
    rhs = TensorDescriptor.from_tensor(packed, [64, 64], layout)
    out = x.new_empty((n, h, w, out_ch), dtype=torch.bfloat16 if out_ch == 64 else torch.float32)
    _conv[(triton.cdiv(h * w, 128), n)](
        lhs, rhs, bias.contiguous(), out, h, w, c, out_ch, 128, 3, 1, 4, num_warps=4, enable_fp_fusion=False
    )
    return out.permute(0, 3, 1, 2)
