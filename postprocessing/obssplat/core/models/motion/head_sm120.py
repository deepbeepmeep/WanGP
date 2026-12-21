# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Direct Ada and sm_120 3x3 backend shared by frame heads and guided offsets.

The registered frame_head_convs and rvrt_offset_features ops validate inputs
and provide PyTorch references. Each CTA computes all output channels for a
strip of NHWC pixels using either cp.async or TMA im2col, and warp BF16 MMA.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DotOperandLayout,
    NVMMADistributedLayout,
    NVMMASharedLayout,
    SliceLayout,
)
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, mma_v2, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor, TensorDescriptorIm2Col

from postprocessing.obssplat.core.models.motion.head_ada import _accumulate


@gluon.jit
def _load(
    X,
    W,
    aa,
    bb,
    bars,
    n,
    y,
    x,
    i: gl.constexpr,
    C: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
):
    strips: gl.constexpr = triton.cdiv(C, K)
    slot = i % S
    k = i % strips * K
    tap = i // strips
    bar = bars.index(slot)
    mbarrier.expect(bar, (M + 64) * K * 2)
    tma.async_load_im2col(
        X, [n, y - 1, x - 1, k], [(tap // 3).to(gl.int16), (tap % 3).to(gl.int16)], bar, aa.index(slot)
    )
    tma.async_load(W, [0, i * K], bar, bb.index(slot))


@gluon.jit
def _conv(
    X,
    W,
    B,
    Y,
    H,
    WIDTH,
    C: gl.constexpr,
    O: gl.constexpr,
    M: gl.constexpr,
    K: gl.constexpr,
    S: gl.constexpr,
    WM: gl.constexpr,
    WN: gl.constexpr,
    PAYLOAD,
    RS0: gl.constexpr,
    RS1: gl.constexpr,
    RS2: gl.constexpr,
    RS3: gl.constexpr,
    PITCH: gl.constexpr = 0,
    WIDE: gl.constexpr = False,
):
    p = gl.program_id(0) * M
    if WIDE:
        p = p.to(gl.int64)
    n = gl.program_id(1)
    ML: gl.constexpr = NVMMADistributedLayout(version=[2, 0], warps_per_cta=[WM, WN], instr_shape=[16, 8])
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    if PITCH:
        acc = _accumulate(X, W, n, p, H, WIDTH, C, PITCH, M, K, S, ML, LA, LB, O)
    else:
        y, x = p // WIDTH, p % WIDTH
        iters: gl.constexpr = triton.cdiv(C, K) * 9
        aa = gl.allocate_shared_memory(gl.bfloat16, (S, M, K), X.layout)
        bb = gl.allocate_shared_memory(gl.bfloat16, (S, 64, K), W.layout)
        bars = mbarrier.allocate_mbarrier(S)
        for i in gl.static_range(S):
            mbarrier.init(bars.index(i), count=1)
            _load(X, W, aa, bb, bars, n, y, x, i, C, M, K, S)
        acc = gl.full((M, 64), 0.0, gl.float32, layout=gl.constexpr(ML))
        for i in gl.static_range(iters):
            slot = i % S
            mbarrier.wait(bars.index(slot), i // S % 2)
            a = aa.index(slot).load(LA)
            w = bb.index(slot).permute((1, 0)).load(LB)
            if i + S < iters:
                # Refill only after every warp has loaded its fragments.
                gl.barrier()
                _load(X, W, aa, bb, bars, n, y, x, i + S, C, M, K, S)
            acc = mma_v2(a, w, acc, input_precision="ieee")
        gl.barrier()
        for i in gl.static_range(S):
            mbarrier.invalidate(bars.index(i))
    if PITCH and O == 37:
        Lout: gl.constexpr = BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
        for i in gl.static_range(2):
            pos = p + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, Lout)))
            chan = i * 32 + gl.arange(
                0, gl.constexpr(32 if i == 0 else 16), layout=gl.constexpr(SliceLayout(0, Lout))
            )
            value = gl.convert_layout(acc[i].to(gl.bfloat16), Lout).to(gl.float32)
            value += gl.load(B + chan, chan < O, 0.0).to(gl.bfloat16).to(gl.float32)[None, :]
            gl.store(
                Y + ((n.to(gl.int64) * H * WIDTH + pos) * O)[:, None] + chan[None, :],
                value.to(gl.bfloat16).to(gl.float32),
                (pos < H * WIDTH)[:, None] & (chan < O)[None, :],
            )
    else:
        L: gl.constexpr = BlockedLayout([1, 8], [4, 8], [WM * WN, 1], [1, 0])
        r = p + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, L)))
        d = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, L)))
        # Round both the convolution and the bias addition as in the BF16 ops.
        v = gl.convert_layout(acc.to(gl.bfloat16), L).to(gl.float32)
        v += gl.load(B + d, d < O, 0.0).to(gl.bfloat16).to(gl.float32)[None, :]
        v = v.to(gl.bfloat16).to(gl.float32)
        if O == 64:
            v = gl.where(v >= 0.0, v, v * 0.1)
        if PAYLOAD is None:
            gl.store(
                Y + ((n.to(gl.int64) * H * WIDTH + r) * O)[:, None] + d[None, :],
                v,
                (r < H * WIDTH)[:, None] & (d < O)[None, :],
            )
        else:
            # The payload's 1x1 projection reads this same tile. Feed the rounded
            # leaky ReLU to a final MMA rather than materializing a hidden image.
            W2, B2, RGB = PAYLOAD
            oc = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(1, L)))
            ww = gl.load(W2 + oc[:, None] * 64 + d[None, :]).to(gl.bfloat16)
            z = gl.convert_layout(v.to(gl.bfloat16), LA)
            wt = gl.convert_layout(gl.permute(ww, (1, 0)), LB)
            proj = gl.full((M, 16), 0.0, gl.float32, layout=gl.constexpr(ML))
            proj = mma_v2(z, wt, proj, input_precision="ieee")
            P: gl.constexpr = BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
            row = p + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, P)))
            ch = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(0, P)))
            val = gl.convert_layout(proj.to(gl.bfloat16), P).to(gl.float32)
            val += gl.load(B2 + ch).to(gl.bfloat16).to(gl.float32)[None, :]
            start = n.to(gl.int64) * H * WIDTH
            gl.store(Y + ((start + row) * 19)[:, None] + ch[None, :], val, (row < H * WIDTH)[:, None])
            i = p + gl.arange(0, M, layout=gl.constexpr(BlockedLayout([1], [32], [4], [0])))
            for channel in gl.static_range(3):
                offset = n.to(gl.int64) * RS0 + channel * RS1 + i // WIDTH * RS2 + i % WIDTH * RS3
                rgb = gl.load(RGB + offset, i < H * WIDTH, 0.0)
                gl.store(Y + (start + i) * 19 + 16 + channel, rgb, i < H * WIDTH)


def _launch(
    image: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
    payload: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Run on a BF16 NHWC image and a preallocated contiguous NHWC output."""
    n, h, w, c = image.shape
    oc = weight.shape[0]
    ada = torch.cuda.get_device_capability(image.device) in ((8, 0), (8, 6), (8, 9))
    # For dense 136-channel inputs, use fewer, wider TMA reads. The
    # aligned layout from pack_motion supports the same 32-wide strips as
    # the 64-channel layers. Both schedules use 48 KiB of tile data.
    m = 128
    k, s, wm, wn = (64, 2, 2, 2) if not ada and image.stride(2) == 136 else (32, 4, 4, 1)
    packed = weight.permute(0, 2, 3, 1).to(torch.bfloat16)
    if ada and c == 136:
        # The loader visits all full feature panels first, then the nine
        # eight-channel auxiliary vectors. Only the final panel needs padding.
        dense = packed[..., :128].reshape(64, -1)
        aux = packed[..., 128:].reshape(64, -1)
        packed = F.pad(torch.cat((dense, aux), 1), (0, -(9 * c) % k))
    elif not ada and (c % k or oc != 64):
        packed = F.pad(packed, (0, -c % k, 0, 0, 0, 0, 0, 64 - oc))
    packed = packed.reshape(packed.shape[0], -1).contiguous()
    if packed.data_ptr() % 16:
        packed = packed.clone()
    if ada:
        lhs, rhs = image, packed
    else:
        layout = NVMMASharedLayout(2 * k, 16, 2)
        lhs = TensorDescriptorIm2Col.from_tensor(
            image,
            [m, k],
            layout,
            pixel_box_lower_corner=[-1, -1],
            pixel_box_upper_corner=[-1, -1],
        )
        rhs = TensorDescriptor.from_tensor(packed, [64, k], layout)
    rs = payload[2].stride() if payload is not None else (0, 0, 0, 0)
    _conv[(triton.cdiv(h * w, m), n)](
        lhs,
        rhs,
        bias.contiguous(),
        out,
        h,
        w,
        c,
        oc,
        m,
        k,
        s,
        wm,
        wn,
        payload,
        *rs,
        image.stride(2) if ada else 0,
        ada and h * w * image.stride(2) > (1 << 31),
        num_warps=wm * wn,
        enable_fp_fusion=False,
    )


def convolution(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    payload: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """NCHW frame head: BF16 hidden layer, FP32 maps, or projected payload with RGB."""
    n, _, h, w = x.shape
    oc = weight.shape[0]
    image = x.permute(0, 2, 3, 1)
    if image.stride() != (h * w * 160, w * 160, 160, 1):
        image = image.contiguous().view(-1).view(image.shape)
    if image.data_ptr() % 16:
        image = image.clone(memory_format=torch.contiguous_format)
    channels = 19 if payload is not None else oc
    out = x.new_empty((n, h, w, channels), dtype=torch.bfloat16 if oc == 64 else torch.float32)
    _launch(image, weight, bias, out, payload)
    return out.permute(0, 3, 1, 2)
