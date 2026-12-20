# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Channel-last hidden convolutions of the released guided offset predictor."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def offset_features_reference(x, weights, biases):
    with torch.autocast(x.device.type, enabled=False):
        y = x.bfloat16().permute(0, 3, 1, 2)
        for w, b in zip(weights, biases, strict=True):
            y = F.leaky_relu(F.conv2d(y, w.bfloat16(), b.bfloat16(), padding=w.shape[2] // 2), 0.1)
        return y.permute(0, 2, 3, 1).contiguous()


@triton.jit
def _conv_act_kernel(
    X,
    WEIGHT,
    BIAS,
    OUT,
    H: tl.constexpr,
    W: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    PADDED: tl.constexpr = False,
    POINTWISE_IN: tl.constexpr = 388,
):
    # One program produces all channels of M output pixels, reducing over a spatial
    # neighborhood of 64-channel input vectors (or the input channels of a pointwise head).
    frame = tl.program_id(1).to(tl.int64)
    pix = tl.program_id(0) * M + tl.arange(0, M)
    out_ch = tl.arange(0, 64)
    d = tl.arange(0, 64)
    IC: tl.constexpr = POINTWISE_IN if K == 1 else 64
    PITCH: tl.constexpr = 400 if PADDED else IC
    acc = tl.full((M, 64), 0.0, tl.float32)
    for r in tl.static_range(K):
        for s in tl.static_range(K):
            py = pix // W + r - K // 2
            px = pix % W + s - K // 2
            valid = (pix < H * W) & (py >= 0) & (py < H) & (px >= 0) & (px < W)
            col = ((out_ch * K + r) * K + s) * IC
            a = X + frame * H * W * PITCH + (py * W + px) * PITCH
            for u in tl.static_range(IC // 64):
                x = tl.load(a[:, None] + (u * 64 + d)[None, :], valid[:, None], 0.0).to(tl.bfloat16)
                w = tl.load(WEIGHT + col[:, None] + (u * 64 + d)[None, :]).to(tl.bfloat16)
                acc = tl.dot(x, tl.trans(w), acc)
    if IC == 388:
        # Four xy-flow channels follow the three 128-wide feature vectors.
        e = tl.arange(0, 16)
        addr = X + frame * H * W * PITCH + pix * PITCH + 384
        x = tl.load(addr[:, None] + e[None, :], (pix < H * W)[:, None] & (e < 4)[None, :], 0.0).to(
            tl.bfloat16
        )
        w = tl.load(WEIGHT + out_ch[:, None] * 388 + 384 + e[None, :], (e < 4)[None, :], 0.0).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    # The bias and activation see rounded BF16 values as in the individual convolutions.
    v = acc.to(tl.bfloat16).to(tl.float32) + tl.load(BIAS + out_ch)[None, :].to(tl.bfloat16).to(tl.float32)
    v = v.to(tl.bfloat16).to(tl.float32)
    tl.store(
        OUT + (frame * H * W + pix[:, None]) * 64 + out_ch[None, :],
        tl.where(v > 0, v, v * 0.1),
        (pix < H * W)[:, None],
    )


def _hopper_conv3x3(y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, out: torch.Tensor) -> bool:
    """Zero-padded 3x3 64->64 layer with the frame heads' im2col-TMA WGMMA convolution (Hopper).

    It reduces taps in the same row-major order and over the same 64-channel K slabs as
    ``_conv_act_kernel``, then applies the identical BF16-rounded bias and leaky ReLU.
    """
    from postprocessing.obssplat.core.utils.triton_compat import gluon_supported

    if not (
        y.is_cuda
        and gluon_supported()
        and y.dtype == torch.bfloat16
        and y.is_contiguous()
        and y.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(y.device) == (9, 0)
    ):
        return False
    try:
        from triton.experimental.gluon.language._layouts import NVMMASharedLayout
        from triton.experimental.gluon.nvidia.hopper import TensorDescriptor, TensorDescriptorIm2Col

        from postprocessing.obssplat.core.models.motion.head_hopper import _conv
    except (ImportError, AttributeError):  # Triton versions without Gluon im2col descriptors
        return False
    n, h, w, c = y.shape
    packed = weight.permute(0, 2, 3, 1).to(torch.bfloat16).reshape(64, 9 * c).contiguous()
    layout = NVMMASharedLayout(128, 16, 2)
    lhs = TensorDescriptorIm2Col.from_tensor(
        y, [128, 64], layout, pixel_box_lower_corner=[-1, -1], pixel_box_upper_corner=[-1, -1]
    )
    rhs = TensorDescriptor.from_tensor(packed, [64, 64], layout)
    _conv[(triton.cdiv(h * w, 128), n)](
        lhs, rhs, bias.contiguous(), out, h, w, c, 64, 128, 2, 1, 4, num_warps=4, enable_fp_fusion=False
    )
    return True


def _offset_features(
    x: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]
) -> torch.Tensor:
    """Apply the 388→64 input projection and subsequent zero-padded 3×3 conv/activation stages."""
    n, h, w, c = x.shape
    if (
        c != 388
        or len(weights) != len(biases)
        or not weights
        or x.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("expected a 388-channel offset feature input and convolution parameters")
    capability = torch.cuda.get_device_capability(x.device) if min(n, h, w) > 0 else None
    sm120 = capability == (12, 0)
    ada = capability in ((8, 0), (8, 6), (8, 9))
    # Keep the paired IART producer's sector-aligned rows through the 1x1.
    pitched = (ada or sm120) and x.stride() == (h * w * 400, w * 400, 400, 1)
    y = x if pitched else x.contiguous()
    from postprocessing.obssplat.core.utils.triton_compat import gluon_supported

    direct = None
    if (sm120 or ada) and gluon_supported():
        try:
            from postprocessing.obssplat.core.models.motion.head_sm120 import _launch as direct
        except (ImportError, AttributeError):  # Triton versions without Gluon im2col descriptors
            pass
    with torch.cuda.device(x.device):
        for i, (weight, bias) in enumerate(zip(weights, biases, strict=True)):
            k = 1 if i == 0 else 3
            if (
                weight.shape != (64, y.shape[-1], k, k)
                or bias.shape != (64,)
                or not (weight.device == bias.device == x.device)
            ):
                raise ValueError("offset convolution parameters must match feature shape/device")
            out = x.new_empty((n, h, w, 64), dtype=torch.bfloat16)
            if k == 3 and direct is not None:
                # The input projection and each subsequent stage write a fresh
                # contiguous NHWC BF16 tensor, suitable for direct convolution.
                direct(y, weight, bias, out)
            elif k != 3 or y.shape[-1] != 64 or not _hopper_conv3x3(y, weight, bias, out):
                if ada or direct is not None:
                    # Round once, rather than loading and rounding FP32
                    # coefficients in each CTA.
                    weight = weight.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
                else:
                    weight = weight.contiguous(memory_format=torch.channels_last)
                # Reduce register pressure in the unrolled 3x3 on Ada. For
                # the wider input projection, distribute rows over more warps.
                rows = 64 if ada and k == 3 else 128
                _conv_act_kernel[(triton.cdiv(h * w, rows), n)](
                    y,
                    weight,
                    bias.contiguous(),
                    out,
                    h,
                    w,
                    k,
                    rows,
                    PADDED=i == 0 and pitched,
                    num_warps=8 if ada and k == 1 else 4,
                )
            y = out
    return y


offset_features = torch.library.custom_op(
    "wangp_obssplat::rvrt_offset_features", mutates_args=(), device_types="cuda"
)(_offset_features)


@offset_features.register_fake
def _(x, weights, biases):
    return x.new_empty((*x.shape[:-1], 64), dtype=torch.bfloat16)


def feature_reference(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """BF16 128→64 projection from reconstruction to the frame heads."""
    with torch.autocast(x.device.type, enabled=False):
        v = F.conv2d(x.permute(0, 3, 1, 2), weight.bfloat16(), bias.bfloat16())
        return F.leaky_relu(v, 0.1).permute(0, 2, 3, 1).contiguous()


@torch.library.custom_op("wangp_obssplat::rvrt_frame_features", mutates_args=(), device_types="cuda")
def frame_features(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    n, h, w, c = x.shape
    if (
        c != 128
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or weight.shape != (64, 128, 1, 1)
        or bias.shape != (64,)
        or any(t.device != x.device or t.dtype != torch.float32 for t in (weight, bias))
    ):
        raise ValueError("expected contiguous BF16 reconstruction and FP32 projection parameters")
    out = x.new_empty((n, h, w, 64))
    with torch.cuda.device(x.device):
        _conv_act_kernel[(triton.cdiv(h * w, 64), n)](
            x, weight.bfloat16().contiguous(), bias.contiguous(), out, h, w, 1, 64, POINTWISE_IN=128
        )
    return out


@frame_features.register_fake
def _(x, weight, bias):
    return x.new_empty((*x.shape[:-1], 64))
