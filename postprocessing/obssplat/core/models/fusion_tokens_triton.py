# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The set fusion's source tokens as one Triton kernel each way.

``SetFusion`` turns every source's HR maps ``[C_x, 4H, 4W]`` (FP32, from the splat) and its clamped
log-coverage into LR tokens: ``pixel_unshuffle(cat(maps, clamp(log_cov)))`` plus a ``|Δt|`` channel.
Under BF16 autocast those tokens reach the first 1×1 convolution as BF16. Inductor runs that as one
pointwise kernel over the token elements. Its reads of the HR maps are stride-4 gathers, so it
reaches about half the bandwidth a row-wise kernel gets.
The backward is another ~2.5 ms: it scatters the tokens' gradient back to HR (pixel shuffle) and
adds the RGB base's gradient.

``source_tokens_bf16(maps, log_cov, dt, scale, rgb_start)`` (``wangp_obssplat::fusion_source_tokens``) returns

- the BF16 tokens ``[B·N, s²·(C_x + 1) + 1, H, W]`` channels-last (the layout Inductor gives the
  convolution's input), with the same values as ``source_tokens(...).to(torch.bfloat16)``: a copy,
  a clamp and one rounding;
- a copy of the three RGB maps ``maps[:, :, rgb_start : rgb_start + 3]`` (FP32). The fusion's RGB base
  is computed from this copy, so the op's backward receives the base's gradient for these maps.
  One kernel then writes the whole gradient of ``maps``, ``pixel_shuffle(grad tokens) + grad RGB``,
  instead of Inductor's slice-scatter.

Every program handles one LR row segment of ``BW`` pixels of one source image, for all channels. It
reads ``s`` HR rows of ``s · BW`` contiguous floats per channel and writes the pixels' channel
vectors, which are contiguous in channels-last. The ``s × s`` (un)shuffle happens in registers.
The forward is bit-identical to the Inductor kernel it replaces. The backward's only arithmetic is
that addition for the RGB maps (one FP32 add, where Inductor may have fused it into an FMA with the
base's product), plus the clamp's mask on the log-coverage gradient.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from postprocessing.obssplat.core.models.fusion import LOG_COVERAGE_RANGE

BW = 16  # LR pixels per program
WARPS = 4
BW_BWD = 16
WARPS_BWD = 4


@triton.jit
def _tokens_fwd_kernel(
    maps_ptr, lc_ptr, dt_ptr, tok_ptr, rgb_ptr, H, W, lo, hi,
    C: tl.constexpr, CP: tl.constexpr, RGB0: tl.constexpr, S: tl.constexpr, BW: tl.constexpr,
    CTP: tl.constexpr = 0,
):  # fmt: skip
    pid_w = tl.program_id(0)
    h = tl.program_id(1)
    bn = tl.program_id(2).to(tl.int64)
    W4 = W * S
    HW4 = H * S * W4
    c = tl.arange(0, CP)  # channels of cat(maps, log_cov): C maps, then the log-coverage
    i = tl.arange(0, S)  # sub-row
    col = pid_w * BW * S + tl.arange(0, BW * S)  # HR column
    sp = (h * S + i)[None, :, None] * W4 + col[None, None, :]  # [1, S, BW·S]
    colm = (col < W4)[None, None, :]
    v = tl.load(
        maps_ptr + bn * C * HW4 + c[:, None, None].to(tl.int64) * HW4 + sp,
        mask=(c < C)[:, None, None] & colm, other=0.0,
    )  # fmt: skip
    lc = tl.load(lc_ptr + bn * HW4 + sp, mask=colm, other=0.0)
    lc = tl.minimum(tl.maximum(lc, lo, tl.PropagateNan.ALL), hi, tl.PropagateNan.ALL)
    v = tl.where((c == C)[:, None, None], lc, v)
    rgb = (c >= RGB0) & (c < RGB0 + 3)
    tl.store(
        rgb_ptr + bn * 3 * HW4 + (c - RGB0)[:, None, None].to(tl.int64) * HW4 + sp, v,
        mask=rgb[:, None, None] & colm,
    )  # fmt: skip
    # [CP, S(i), BW, S(j)] -> [BW, CP, S(i), S(j)]: token channel c·S² + i·S + j of LR pixel w
    t = tl.reshape(tl.permute(tl.reshape(v, (CP, S, BW, S)), (2, 0, 1, 3)), (BW, CP * S * S))
    CT0: tl.constexpr = (C + 1) * S * S + 1
    CT: tl.constexpr = max(CT0, CTP)  # pixel stride: CTP > CT0 pads with zero channels
    w = pid_w * BW + tl.arange(0, BW)
    wm = w < W
    pix = (bn * H + h) * W + w  # channels-last pixel index
    k = tl.arange(0, CP * S * S)
    tl.store(
        tok_ptr + pix[:, None] * CT + k[None, :], t.to(tl.bfloat16),
        mask=wm[:, None] & (k < (C + 1) * S * S)[None, :],
    )  # fmt: skip
    d = tl.load(dt_ptr + bn)
    tl.store(tok_ptr + pix * CT + (CT0 - 1), (tl.zeros([BW], tl.float32) + d).to(tl.bfloat16), mask=wm)
    if CT > CT0:
        z = tl.arange(0, 8)
        tl.store(
            tok_ptr + pix[:, None] * CT + CT0 + z[None, :], tl.zeros([BW, 8], tl.bfloat16),
            mask=wm[:, None] & (z < CT - CT0)[None, :],
        )  # fmt: skip


@triton.jit
def _tokens_bwd_kernel(
    gt_ptr, gr_ptr, lc_ptr, gm_ptr, gl_ptr, H, W, lo, hi, s0, s1, s2, s3,
    C: tl.constexpr, CP: tl.constexpr, RGB0: tl.constexpr, S: tl.constexpr, BW: tl.constexpr,
    HAS_RGB: tl.constexpr,
):  # fmt: skip
    pid_w = tl.program_id(0)
    h = tl.program_id(1)
    bn = tl.program_id(2).to(tl.int64)
    W4 = W * S
    HW4 = H * S * W4
    w = pid_w * BW + tl.arange(0, BW)
    wm = w < W
    k = tl.arange(0, CP * S * S)
    g = tl.load(
        gt_ptr + bn * s0 + k[None, :].to(tl.int64) * s1 + h * s2 + w[:, None] * s3,
        mask=wm[:, None] & (k < (C + 1) * S * S)[None, :], other=0.0,
    ).to(tl.float32)  # fmt: skip
    # [BW, CP, S(i), S(j)] -> [CP, S(i), BW, S(j)]: HR pixel (h·S + i, w·S + j) of channel c
    g = tl.reshape(tl.permute(tl.reshape(g, (BW, CP, S, S)), (1, 2, 0, 3)), (CP, S, BW * S))
    c = tl.arange(0, CP)
    i = tl.arange(0, S)
    col = pid_w * BW * S + tl.arange(0, BW * S)
    sp = (h * S + i)[None, :, None] * W4 + col[None, None, :]
    colm = (col < W4)[None, None, :]
    if HAS_RGB:
        rgb = ((c >= RGB0) & (c < RGB0 + 3))[:, None, None]
        r = tl.load(
            gr_ptr + bn * 3 * HW4 + (c - RGB0)[:, None, None].to(tl.int64) * HW4 + sp,
            mask=rgb & colm, other=0.0,
        )  # fmt: skip
        g = tl.where(rgb, g + r, g)
    tl.store(
        gm_ptr + bn * C * HW4 + c[:, None, None].to(tl.int64) * HW4 + sp,
        g,
        mask=(c < C)[:, None, None] & colm,
    )
    lc = tl.load(lc_ptr + bn * HW4 + sp, mask=colm, other=0.0)  # [1, S, BW·S]
    glc = tl.sum(tl.where((c == C)[:, None, None], g, 0.0), axis=0)[None, :, :]
    keep = (lc >= lo) & (lc <= hi)  # clamp's gradient: where(lo <= x <= hi, grad, 0)
    tl.store(gl_ptr + bn * HW4 + sp, tl.where(keep, glc, 0.0), mask=colm)


def _check(maps: torch.Tensor, log_cov: torch.Tensor, dt: torch.Tensor, scale: int, rgb_start: int) -> None:
    b, n, c, h4, w4 = maps.shape
    if log_cov.shape != (b, n, 1, h4, w4) or dt.shape != (b, n):
        raise ValueError(f"maps {tuple(maps.shape)}, log_cov {tuple(log_cov.shape)}, dt {tuple(dt.shape)}")
    if h4 % scale or w4 % scale or not 0 <= rgb_start <= c - 3:
        raise ValueError(f"maps {tuple(maps.shape)}: scale {scale}, rgb_start {rgb_start}")
    if any(t.dtype != torch.float32 for t in (maps, log_cov, dt)):
        raise TypeError("the fused source tokens take FP32 maps, log-coverage and |dt|")


@torch.library.custom_op("wangp_obssplat::fusion_source_tokens", mutates_args=())
def _tokens_fwd(
    maps: torch.Tensor, log_cov: torch.Tensor, dt: torch.Tensor, scale: int, rgb_start: int
) -> tuple[torch.Tensor, torch.Tensor]:
    _check(maps, log_cov, dt, scale, rgb_start)
    maps, log_cov, dt = maps.contiguous(), log_cov.contiguous(), dt.contiguous()
    b, n, c, h4, w4 = maps.shape
    h, w = h4 // scale, w4 // scale
    ct = scale * scale * (c + 1) + 1
    tokens = torch.empty(
        (b * n, ct, h, w), device=maps.device, dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    rgb = torch.empty((b, n, 3, h4, w4), device=maps.device, dtype=torch.float32)
    lo, hi = LOG_COVERAGE_RANGE
    _tokens_fwd_kernel[(triton.cdiv(w, BW), h, b * n)](
        maps, log_cov, dt, tokens, rgb, h, w, lo, hi,
        C=c, CP=triton.next_power_of_2(c + 1), RGB0=rgb_start, S=scale, BW=BW, num_warps=WARPS,
    )  # fmt: skip
    return tokens, rgb


@_tokens_fwd.register_fake
def _(maps, log_cov, dt, scale, rgb_start):
    b, n, c, h4, w4 = maps.shape
    ct = scale * scale * (c + 1) + 1
    tokens = torch.empty(
        (b * n, ct, h4 // scale, w4 // scale), device=maps.device, dtype=torch.bfloat16,
        memory_format=torch.channels_last,
    )  # fmt: skip
    return tokens, maps.new_empty((b, n, 3, h4, w4))


@torch.library.custom_op("wangp_obssplat::fusion_source_tokens_backward", mutates_args=())
def _tokens_bwd(
    grad_tokens: torch.Tensor,
    grad_rgb: torch.Tensor,
    log_cov: torch.Tensor,
    channels: int,
    scale: int,
    rgb_start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, n, _, h4, w4 = log_cov.shape
    h, w = h4 // scale, w4 // scale
    c = channels
    log_cov = log_cov.contiguous()
    has_rgb = grad_rgb.numel() > 0
    grad_rgb = grad_rgb.contiguous() if has_rgb else log_cov
    grad_maps = torch.empty((b, n, c, h4, w4), device=log_cov.device, dtype=torch.float32)
    grad_lc = torch.empty_like(log_cov)
    lo, hi = LOG_COVERAGE_RANGE
    _tokens_bwd_kernel[(triton.cdiv(w, BW_BWD), h, b * n)](
        grad_tokens, grad_rgb, log_cov, grad_maps, grad_lc, h, w, lo, hi, *grad_tokens.stride(),
        C=c, CP=triton.next_power_of_2(c + 1), RGB0=rgb_start, S=scale, BW=BW_BWD, HAS_RGB=has_rgb,
        num_warps=WARPS_BWD,
    )  # fmt: skip
    return grad_maps, grad_lc


@_tokens_bwd.register_fake
def _(grad_tokens, grad_rgb, log_cov, channels, scale, rgb_start):
    b, n, _, h4, w4 = log_cov.shape
    return log_cov.new_empty((b, n, channels, h4, w4)), torch.empty_like(log_cov)


def _setup_context(ctx, inputs, output):
    maps, log_cov, _dt, scale, rgb_start = inputs
    ctx.channels, ctx.scale, ctx.rgb_start = maps.shape[2], scale, rgb_start
    ctx.save_for_backward(log_cov)


def _backward(ctx, grad_tokens, grad_rgb):
    (log_cov,) = ctx.saved_tensors
    b, n, _, h4, w4 = log_cov.shape
    if grad_tokens is None:
        ct = ctx.scale * ctx.scale * (ctx.channels + 1) + 1
        grad_tokens = log_cov.new_zeros((b * n, ct, h4 // ctx.scale, w4 // ctx.scale), dtype=torch.bfloat16)
    if grad_rgb is None:
        grad_rgb = log_cov.new_empty(0)
    grad_maps, grad_lc = _tokens_bwd(grad_tokens, grad_rgb, log_cov, ctx.channels, ctx.scale, ctx.rgb_start)
    return grad_maps, grad_lc, None, None, None


_tokens_fwd.register_autograd(_backward, setup_context=_setup_context)


def source_tokens_bf16(
    maps: torch.Tensor, log_cov: torch.Tensor, dt: torch.Tensor, scale: int, rgb_start: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(``source_tokens(maps, log_cov, dt, scale, True).to(torch.bfloat16)`` channels-last,
    ``maps[:, :, rgb_start : rgb_start + 3]`` as a copy); ``dt`` must not need a gradient."""
    if dt.requires_grad:
        raise ValueError("the fused source tokens give no gradient for |dt|")
    return _tokens_fwd(maps, log_cov, dt, scale, rgb_start)


# The tokens with their channels padded to a multiple of 8 by zero channels (``pad_to``), so the
# first 1x1 convolution (with its weight zero-padded the same way) runs on aligned channels: cuDNN's
# aligned kernels instead of the unaligned cutlass_75 GEMM for 337 channels. The zeros add exact zeros.
@torch.library.custom_op("wangp_obssplat::fusion_source_tokens_padded", mutates_args=())
def _tokens_fwd_padded(
    maps: torch.Tensor, log_cov: torch.Tensor, dt: torch.Tensor, scale: int, rgb_start: int, pad_to: int
) -> tuple[torch.Tensor, torch.Tensor]:
    _check(maps, log_cov, dt, scale, rgb_start)
    maps, log_cov, dt = maps.contiguous(), log_cov.contiguous(), dt.contiguous()
    b, n, c, h4, w4 = maps.shape
    h, w = h4 // scale, w4 // scale
    ct = max(pad_to, scale * scale * (c + 1) + 1)
    tokens = torch.empty(
        (b * n, ct, h, w), device=maps.device, dtype=torch.bfloat16, memory_format=torch.channels_last
    )
    rgb = torch.empty((b, n, 3, h4, w4), device=maps.device, dtype=torch.float32)
    lo, hi = LOG_COVERAGE_RANGE
    _tokens_fwd_kernel[(triton.cdiv(w, BW), h, b * n)](
        maps, log_cov, dt, tokens, rgb, h, w, lo, hi,
        C=c, CP=triton.next_power_of_2(c + 1), RGB0=rgb_start, S=scale, BW=BW, CTP=ct, num_warps=WARPS,
    )  # fmt: skip
    return tokens, rgb


@_tokens_fwd_padded.register_fake
def _(maps, log_cov, dt, scale, rgb_start, pad_to):
    b, n, c, h4, w4 = maps.shape
    ct = max(pad_to, scale * scale * (c + 1) + 1)
    tokens = torch.empty(
        (b * n, ct, h4 // scale, w4 // scale), device=maps.device, dtype=torch.bfloat16,
        memory_format=torch.channels_last,
    )  # fmt: skip
    return tokens, maps.new_empty((b, n, 3, h4, w4))


def _setup_context_padded(ctx, inputs, output):
    maps, log_cov, _dt, scale, rgb_start, _pad = inputs
    ctx.channels, ctx.scale, ctx.rgb_start = maps.shape[2], scale, rgb_start
    ctx.save_for_backward(log_cov)


def _backward_padded(ctx, grad_tokens, grad_rgb):
    return (*_backward(ctx, grad_tokens, grad_rgb), None)


_tokens_fwd_padded.register_autograd(_backward_padded, setup_context=_setup_context_padded)


def source_tokens_bf16_padded(
    maps: torch.Tensor, log_cov: torch.Tensor, dt: torch.Tensor, scale: int, rgb_start: int, pad_to: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``source_tokens_bf16`` with ``pad_to - channels`` zero channels appended."""
    if dt.requires_grad:
        raise ValueError("the fused source tokens give no gradient for |dt|")
    return _tokens_fwd_padded(maps, log_cov, dt, scale, rgb_start, pad_to)
