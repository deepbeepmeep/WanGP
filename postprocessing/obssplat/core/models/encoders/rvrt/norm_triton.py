# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Pipelined RVRT normalization and residual projections for width-128 CUDA inference.

Row reductions, affine normalization, residuals and tensor-core accumulators are FP32.
Values at autocast linear boundaries (including the input to GELU) round to BF16.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

if TYPE_CHECKING:
    from postprocessing.obssplat.core.models.encoders.rvrt.layers import PreparedWindows, RSTBWithInputConv


@triton.jit
def _normalize(v, weight, bias, eps: tl.constexpr):
    c = tl.arange(0, 128)
    centered = v - (tl.sum(v, 1) / 128)[:, None]
    z = centered * tl.rsqrt(tl.sum(centered * centered, 1) / 128 + eps)[:, None]
    return z * tl.load(weight + c)[None, :] + tl.load(bias + c)[None, :]


def boundary_reference(x, delta, weight, bias, eps, second_weight, second_bias, second_eps, final, post):
    v = (x if delta is None else x + delta).float()
    z = F.layer_norm(v, (128,), weight, bias, eps)
    if final:
        return z if post is None else post + z, x.new_empty(0, dtype=torch.float32)
    if second_weight is not None:
        v = z
        z = F.layer_norm(v, (128,), second_weight, second_bias, second_eps)
    return z.bfloat16(), v


@triton.jit
def _boundary_kernel(
    X,
    D,
    W,
    B,
    W2,
    B2,
    P,
    OUT,
    S,
    rows,
    eps: tl.constexpr,
    eps2: tl.constexpr,
    ADD: tl.constexpr,
    ROUND: tl.constexpr,
    DUAL: tl.constexpr,
    FINAL: tl.constexpr,
    POST: tl.constexpr,
    M: tl.constexpr = 16,
    SMALL: tl.constexpr = False,
):
    tile = tl.program_id(0)
    if not SMALL:
        tile = tile.to(tl.int64)
    row = tile * M + tl.arange(0, M)
    off = row[:, None] * 128 + tl.arange(0, 128)[None, :]
    mask = (row < rows)[:, None]
    v = tl.load(X + off, mask, other=0.0).to(tl.float32)
    if ADD:
        v += tl.load(D + off, mask, other=0.0).to(tl.float32)
        if ROUND:
            v = v.to(tl.bfloat16).to(tl.float32)
    z = _normalize(v, W, B, eps)
    if DUAL:
        v = z
        z = _normalize(v, W2, B2, eps2)
    if not FINAL:
        tl.store(S + off, v, mask)
    if POST:
        z += tl.load(P + off, mask, other=0.0).to(tl.float32)
    tl.store(OUT + off, z, mask)


def _boundary_outputs(x, final):
    return (
        x.new_empty(x.shape, dtype=torch.float32 if final else torch.bfloat16),
        x.new_empty((0,) if final else x.shape, dtype=torch.float32),
    )


@torch.library.custom_op("wangp_obssplat::rvrt_boundary_norm", mutates_args=(), device_types="cuda")
def boundary_norm(
    x: torch.Tensor,
    delta: torch.Tensor | None,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    second_weight: torch.Tensor | None,
    second_bias: torch.Tensor | None,
    second_eps: float,
    final: bool,
    post: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Entry: norm_in and norm1; between groups: norm1; exit: norm_out and recurrent skip."""
    dual = second_weight is not None
    if dual != (second_bias is not None) or (dual and final) or (post is not None and not final):
        raise ValueError("invalid RVRT normalization boundary")
    for a in (x, delta, post):
        if a is not None and not (
            a.shape == x.shape
            and a.shape[-1] == 128
            and a.is_contiguous()
            and a.device == x.device
            and a.dtype in (torch.bfloat16, torch.float32)
        ):
            raise ValueError("expected matching contiguous FP32/BF16 feature tensors")
    for a in (weight, bias, second_weight, second_bias):
        if a is not None and not (
            a.shape == (128,) and a.is_contiguous() and a.device == x.device and a.dtype == torch.float32
        ):
            raise ValueError("expected FP32 length-128 affine parameters")
    out, saved = _boundary_outputs(x, final)
    rows = x.numel() // 128
    if rows:
        with torch.cuda.device(x.device):
            _boundary_kernel[(triton.cdiv(rows, 16),)](
                x,
                x if delta is None else delta,
                weight,
                bias,
                second_weight if dual else weight,
                second_bias if dual else bias,
                x if post is None else post,
                out,
                saved,
                rows,
                eps,
                second_eps,
                delta is not None,
                delta is not None and delta.dtype == x.dtype == torch.bfloat16,
                dual,
                final,
                post is not None,
            )
    return out, saved


@boundary_norm.register_fake
def _(x, delta, weight, bias, eps, second_weight, second_bias, second_eps, final, post):
    return _boundary_outputs(x, final)


def start_reference(base, delta, norm_w, norm_b, eps, w, b):
    summed = base + delta
    normalized = F.layer_norm(summed, (128,), norm_w, norm_b, eps)
    hidden = F.linear(normalized.bfloat16(), w.bfloat16(), b.bfloat16())
    return F.gelu(hidden, approximate="tanh"), summed


@triton.jit
def _start_kernel(BASE, D, NW, NB, W, B, OUT, S, rows, eps: tl.constexpr):
    tile = tl.program_id(0)
    r = (tile // 2).to(tl.int64) * 64 + tl.arange(0, 64)
    ch = tl.arange(0, 128)
    off = r[:, None] * 128 + ch[None, :]
    mask = (r < rows)[:, None]
    v = tl.load(BASE + off, mask, other=0.0) + tl.load(D + off, mask, other=0.0).to(tl.float32)
    if tile % 2 == 0:
        tl.store(S + off, v, mask)
    aff = _normalize(v, NW, NB, eps)
    col = (tile % 2) * 128 + ch
    weight = tl.load(W + col[:, None] * 128 + ch[None, :]).to(tl.bfloat16)
    a = tl.dot(aff.to(tl.bfloat16), tl.trans(weight), out_dtype=tl.float32)
    a += tl.load(B + col)[None, :].to(tl.bfloat16).to(tl.float32)
    a = a.to(tl.bfloat16).to(tl.float32)
    a = (0.5 * a) * (1.0 + libdevice.tanh(0.7978845608028654 * (a + 0.044715 * a * a * a)))
    tl.store(OUT + r[:, None] * 256 + col[None, :], a, mask)


def _start_outputs(base):
    return base.new_empty((*base.shape[:-1], 256), dtype=torch.bfloat16), torch.empty_like(base)


@torch.library.custom_op("wangp_obssplat::rvrt_start_mlp", mutates_args=(), device_types="cuda")
def start_mlp(
    base: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    linear_w: torch.Tensor,
    linear_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FC1/GELU of the normalized sum and the unnormalized FP32 residual."""
    if (
        base.shape[-1] != 128
        or base.shape != delta.shape
        or weight.shape != (128,)
        or bias.shape != (128,)
        or linear_w.shape != (256, 128)
        or linear_b.shape != (256,)
    ):
        raise ValueError("incompatible RVRT projection or residual shape")
    if (
        delta.dtype != torch.bfloat16
        or not all(t.dtype == torch.float32 for t in (base, weight, bias, linear_w, linear_b))
        or not all(
            t.device == base.device and t.is_contiguous()
            for t in (base, delta, weight, bias, linear_w, linear_b)
        )
    ):
        raise ValueError("expected a BF16 update and contiguous FP32 residual and weights on one device")
    out, summed = _start_outputs(base)
    rows = base.numel() // 128
    if rows:
        with torch.cuda.device(base.device):
            _start_kernel[(2 * triton.cdiv(rows, 64),)](
                base, delta, weight, bias, linear_w, linear_b, out, summed, rows, eps, num_warps=8
            )
    return out, summed


@start_mlp.register_fake
def _(base, delta, weight, bias, eps, linear_w, linear_b):
    return _start_outputs(base)


def finish_reference(hidden, base, w, b, consumer_w, consumer_b, normalize, eps):
    delta = F.linear(hidden.bfloat16(), w.bfloat16(), b.bfloat16())
    summed = base + delta
    if normalize:
        return F.layer_norm(summed, (128,), consumer_w, consumer_b, eps).bfloat16(), summed
    return F.linear(summed.bfloat16(), consumer_w.bfloat16(), consumer_b.bfloat16()), base.new_empty(0)


@triton.jit
def _finish_kernel(X, R, W, BIAS, W2, B2, OUT, RES, rows, eps: tl.constexpr, NORM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * 64 + tl.arange(0, 64)
    ch = tl.arange(0, 128)
    h = tl.arange(0, 256)
    off = row[:, None] * 128 + ch[None, :]
    mask = (row < rows)[:, None]
    x = tl.load(X + row[:, None] * 256 + h[None, :], mask, other=0)
    w = tl.load(W + ch[:, None] * 256 + h[None, :]).to(tl.bfloat16)
    delta = tl.dot(x, tl.trans(w), out_dtype=tl.float32) + tl.load(BIAS + ch)[None, :].to(tl.bfloat16).to(
        tl.float32
    )
    r = tl.load(R + off, mask, other=0.0) + delta.to(tl.bfloat16).to(tl.float32)
    if NORM:
        tl.store(RES + off, r, mask)
        centered = r - (tl.sum(r, 1) / 128)[:, None]
        v = centered * tl.rsqrt(tl.sum(centered * centered, 1) / 128 + eps)[:, None]
        out = v * tl.load(W2 + ch)[None, :] + tl.load(B2 + ch)[None, :]
    else:
        w2 = tl.load(W2 + ch[:, None] * 128 + ch[None, :]).to(tl.bfloat16)
        out = tl.dot(r.to(tl.bfloat16), tl.trans(w2), out_dtype=tl.float32)
        out += tl.load(B2 + ch)[None, :].to(tl.bfloat16).to(tl.float32)
    tl.store(OUT + off, out, mask)


def _finish_outputs(base, normalize):
    return base.new_empty(base.shape, dtype=torch.bfloat16), base.new_empty(base.shape if normalize else (0,))


@torch.library.custom_op("wangp_obssplat::rvrt_finish_mlp", mutates_args=(), device_types="cuda")
def finish_mlp(
    hidden: torch.Tensor,
    base: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    consumer_w: torch.Tensor,
    consumer_b: torch.Tensor,
    normalize: bool,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FC2 plus its residual. Consume the sum by norm1 of the next STL, or the group linear."""
    if (
        base.shape[-1] != 128
        or hidden.shape != (*base.shape[:-1], 256)
        or w.shape != (128, 256)
        or b.shape != (128,)
        or consumer_b.shape != (128,)
        or consumer_w.shape != ((128,) if normalize else (128, 128))
    ):
        raise ValueError("incompatible RVRT projection or residual shape")
    if (
        hidden.dtype != torch.bfloat16
        or not all(t.dtype == torch.float32 for t in (base, w, b, consumer_w, consumer_b))
        or not all(
            t.device == base.device and t.is_contiguous()
            for t in (hidden, base, w, b, consumer_w, consumer_b)
        )
    ):
        raise ValueError("expected contiguous BF16 hidden features, FP32 residual and weights on one device")
    out, res = _finish_outputs(base, normalize)
    rows = base.numel() // 128
    if rows:
        with torch.cuda.device(base.device):
            _finish_kernel[(triton.cdiv(rows, 64),)](
                hidden, base, w, b, consumer_w, consumer_b, out, res, rows, eps, normalize, num_warps=4
            )
    return out, res


@finish_mlp.register_fake
def _(hidden, base, w, b, consumer_w, consumer_b, normalize, eps):
    return _finish_outputs(base, normalize)


def _prepare_layer(block, window, shift, group_weight=None, tiled=False):
    from postprocessing.obssplat.core.models.encoders.rvrt.project_attention import window_parameters

    attn = block.attn

    n = math.prod(window)
    if not (
        attn.heads == 4
        and window[1:] == (8, 8)
        and window[0] in (1, 2)
        and shift[0] == 0
        and block.mlp.fc1.out_features == 256
        and block.mlp.act.approximate == "tanh"
        and attn.qkv.bias is not None
        and attn.relative_position_index.shape == (n, n)
    ):
        return None
    return window_parameters(
        attn.relative_position_bias_table,
        attn.relative_position_index,
        attn.qkv.weight,
        attn.qkv.bias,
        [
            attn.proj.weight,
            block.mlp.fc1.weight,
            block.mlp.fc2.weight,
            attn.proj.bias,
            block.mlp.fc1.bias,
            block.mlp.fc2.bias,
        ],
        shift[1],
        shift[2],
        attn.relpos == "v3_shared",
        group_weight,
        tiled,
    )


def prepare_windows(module: RSTBWithInputConv, size: tuple[int, int, int]) -> PreparedWindows | None:
    """Pack weights and shape-dependent masks, shared by all clip steps in this invocation."""
    from postprocessing.obssplat.core.models.encoders.rvrt.layers import window_size_for
    from postprocessing.obssplat.core.models.encoders.rvrt.window_tail import gelu_table

    if not module.blocks or any(not g.group.blocks for g in module.blocks):
        return None
    first = module.blocks[0].group.blocks[0]
    window, _ = window_size_for(size, first.window, first.shift)
    params = [module.norm_in.weight, module.norm_in.bias, first.norm1.weight, first.norm1.bias]
    config = [window[0]]
    eps = [module.norm_in.eps, first.norm1.eps]
    from postprocessing.obssplat.core.utils.triton_compat import gluon_supported, tma_descriptor_supported

    capability = torch.cuda.get_device_capability(module.norm_in.weight.device)
    has_gluon_tail = False
    if gluon_supported() and capability in ((8, 0), (8, 6), (8, 9), (12, 0)):
        try:
            from postprocessing.obssplat.core.models.encoders.rvrt import tail_sm120 as _  # noqa: F401
        except (ImportError, AttributeError):
            has_gluon_tail = False
        else:
            has_gluon_tail = True
    has_tma_desc = tma_descriptor_supported()
    # Stage all weights with cp.async on Ampere/Ada (requires Gluon tail_sm120) and TMA on Hopper/Blackwell.
    tile_inner = (capability in ((8, 0), (8, 6), (8, 9)) and has_gluon_tail) or (
        capability == (12, 0) and (has_gluon_tail or has_tma_desc)
    )
    tile_end = (capability == (9, 0) and has_tma_desc) or tile_inner
    for i, group in enumerate(module.blocks):
        blocks = group.group.blocks
        outer = module.blocks[i + 1].group.blocks[0].norm1 if i + 1 < len(module.blocks) else module.norm_out
        for j, block in enumerate(blocks):
            win, shift = window_size_for(size, block.window, block.shift)
            if win != window:
                return None
            end = j + 1 == len(blocks)
            packed = _prepare_layer(
                block, win, shift, group.linear.weight if end and tile_end else None, tile_inner
            )
            if packed is None:
                return None
            norm = block.norm2
            consumer = group.linear if end else blocks[j + 1].norm1
            cw = consumer.weight
            params.extend((*packed, norm.weight, norm.bias, cw, consumer.bias, outer.weight, outer.bias))
            config.extend((shift[1], shift[2], int(end)))
            eps.extend((norm.eps, 0.0 if end else consumer.eps, outer.eps))
    return gelu_table(module.norm_in.weight.device), params, config, eps


def transformer_body(
    module: torch.nn.Module,
    x: torch.Tensor,
    input_delta: torch.Tensor | None,
    post: torch.Tensor | None,
    prepared: PreparedWindows | None = None,
    bf16_output: bool = False,
    consume_inputs: bool = False,
) -> torch.Tensor | None:
    """Pipeline the eager inference blocks, or use the caller's ordinary body for other shapes.

    Between layers ``base + delta`` denotes the pending residual. Materialize its FP32 sum in
    the norm that also consumes it, except when the sum is only an operand of the group linear.
    No tensors survive the enclosing forward.
    """
    from postprocessing.obssplat.core.models.encoders.rvrt import window_attn_triton
    from postprocessing.obssplat.core.models.encoders.rvrt.layers import window_size_for
    from postprocessing.obssplat.core.models.encoders.rvrt.window_stack import window_stack, window_stack_

    if not len(module.blocks) or not len(module.blocks[0].group.blocks):
        return None
    first = module.blocks[0].group.blocks[0]
    size = tuple(x.shape[1:4])
    window, _ = window_size_for(size, first.window, first.shift)
    n = math.prod(window)
    if (
        not window_attn_triton.supported(n, 128 // first.attn.heads)
        or first.mlp.fc1.out_features != 256
        or first.mlp.act.approximate != "tanh"
    ):
        return None
    if prepared is None:
        prepared = prepare_windows(module, size)
    if prepared is not None:
        if (consume_inputs and bf16_output and x.dtype == torch.bfloat16
                and (input_delta is None or input_delta.dtype == x.dtype)):
            window_stack_(x, input_delta, post, *prepared)
            return x
        return window_stack(x, input_delta, post, *prepared, bf16_output)
    padded = any(s % win for s, win in zip(size, window, strict=True))
    base, delta = x, input_delta
    for i, group in enumerate(module.blocks):
        blocks = group.group.blocks
        norm = blocks[0].norm1
        if i == 0:
            first_norm = module.norm_in
            qin, skip = boundary_norm(
                base,
                delta,
                first_norm.weight,
                first_norm.bias,
                first_norm.eps,
                norm.weight,
                norm.bias,
                norm.eps,
                False,
                None,
            )
        else:
            qin, skip = boundary_norm(
                base, delta, norm.weight, norm.bias, norm.eps, None, None, 0.0, False, None
            )
        base = skip
        for j, block in enumerate(blocks):
            attn = block.attn
            _, shift = window_size_for(size, block.window, block.shift)
            qkv = attn.qkv(qin)
            padding = attn.qkv.bias if padded else None
            attended = window_attn_triton.window_attention_grid(
                qkv, attn.bias(n), attn.heads, window, shift, padding
            )
            norm, mlp = block.norm2, block.mlp
            hidden, base = start_mlp(
                base, attn.proj(attended), norm.weight, norm.bias, norm.eps, mlp.fc1.weight, mlp.fc1.bias
            )
            if j + 1 < len(blocks):
                norm = blocks[j + 1].norm1
                qin, base = finish_mlp(
                    hidden, base, mlp.fc2.weight, mlp.fc2.bias, norm.weight, norm.bias, True, norm.eps
                )
            else:
                delta, _ = finish_mlp(
                    hidden,
                    base,
                    mlp.fc2.weight,
                    mlp.fc2.bias,
                    group.linear.weight,
                    group.linear.bias,
                    False,
                    0.0,
                )
        base = skip
    norm = module.norm_out
    return boundary_norm(base, delta, norm.weight, norm.bias, norm.eps, None, None, 0.0, True, post)[0]
