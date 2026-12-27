# Adapted from MeiGen-AI/LiveVAE (1f32b0b), Apache-2.0. See shared/image_vae/livevae/LICENSE.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fused BF16 streaming attention kernels (Triton, SM80+) for the 2x7x7 window used by H3 and Wan2.2.

With `window_size = (2, 7, 7)` a window holds at most two latents: the current one and one cached. The two
kernels fuse, per latent step, (1) q/k RMSNorm + RoPE for the current latent and the cached keys, and
(2) the patch-query attention over both latents' local 7x7 windows and all carrier tokens, merged in one
online-softmax pass.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

WINDOW = 7  # spatial window the kernels are written for; (kt, kh, kw) = (2, 7, 7)
MAX_LATENTS = 2  # current latent plus at most one cached latent (kt - 1 = 1)


@triton.jit(do_not_specialize=['total_tokens', 'frame_tokens'], do_not_specialize_on_alignment=['total_tokens', 'frame_tokens'])
def _qk_norm_rope_kernel(
    q_raw_ptr, k_raw_ptr, v_ptr, cache_k_ptr, cache_v_ptr,
    cos_ptr, sin_ptr, keys_ptr, values_ptr, rotated_keys_ptr,
    total_tokens, frame_tokens,
    heads: tl.constexpr, dim: tl.constexpr, rotary_dim: tl.constexpr,
    num_latents: tl.constexpr, eps: tl.constexpr, BLOCK_M: tl.constexpr,
):
    flat_token = tl.full((BLOCK_M,), tl.program_id(0) // tl.cdiv(heads, BLOCK_M), tl.int32)
    head = tl.program_id(0) % tl.cdiv(heads, BLOCK_M) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, dim)
    valid = head < heads
    batch_index = flat_token // total_tokens
    token = flat_token % total_tokens
    patch = valid & (token < frame_tokens)
    offsets = ((flat_token * heads + head) * dim)[:, None] + dims[None, :]

    q_raw = tl.load(q_raw_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    k_raw = tl.load(k_raw_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    q_scale = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / dim + eps)
    k_scale = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / dim + eps)
    q_norm = (q_raw * q_scale[:, None]).to(tl.bfloat16)
    k_norm = (k_raw * k_scale[:, None]).to(tl.bfloat16)
    value = tl.load(v_ptr + offsets, mask=valid[:, None], other=0.0)

    half_rotary: tl.constexpr = rotary_dim // 2
    partner_dims = tl.where(dims < half_rotary, dims + half_rotary, dims - half_rotary)
    partner_offsets = ((flat_token * heads + head) * dim)[:, None] + partner_dims[None, :]
    rotary_mask = patch[:, None] & (dims[None, :] < rotary_dim)
    q_partner_raw = tl.load(q_raw_ptr + partner_offsets, mask=rotary_mask, other=0.0).to(tl.float32)
    k_partner_raw = tl.load(k_raw_ptr + partner_offsets, mask=rotary_mask, other=0.0).to(tl.float32)
    q_partner = (q_partner_raw * q_scale[:, None]).to(tl.bfloat16)
    k_partner = (k_partner_raw * k_scale[:, None]).to(tl.bfloat16)
    sign = tl.where(dims < half_rotary, -1.0, 1.0)
    q_partner *= sign
    k_partner *= sign

    current_rope_offsets = ((num_latents - 1) * frame_tokens + token)[:, None] * rotary_dim + dims[None, :]
    current_cos = tl.load(cos_ptr + current_rope_offsets, mask=rotary_mask, other=1.0)
    current_sin = tl.load(sin_ptr + current_rope_offsets, mask=rotary_mask, other=0.0)
    q_rot = tl.where(dims[None, :] < rotary_dim, q_norm * current_cos + q_partner * current_sin, q_norm)
    # Finish the partner reads before overwriting the disposable K and V rows.
    tl.debug_barrier()
    tl.store(k_raw_ptr + offsets, q_norm, mask=valid[:, None])
    tl.store(v_ptr + offsets, q_rot, mask=patch[:, None])
    # One program owns all channels of its (token, head). Pack the old and
    # new rows for global attention before replacing that history in place.
    for latent in tl.static_range(num_latents):
        if latent == num_latents - 1:  # the current latent
            latent_key = k_norm
            latent_partner = k_partner
            latent_value = value
        else:  # the cached latent
            latent_key = tl.load(cache_k_ptr + offsets, mask=valid[:, None], other=0.0)
            latent_partner = tl.load(cache_k_ptr + partner_offsets, mask=rotary_mask, other=0.0) * sign
            latent_value = tl.load(cache_v_ptr + offsets, mask=valid[:, None], other=0.0)
        row = (batch_index * num_latents + latent) * total_tokens + token
        joined = ((row * heads + head) * dim)[:, None] + dims[None, :]
        tl.store(keys_ptr + joined, latent_key, mask=valid[:, None])
        tl.store(values_ptr + joined, latent_value, mask=valid[:, None])
        rope_offsets = (latent * frame_tokens + token)[:, None] * rotary_dim + dims[None, :]
        latent_cos = tl.load(cos_ptr + rope_offsets, mask=rotary_mask, other=1.0)
        latent_sin = tl.load(sin_ptr + rope_offsets, mask=rotary_mask, other=0.0)
        rotated = tl.where(
            dims[None, :] < rotary_dim,
            latent_key * latent_cos + latent_partner * latent_sin,
            latent_key,
        )
        key_offsets = ((((batch_index * num_latents + latent) * frame_tokens + token) * heads + head)[:, None] * dim
                       + dims[None, :])
        tl.store(rotated_keys_ptr + key_offsets, rotated, mask=patch[:, None])
    if num_latents == 2:
        tl.store(cache_k_ptr + offsets, k_norm, mask=valid[:, None])
        tl.store(cache_v_ptr + offsets, value, mask=valid[:, None])


@triton.jit(do_not_specialize=['height', 'width', 'total_tokens'], do_not_specialize_on_alignment=['height', 'width', 'total_tokens'])
def _local_carrier_attention_kernel(
    q_rot_ptr, q_raw_ptr, rotated_keys_ptr,
    keys_ptr, values_ptr, out_ptr,
    height, width, heads: tl.constexpr,
    total_tokens, scale: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, REGION_H: tl.constexpr,
    REGION_W: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    DIM: tl.constexpr, NUM_LATENTS: tl.constexpr, WINDOW: tl.constexpr,
    NUM_CARRIERS: tl.constexpr,
):
    tile = tl.program_id(0)
    batch_head = tl.program_id(1)
    batch_index = batch_head // heads
    head = batch_head % heads
    tiles_w = tl.cdiv(width, BLOCK_W)
    tile_h = tile // tiles_w
    tile_w = tile % tiles_w

    rows = tl.arange(0, BLOCK_H * BLOCK_W)
    dims = tl.arange(0, DIM)
    qh = tile_h * BLOCK_H + rows // BLOCK_W
    qw = tile_w * BLOCK_W + rows % BLOCK_W
    q_valid = (qh < height) & (qw < width)
    q_index = qh * width + qw
    frame_tokens = height * width
    # Both queries now have the same stride including the five carrier rows.
    q_offsets = (((batch_index * total_tokens + q_index) * heads + head) * DIM)[:, None] + dims[None, :]
    query = tl.load(q_rot_ptr + q_offsets, mask=q_valid[:, None], other=0.0)
    raw_query = tl.load(q_raw_ptr + q_offsets, mask=q_valid[:, None], other=0.0)

    radius: tl.constexpr = WINDOW // 2
    region_h0 = tl.maximum(0, tl.minimum(tile_h * BLOCK_H - radius, height - REGION_H))
    region_w0 = tl.maximum(0, tl.minimum(tile_w * BLOCK_W - radius, width - REGION_W))
    q_start_h = tl.maximum(0, tl.minimum(qh - radius, height - WINDOW))
    q_start_w = tl.maximum(0, tl.minimum(qw - radius, width - WINDOW))
    m_i = tl.full((BLOCK_H * BLOCK_W,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_H * BLOCK_W,), tl.float32)
    acc = tl.zeros((BLOCK_H * BLOCK_W, DIM), tl.float32)
    region_size: tl.constexpr = REGION_H * REGION_W
    total_keys: tl.constexpr = NUM_LATENTS * region_size

    for start_n in range(0, total_keys, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        latent = cols // region_size
        spatial = cols % region_size
        kh = region_h0 + spatial // REGION_W
        kw = region_w0 + spatial % REGION_W
        key_valid = (cols < total_keys) & (kh < height) & (kw < width)
        key_index = kh * width + kw
        key_offsets = (((((batch_index * NUM_LATENTS + latent) * frame_tokens + key_index) * heads + head) * DIM)[:, None]
                       + dims[None, :])
        key = tl.load(rotated_keys_ptr + key_offsets, mask=key_valid[:, None], other=0.0)
        scores = tl.dot(query, tl.trans(key), out_dtype=tl.float32) * scale
        visible = (
            q_valid[:, None] & key_valid[None, :]
            & (kh[None, :] >= q_start_h[:, None]) & (kh[None, :] < q_start_h[:, None] + WINDOW)
            & (kw[None, :] >= q_start_w[:, None]) & (kw[None, :] < q_start_w[:, None] + WINDOW)
        )
        scores = tl.where(visible, scores, -float("inf"))
        has_visible = tl.max(visible.to(tl.int32), axis=1) != 0
        m_ij = tl.where(has_visible, tl.maximum(m_i, tl.max(scores, axis=1)), m_i)
        alpha = tl.where(has_visible, tl.exp2((m_i - m_ij) * 1.4426950408889634), 1.0)
        probability = tl.exp2((scores - m_ij[:, None]) * 1.4426950408889634)
        probability = tl.where(visible, probability, 0.0)
        l_i = l_i * alpha + tl.sum(probability, axis=1)
        row = (batch_index * NUM_LATENTS + latent) * total_tokens + key_index
        value_offsets = ((row * heads + head) * DIM)[:, None] + dims[None, :]
        value = tl.load(values_ptr + value_offsets, mask=key_valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(probability.to(value.dtype), value, out_dtype=tl.float32)
        m_i = m_ij

    carrier = tl.arange(0, BLOCK_C)
    carrier_valid = carrier < NUM_CARRIERS
    row = (batch_index * NUM_LATENTS + carrier // 5) * total_tokens + frame_tokens + carrier % 5
    carrier_offsets = ((row * heads + head) * DIM)[:, None] + dims[None, :]
    carrier_key = tl.load(keys_ptr + carrier_offsets, mask=carrier_valid[:, None], other=0.0)
    scores = tl.dot(raw_query, tl.trans(carrier_key), out_dtype=tl.float32) * scale
    visible = q_valid[:, None] & carrier_valid[None, :]
    scores = tl.where(visible, scores, -float("inf"))
    m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
    alpha = tl.exp2((m_i - m_ij) * 1.4426950408889634)
    probability = tl.exp2((scores - m_ij[:, None]) * 1.4426950408889634)
    probability = tl.where(visible, probability, 0.0)
    l_i = l_i * alpha + tl.sum(probability, axis=1)
    carrier_value = tl.load(values_ptr + carrier_offsets, mask=carrier_valid[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(probability.to(carrier_value.dtype), carrier_value, out_dtype=tl.float32)
    tl.store(out_ptr + q_offsets, acc / l_i[:, None], mask=q_valid[:, None])


def fused_qk_norm_rope_(
    raw_query: torch.Tensor,
    raw_key: torch.Tensor,
    value: torch.Tensor,
    cache: list[torch.Tensor] | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    patch_tokens: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Write normalized Q into K, rotated patch Q into V and the next history into cache."""
    batch, total_tokens, heads, dim = raw_query.shape
    num_latents = cos.shape[0]
    rotary_dim = cos.shape[-1]
    if raw_query.dtype != torch.bfloat16 or dim != 64 or rotary_dim % 2 or rotary_dim > dim:
        raise ValueError("fused QK norm/RoPE requires BF16, head_dim=64 and an even rotary_dim <= 64")
    if num_latents > MAX_LATENTS or num_latents == 2 and cache is None:
        raise ValueError(f"fused QK norm/RoPE supports at most {MAX_LATENTS} latents in the window, got {num_latents}")
    if num_latents == 1 and cache is not None:
        keys, values = cache
    else:
        shape = (batch, num_latents * total_tokens, heads, dim)
        keys, values = [raw_key.new_empty(shape) for _ in range(2)]
    rotated_keys = torch.empty(
        (batch, num_latents, patch_tokens, heads, dim), device=raw_query.device, dtype=raw_query.dtype
    )
    history = cache if cache is not None else (keys, values)
    # Adjacent heads share a rotary row and read contiguous Q/K/V. Preserve
    # the reduction layout, including the masked final group of Wan's 39 heads.
    block_m = 8
    _qk_norm_rope_kernel[(triton.cdiv(heads, block_m) * batch * total_tokens,)](
        raw_query, raw_key, value, *history, cos, sin, keys, values, rotated_keys,
        total_tokens=total_tokens, frame_tokens=patch_tokens, heads=heads,
        dim=dim, rotary_dim=rotary_dim, num_latents=num_latents, eps=eps, BLOCK_M=block_m,
        num_warps=4, num_stages=2,
    )
    torch.autograd.graph.increment_version((raw_key, value, *(cache or ())))
    return raw_key, keys, values, value, rotated_keys


def fused_local_carrier_attention(
    rotated_query: torch.Tensor,
    query: torch.Tensor,
    rotated_keys: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    height: int,
    width: int,
    window: int,
    output: torch.Tensor,
) -> None:
    batch, _, heads, dim = rotated_query.shape
    total_tokens = query.shape[1]
    num_latents = rotated_keys.shape[1]
    num_carriers = (total_tokens - height * width) * num_latents
    if window != WINDOW or min(height, width) < window:
        raise ValueError(f"fused local attention requires a {WINDOW}x{WINDOW} window, got {window}")
    if dim != 64 or num_latents > MAX_LATENTS or num_carriers != 5 * num_latents:
        raise ValueError(f"fused local attention requires head_dim=64, at most {MAX_LATENTS} latents "
                         "and five carrier tokens per latent")
    block_h, block_w = 4, 8
    grid = (triton.cdiv(height, block_h) * triton.cdiv(width, block_w), batch * heads)
    _local_carrier_attention_kernel[grid](
        rotated_query, query, rotated_keys, keys, values, output,
        height=height, width=width, heads=heads, total_tokens=total_tokens, scale=dim**-0.5,
        BLOCK_H=block_h, BLOCK_W=block_w, REGION_H=block_h + window - 1, REGION_W=block_w + window - 1,
        BLOCK_N=64, BLOCK_C=16, DIM=dim, NUM_LATENTS=num_latents, WINDOW=window,
        NUM_CARRIERS=num_carriers, num_warps=4, num_stages=2,
    )
    torch.autograd.graph.increment_version(output)


from triton.language.extra import libdevice  # noqa: E402


@triton.jit(do_not_specialize=["height", "width", "span"], do_not_specialize_on_alignment=["height", "width", "span"])
def _unpatch_bytes(X, OUT, height, width, span, TRUNCATE: tl.constexpr):
    # One 16x16 patch of one colour plane, skipping the initial padding.
    plane = tl.program_id(0)
    patch = plane // (3 * span)
    channel = plane // span % 3
    frame = plane % span
    i = tl.arange(0, 256)
    source = ((patch * 3 + channel) * 4 + 4 - span + frame) * 256 + i
    x = tl.load(X + source).to(tl.float32)
    if TRUNCATE:
        # H3 converts to FP16 and rounds twice before truncating to bytes.
        x = (x.to(tl.float16).to(tl.float32) + 1.0).to(tl.float16).to(tl.float32)
        x = (x * 127.5).to(tl.float16).to(tl.float32)
    else:
        # Wan rounds to nearest even in FP32.
        x = libdevice.nearbyint((tl.minimum(tl.maximum(x, -1.0), 1.0) + 1.0) * 127.5)
    row = patch // width
    dest = ((row // height * 3 + channel) * span + frame) * height + row % height
    offset = ((dest * 16 + i // 16) * width + patch % width) * 16 + i % 16
    tl.store(OUT + offset, tl.minimum(tl.maximum(x, 0.0), 255.0).to(tl.uint8))


def unpatch_bytes(x, span, truncate):
    b, h, w = x.shape[:3]
    out = torch.empty((b, 3, span, h * 16, w * 16), dtype=torch.uint8, device=x.device)
    _unpatch_bytes[(b * h * w * 3 * span,)](x, out, h, w, span, truncate, num_warps=1, enable_fp_fusion=False)
    return out


from .triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
