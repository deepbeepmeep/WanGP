# Adapted from MeiGen-AI/LiveVAE (1f32b0b), Apache-2.0. See shared/image_vae/livevae/LICENSE.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""LiveVAE's two coordinate systems share a softmax. A patch sees rotated
local keys and unrotated global carriers. The five carriers see every key."""
from functools import lru_cache

import torch
import torch.nn.functional as F

from mmgp import cuda_graphs
from shared.attention import pay_attention
from shared.kernels.dispatch import choose, cuda_inference

try:
    from shared.kernels import livevae_triton as fused
except ImportError:
    fused = None


def rotary_tables(h3, height, width, device, still):
    dtype = torch.float32 if h3 else torch.float64
    step = 0.5333333 if h3 else 1.0
    # Build all time offsets in one pass. H3 alternates one- and four-frame
    # strides, Wan has one fixed stride. The first step only reads time zero.
    times = [0] if still else ([0, 1.6666667, 0, 4 * 1.6666667] if h3 else [0, 1])
    axes = (16, 16, 16) if h3 else (24, 20, 20)
    grid = torch.meshgrid(torch.tensor(times, dtype=dtype, device=device),
                          torch.arange(height, device=device, dtype=dtype) * step,
                          torch.arange(width, device=device, dtype=dtype) * step, indexing="ij")
    angles = []
    for pos, dim in zip(grid, axes):
        freq = 1.0 / 10000 ** (torch.arange(0, dim, 2, device="cpu", dtype=dtype) / dim)
        if h3:
            freq = freq.bfloat16()
        angles.append(pos[..., None] * freq.to(device))
    angle = torch.cat(angles, -1).flatten(1, 2).unsqueeze(2).tile(2)
    cos, sin = angle.cos().float(), angle.sin().float()
    tables = {None: (cos[:1], sin[:1])}
    if not still:
        tables[1] = (cos[:2], sin[:2])
        if h3:
            tables[4] = (cos[2:], sin[2:])
    return tables


def _rotate(x, cos, sin):
    size = cos.size(-1)
    part = x[..., :size].float()
    a, b = part.chunk(2, -1)
    return torch.cat(((part * cos + torch.cat((-b, a), -1) * sin).to(x.dtype), x[..., size:]), -1)


def _windows(q, keys, values, height, width, cos, sin):
    # Bound temporary storage independently of frame area, including without Triton.
    n = height * width
    kh, kw = min(height, 7), min(width, 7)
    rows = torch.arange(n, device=q.device)
    top = (rows // width - kh // 2).clamp(0, height - kh)
    left = (rows % width - kw // 2).clamp(0, width - kw)
    offsets = torch.arange(kh * kw, device=q.device)
    indices = (top * width + left)[:, None] + (offsets // kw * width + offsets % kw)
    rq = _rotate(q[:, :n], cos[-1], sin[-1])
    rk = [_rotate(k[:, :n], c, s) for k, c, s in zip(keys, cos, sin)]
    ck, cv = [torch.cat([x[:, n:] for x in group], 1).float() for group in (keys, values)]
    out = torch.empty_like(rq)
    for start in range(0, n, 64):
        part = slice(start, min(start + 64, n))
        idx = indices[part]
        scores = [torch.einsum("bihd,bijhd->bihj", rq[:, part].float(), k[:, idx].float()) for k in rk]
        scores.append(torch.einsum("bihd,bjhd->bihj", q[:, part].float(), ck))
        weights = (torch.cat(scores, -1) / 8).softmax(-1)
        result = torch.einsum("bihj,bjhd->bihd", weights[..., -cv.size(1):], cv)
        for v, weight in zip(values, weights.split(kh * kw, -1)):
            result.add_(torch.einsum("bihj,bijhd->bihd", weight, v[:, idx].float()))
        out[:, part] = result
    return out


def fused_attention_available(x, grid):
    return fused is not None and min(grid) >= 7 and cuda_inference(x, approximate=True)


@lru_cache(maxsize=None)
def _patch_stream(device):
    return torch.cuda.Stream(device=device)


def attention(qkv_list, cache, grid, rope):
    q, k, v = qkv_list
    qkv_list.clear()
    h, w = grid
    n = h * w
    fast = fused_attention_available(q, grid)
    if choose("LiveVAE Local Attention", owned_triton=fast):
        # All three projections are disposable. K and V become the two query
        # views. Reuse Q for the result once the projections have been read.
        out = q.contiguous()
        q, all_k, all_v, rq, rk = fused.fused_qk_norm_rope_(out, k.contiguous(), v.contiguous(), cache, *rope, n, 1e-5)
        del k, v
        if cuda_graphs.recording():
            # The five global queries use only a fraction of the GPU. Fork
            # after packing KV. The patch branch allocates nothing and writes
            # only the first n rows. Join before any graph storage is reused.
            main, patches = torch.cuda.current_stream(q.device), _patch_stream(q.device)
            patches.wait_stream(main)
            out[:, n:].copy_(pay_attention([q[:, n:], all_k, all_v], force_attention="sdpa"))
            with torch.cuda.stream(patches):
                fused.fused_local_carrier_attention(rq, q, rk, all_k, all_v, h, w, 7, out)
            main.wait_stream(patches)
        else:
            fused.fused_local_carrier_attention(rq, q, rk, all_k, all_v, h, w, 7, out)
            del rq, rk
            out[:, n:].copy_(pay_attention([q[:, n:], all_k, all_v], force_attention="sdpa"))
        return out.flatten(2)
    q, k = [F.rms_norm(x.float(), (64,), eps=1e-5).to(x.dtype) for x in (q, k)]
    previous = cache if rope[0].size(0) == 2 else None
    keys, values = ([k], [v]) if previous is None else ([previous[0], k], [previous[1], v])
    patches = _windows(q, keys, values, h, w, *rope)
    all_k, all_v = (k, v) if previous is None else (torch.cat(keys, 1), torch.cat(values, 1))
    carriers = pay_attention([q[:, n:], all_k, all_v], force_attention="sdpa")
    if cache is not None:
        cache[0].copy_(k)
        cache[1].copy_(v)
    return torch.cat((patches, carriers), 1).flatten(2)
