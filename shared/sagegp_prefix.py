# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""SageGP's Precise kernel (RTX 50xx) as the staged core of native cached prefixes (shared.attention_kit.cache_prefix), in place of the
staged SageAttention 2 core when SageGP serves the "sage2" mode.

- Keys in SageGP's INT8 layout (one scale per 64 keys and head) centred on the prefix's own mean, which the keys attended with it
  subtract too (settings["k_mean"]), so that the two passes' log-sum-exps share one offset.
- Values packed once in FP8 with one scale per channel (SageGP's pack_value).
- Each pass runs SageGP's precise kernel with the base-2 log-sum-exp the kit merges them with: its precise_lse image (SageGP 1.0.5),
  else its split image as one range of all the keys.
The arithmetic of each pass is that of the Precise route of the dense calls. Batch 1, as many query as key heads, BF16, head_dim 128.
"""
from functools import lru_cache

import torch
import triton

from mmgp import cuda_graphs
from shared import sage2_core
from sagegp.sm120 import dense

_MAX_HEADS = 1024
_SHARED_MEMORY = 32768  # the precise kernels' launch


def available(device):
    """The SageGP pieces this core uses, with the split precise image of this GPU's architecture."""
    return all(hasattr(dense, name) for name in ("_encode", "_geometry", "_quantize", "_split_kernel", "cubin")) and dense.cubin(device, "precise_split").exists()


@lru_cache(None)
def _lse_kernel(device):
    """SageGP's precise image over all the keys with the log-sum-exp (SageGP 1.0.5), None before it: the split image then, ~1 % slower."""
    image = dense.cubin(device, "precise_lse")
    if not image.exists():
        return None
    with torch.cuda.device(device):
        return torch.cuda._utils._cuda_load_module(image.read_bytes(), ["wangp_dense_precise_lse"])["wangp_dense_precise_lse"]


@lru_cache(None)
def _no_tails(device):
    """Per head: no NVFP4 tail (Precise: every score in INT8); also the unread channel order."""
    return cuda_graphs.register_constant(torch.zeros(_MAX_HEADS, dtype=torch.uint8, device=device))


def eligible(device, dtype, head_dim, batch):
    return dtype == torch.bfloat16 and head_dim == 128 and batch == 1 and available(device)


def prefix_supported(settings, device, dtype):
    return True


def prefix_settings(settings, device, scale_v):
    zeros = _no_tails(device)
    return {"order": zeros, "mixed": zeros, "int8_scores": True}


joined_hnd = True  # attention_kit can pack a Q4/Q8 history directly into these layouts
prefix_mean = sage2_core.prefix_mean  # (batch, heads, head_dim) FP32, rounded to the keys' dtype


def prefix_mean_heads(mean, heads):
    return mean[:, heads.start:heads.stop]


def prefix_fp8_v(settings):
    return True


def _encode_k(x, settings, key, rope=None, norm=(None, 0., None), interleaved=False, rope_first=False):
    """The keys (1, tokens, heads, 128) in SageGP's INT8 layout, centred on settings["k_mean"] (1, heads, 128): (int8 (1, heads, tokens,
    128), FP32 scales (heads, 64-key blocks)), with the optional norm and RoPE of SageGP's fused quantization."""
    _, n, heads, dim = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    mean = settings["k_mean"][0]
    if heads > _MAX_HEADS or mean.shape[0] != heads:
        raise ValueError(f"SageGP cached prefix: {heads} key heads against a mean of {mean.shape[0]}")
    zeros, blocks = settings["mixed"], triton.cdiv(n, 64)
    out = torch.empty((1, heads, n, dim), dtype=torch.int8, device=x.device)
    scales = torch.empty((heads, blocks), dtype=torch.float32, device=x.device)
    dense._encode[(blocks, heads)](x, norm[0], rope, zeros, zeros, mean, out, scales, n, *x.stride()[1:3],
                                   *dense._geometry(rope, norm, interleaved, rope_first), 64, blocks, False, num_warps=4)
    return out, scales


def staged_quantize_k(key_list, settings):
    """[(int8, scales)] per batch item, centred on settings["k_mean"]."""
    x = key_list.pop()
    return [_encode_k(x[item:item + 1], settings, True) for item in range(x.shape[0])]


def prefix_quantize_k(k_list, settings, mean):
    (k, scales), = staged_quantize_k(k_list, {**settings, "k_mean": mean})
    return k, scales.unsqueeze(0)  # batch first, as the kit's prefixes


def staged_quantize_q(q, settings):
    return [dense._quantize(q[item:item + 1], settings, False) for item in range(q.shape[0])]


staged_quantize_v = dense.staged_quantize_v  # (FP8 (batch, heads, 128, padded tokens), FP32 scales (batch, heads, 128), None)


def fused_warp_query(x, rope, norm, settings, *, interleaved, rope_first):
    if x.shape[0] != 1:
        return None
    packed = dense.fused_warp_query(x, rope, norm, settings, interleaved=interleaved, rope_first=rope_first)
    return None if packed is None else [packed]


def fused_warp_key(x, rope, norm, settings, *, interleaved, rope_first):
    if x.shape[0] != 1:
        return None
    packed = dense._fuse(x, rope, norm, settings, True, interleaved, rope_first, quantize=_encode_k)
    return None if packed is None else [packed]


def prefix_k(k, k_scale, heads, batch):
    """The prefix's keys of these heads, one item serving every batch item."""
    return [(k[:, heads.start:heads.stop], k_scale[0, heads.start:heads.stop])]


def prefix_v(v, v_scale, v_mean, heads, batch):
    return v[:, heads.start:heads.stop], v_scale[:, heads.start:heads.stop], None


def _attend(out, lse, q, qs, k, ks, v, vs, mixed):
    _, h, t, _ = q.shape
    n = k.size(2)
    blocks = triton.cdiv(t, 128)
    per_launch = blocks
    if blocks * 128 * n * h > (1 << 36):  # bounded work per submission, as SageGP's dense calls
        per_launch = max(1, (torch.cuda.get_device_properties(q.device).multi_processor_count << 32) // (128 * n * h))
    kernel, stream = _lse_kernel(q.device), torch.cuda.current_stream(q.device)
    if kernel is not None:
        args, tail = [q, k, v, out, lse, qs, ks, vs, mixed, t, n, h, v.size(3), out.stride(1), out.stride(2), q.stride(2), q.stride(1)], ()
    else:  # the split image as one range of all the keys
        kernel = dense._split_kernel(q.device)
        args = [q, k, v, out, lse, qs, ks, vs, mixed, t, n, h, v.size(3), 0, out.stride(1), out.stride(2), q.stride(2), q.stride(1)]
        tail = (1, triton.cdiv(n, 64) * 64, 0, t)
    with torch.cuda.device(q.device):
        for first in range(0, blocks, per_launch):
            kernel((min(blocks - first, per_launch), h, 1), (32, 4, 1), [*args, first, *tail], shared_mem=_SHARED_MEMORY, stream=stream)


def staged_attention(out, packed, settings, mask=None, return_lse=False):
    """out (batch, queries, heads, 128) BF16, written: the attention of the packed [q, k, v], and with return_lse its base-2 log-sum-exp
    (batch, heads, queries) of the scaled scores less q . k_mean. q and k are lists of per-item (int8, scales), k of one item serving
    every item; v is batched (one item serving every item)."""
    if mask is not None:
        raise ValueError("A SageGP cached prefix is attended without a mask")
    q_items, k_items, (v, vs, _) = packed
    packed.clear()
    batch, t, h, _ = out.shape
    target = out
    if not (out.stride(3) == 1 and out.data_ptr() % 16 == 0 and out.stride(1) % 8 == 0 and out.stride(2) % 8 == 0
            and (t - 1) * out.stride(1) + (h - 1) * out.stride(2) + 128 < 2**31):
        target = torch.empty(out.shape, dtype=out.dtype, device=out.device)
    lse = torch.empty((batch, h, t), dtype=torch.float32, device=out.device)
    for item in range(batch):
        (q, qs), (k, ks) = q_items[item], k_items[item if len(k_items) > 1 else 0]
        value = item if v.shape[0] > 1 else 0
        _attend(target[item:item + 1], lse[item:item + 1], q, qs, k, ks, v[value:value + 1], vs[value:value + 1], settings["mixed"])
    torch.autograd.graph.increment_version(target)
    if target is not out:
        out.copy_(target)
    return (out, lse) if return_lse else out
