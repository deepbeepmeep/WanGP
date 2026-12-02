# Adapted from nano-vllm (https://github.com/GeeeekExplorer/nano-vllm), Copyright (c) 2025 Xingkai Yu,
# MIT License (see docs/third_party_licenses/MIT.txt). Modified for WanGP.
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from functools import lru_cache
import torch
from torch import nn
from shared.kernels.dispatch import triton_dtype_supported

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
_TRITON = triton is not None


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)

@lru_cache(2)
def _build_cache(device: torch.device | str | None, base, rotary_dim, max_position_embeddings ) -> torch.Tensor:
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
    )
    t = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    return torch.cat((cos, sin), dim=-1).unsqueeze_(1)

class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        use_triton: bool | None = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        base = float(base)
        self.base = base
        assert rotary_dim == head_size
        cache = _build_cache("cpu", base, rotary_dim, max_position_embeddings )
        self.register_buffer("cos_sin_cache", cache, persistent=False)
        self.use_triton = _TRITON if use_triton is None else use_triton and _TRITON


    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_triton and query.is_cuda and query.stride(-1) == 1 and key.stride(-1) == 1 and triton_dtype_supported(query.device, query.dtype):
            return split_half_rope_(query, key, positions, self.cos_sin_cache)
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Split-half rotary embedding of the queries and keys of a pass in place, one kernel: the float32 products and sums of apply_rotary_emb, rounded
# once to the tensors' dtype (no FMA contraction: the same bits as the PyTorch path).
if _TRITON:
    @triton.jit(do_not_specialize=["q_token", "k_token", "cache_row"])
    def _split_half_rope_kernel(Q, K, POS, CACHE, q_token, k_token, cache_row, QH: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr):
        token, head = tl.program_id(0), tl.program_id(1)
        offs = tl.arange(0, BLOCK)
        mask = offs < HALF
        row = CACHE + tl.load(POS + token).to(tl.int64) * cache_row
        cos = tl.load(row + offs, mask=mask).to(tl.float32)
        sin = tl.load(row + HALF + offs, mask=mask).to(tl.float32)
        if head < QH:
            base = Q + token.to(tl.int64) * q_token + head * (2 * HALF)
        else:
            base = K + token.to(tl.int64) * k_token + (head - QH) * (2 * HALF)
        x1 = tl.load(base + offs, mask=mask).to(tl.float32)
        x2 = tl.load(base + HALF + offs, mask=mask).to(tl.float32)
        tl.store(base + offs, (x1 * cos - x2 * sin).to(base.dtype.element_ty), mask=mask)
        tl.store(base + HALF + offs, (x2 * cos + x1 * sin).to(base.dtype.element_ty), mask=mask)


def split_half_rope_(query, key, positions, cache):
    """query [tokens, heads, dim] and key [tokens, kv heads, dim] (dense heads) rotated in place at positions, from the cos | sin cache."""
    tokens, q_heads, dim = query.shape
    if query.stride(1) != dim or key.stride(1) != dim:
        raise ValueError("split_half_rope_ needs the heads of a token side by side")
    half = dim // 2
    _split_half_rope_kernel[(tokens, q_heads + key.shape[1])](query, key, positions, cache, query.stride(0), key.stride(0), cache.stride(0), q_heads, half,
                                                              triton.next_power_of_2(half), num_warps=1, enable_fp_fusion=False)
    torch.autograd.graph.increment_version(query)
    torch.autograd.graph.increment_version(key)
    return query, key


if _TRITON:
    from shared.kernels.triton_compilation_log import install_triton_compilation_logger
    install_triton_compilation_logger()
