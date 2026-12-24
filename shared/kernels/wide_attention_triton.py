# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Attention of 512-channel heads, which FlashAttention refuses (256 at most): the single head of an image VAE's middle block (FLUX, FLUX 2,
Z-Image, SD3), left to PyTorch's older memory-efficient kernel. Unmasked softmax attention of 16-bit tensors: scores, softmax and sums in
FP32, P in the tensors' dtype, as PyTorch's."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n_q", "n_k", "sm_scale"])
def _wide_fwd(Q, K, V, Out, stride_q, stride_k, stride_v, stride_o, n_q, n_k, sm_scale, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    head = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(Q + head * stride_q + rows[:, None] * D + cols[None, :], mask=rows[:, None] < n_q, other=0)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    for start in range(0, n_k, BLOCK_N):
        keys = (start + offs_n).to(tl.int64)
        inside = offs_n < n_k - start
        k = tl.load(K + head * stride_k + keys[None, :] * D + cols[:, None], mask=inside[None, :], other=0)
        qk = tl.where(inside[None, :], tl.dot(q, k, out_dtype=tl.float32) * sm_scale, -float("inf"))
        new_m = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - new_m[:, None])
        alpha = tl.math.exp2(m_i - new_m)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + head * stride_v + keys[:, None] * D + cols[None, :], mask=inside[:, None], other=0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.type.element_ty), v, out_dtype=tl.float32)
        m_i = new_m
    tl.store(Out + head * stride_o + rows[:, None] * D + cols[None, :], (acc / l_i[:, None]).to(Out.type.element_ty), mask=rows[:, None] < n_q)


from shared.kernels.triton_tuner import LaunchTuner  # noqa: E402

DIM = 512
MIN_SCORES = 1 << 24  # queries x keys below which PyTorch's kernel keeps the call (4096 x 4096: a 512 x 512 picture)
_TUNER = LaunchTuner("wangp_wide_attention", 1, "Wide Attention")
_CONFIGS = ((32, 32, 4, 2), (32, 16, 4, 3), (16, 32, 4, 2), (32, 32, 8, 2))  # query rows and keys per tile, num_warps, num_stages
_TUNE_ROWS = 4096


def attention(q, k, v):
    """softmax(q @ k.T / sqrt(512)) @ v of contiguous (batch, heads, tokens, 512) tensors of one 16-bit dtype."""
    q, k, v = (x.contiguous() for x in (q, k, v))
    out = torch.empty_like(q)
    queries, keys, values, results = (x.view(-1, *x.shape[2:]) for x in (q, k, v, out))

    def launch(rows, heads, target, config):
        block_m, block_n, warps, stages = config
        _wide_fwd[(triton.cdiv(rows, block_m), heads)](queries, keys, values, target, queries.stride(0), keys.stride(0), values.stride(0), target.stride(0), rows, keys.shape[1], DIM ** -0.5 * 1.4426950408889634,
                                                       D=DIM, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=warps, num_stages=stages)

    def scratch():
        rows = min(q.shape[2], _TUNE_ROWS)
        target = torch.empty_like(results[:1, :rows])
        return lambda config: launch(rows, 1, target, config)
    launch(q.shape[2], queries.shape[0], results, _TUNER.config("wide_attention", str(q.dtype), q.device, _CONFIGS, scratch, q.shape[2] >= _TUNE_ROWS))
    return out


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
