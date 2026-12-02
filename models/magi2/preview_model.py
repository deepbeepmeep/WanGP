# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# MAGI-2 Preview transformer (inference/model/magi2_preview.py and pipeline/preview_data_proxy.py of SandAI's MAGI-2 inference
# code, through the comfyui-magi2-native fork), adapted for WanGP: one GPU, MMGP-managed weights (blocks streamed, no internal
# offload), joint-pass CFG, tokens kept sorted by modality from the start (one sequence per attention call, so the upstream
# permutations around attention are not needed), wide per-token steps by chunks of rows, the mHC hyper-connection in place,
# routed experts in MMGP expert banks (one per MoE head) streamed through MMGP's ring and computed by its dense pass.
import contextlib
import itertools
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from mmgp import offload, runtime
from mmgp.expert_compute import RoutedExperts
from torch import nn

from shared import attention_kit
from shared.kernels import ops

VIDEO, AUDIO, TEXT = 0, 1, 2
EXPERT_RING_BYTES = 768 << 20  # VRAM of MMGP's ring through which the experts out of VRAM stream (6 regions: 3 MoE heads of 141 MB ahead)
ROWS = 8192  # rows per chunk of the wide per-token steps (fp32 norms of the 12288-wide residual, FFN intermediates)
MHC_STREAMS = 4
# the checkpoints' linear weights are bf16: built so, an INT8 ConvRot file computes in bf16 (from fp32 modules its weights advertised fp32,
# and MMGP's LoRA wrapper cast every input to fp32: a dequantized fp32 GEMM, 8x slower on the refiner's MLP)
LINEAR_DTYPE = torch.bfloat16
SINKHORN_ITERS = 20


class MagiAbortRequested(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------------------------------------
# Tokens of one sequence (one CFG branch): video, reference image, audio, text, reference special tokens. Modalities route as
# video (video + image), audio, text (text + special tokens), so the sequence is already sorted by modality.
# ---------------------------------------------------------------------------------------------------------------------------


class Sequence:
    def __init__(self, sizes, video_tokens, audio_tokens, time_emb, cos, sin):
        self.sizes = sizes  # tokens of each modality (video, audio, text)
        self.video_tokens, self.audio_tokens = video_tokens, audio_tokens  # noisy tokens to predict, at the start of their spans
        self.time_emb, self.cos, self.sin = time_emb, cos, sin

    def spans(self):
        start = 0
        for modality, count in enumerate(self.sizes):
            if count:
                yield modality, start, start + count
            start += count

    def chunks(self, multi=True):
        """(modality, first, last) row ranges of at most ROWS rows inside one modality (one modality when the layer has a single copy)."""
        spans = self.spans() if multi else [(0, 0, sum(self.sizes))]
        for modality, first, last in spans:
            for start in range(first, last, ROWS):
                yield modality, start, min(start + ROWS, last)


def get_coords(shape, ref_shape, offset=(0, 0, 0), device=None):
    """(t, h, w, T, H, W, ref_T, ref_H, ref_W) of every cell of a (T, H, W) grid."""
    grids = torch.meshgrid(*[torch.arange(n, device=device, dtype=torch.float32) + o for n, o in zip(shape, offset)], indexing="ij")
    flat = torch.stack(grids, dim=-1).reshape(-1, 3)
    meta = torch.tensor([*shape, *ref_shape], device=device, dtype=torch.float32).expand(flat.shape[0], -1)
    return torch.cat([flat, meta], dim=-1)


def sinusoidal_embedding_1d(dim, position):
    position = position.to(torch.float32) * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def fourier_rope(coords, count=16):
    """ElementWiseFourierEmbed: [N, 9] coordinates -> (cos, sin), each [N, 3 * count]. Its bands are fixed (the checkpoint's buffer
    holds exactly these values), computed here on the coordinates' device."""
    bands = 1.0 / (10000.0 ** (torch.arange(count, dtype=torch.float32, device=coords.device) / count))
    xyz, sizes, refs = coords[:, :3], coords[:, 3:6], coords[:, 6:9]
    scales = (refs - 1) / (sizes - 1)
    scales[(refs == 1) & (sizes == 1)] = 1
    if not torch.isfinite(scales).all():
        raise ValueError("MAGI-2 RoPE coordinates have an invalid reference size")
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    proj = ((xyz - centers) * scales).unsqueeze(-1) * bands
    return proj.cos().flatten(1), proj.sin().flatten(1)


def pack_sequence(model, video_latent, audio_latent, text, t_norm, ref_latents=(), ref_specials=()):
    """One sequence's tokens. video_latent [48, T, H, W] fp32, audio_latent [L, 64], text [Nt, 5120], t_norm the diffusion time / 1000,
    ref_latents clean image latents [48, 1, h, w] with their special token embeddings [5120]."""
    device = video_latent.device
    _, t, h, w = video_latent.shape
    video = video_latent.flatten(1).t()
    audio = audio_latent.float()
    images = [ref.flatten(1).t() for ref in ref_latents]
    coords = [get_coords((t, h, w), (t, h, w), device=device)]
    coords += [get_coords((1, ref.shape[2], ref.shape[3]), (1, ref.shape[2], ref.shape[3]), (t + 2 + k, 0, 0), device) for k, ref in enumerate(ref_latents)]
    coords.append(get_coords((audio.shape[0], 1, 1), ((audio.shape[0] - 1) // 8 + 1, 1, 1), device=device))
    coords.append(get_coords((text.shape[0], 1, 1), (1, 1, 1), (-text.shape[0], 0, 0), device))
    coords += [torch.tensor([[t + 2 + k, -1, -1, 1, ref.shape[2], ref.shape[3], 1, ref.shape[2], ref.shape[3]]], device=device, dtype=torch.float32)
               for k, ref in enumerate(ref_latents)]
    sizes = (video.shape[0] + sum(i.shape[0] for i in images), audio.shape[0], text.shape[0] + len(ref_specials))
    time = torch.zeros(sum(sizes), device=device, dtype=torch.float32)
    time[:video.shape[0]] = t_norm
    time[sizes[VIDEO]:sizes[VIDEO] + audio.shape[0]] = t_norm
    rope = torch.stack(fourier_rope(torch.cat(coords), model.pre_adapter.rope.bands.numel()), -1)  # [N, pairs, 2] cos / sin
    cos, sin = rope[..., 0], rope[..., 1]
    tokens = {VIDEO: torch.cat([video, *images]), AUDIO: audio, TEXT: torch.cat([text.float(), *[s.view(1, -1).float() for s in ref_specials]])}
    seq = Sequence(sizes, video.shape[0], audio.shape[0], sinusoidal_embedding_1d(64, time), cos, sin)
    seq.rope = rope  # the fused norm + RoPE reads cos / sin interleaved
    return seq, tokens


# ---------------------------------------------------------------------------------------------------------------------------
# Norms and linears with one copy per modality
# ---------------------------------------------------------------------------------------------------------------------------


def rms_norm(x, weight, eps, out_dtype):
    """(x / rms(x)) * (weight + 1) in FP32, rounded once to out_dtype; 16-bit rows to 16 bits in one Triton pass (shared ops.rms_norm_)."""
    if x.dtype == out_dtype and out_dtype in (torch.bfloat16, torch.float16):
        out = ops.rms_norm_(x.clone(), eps, weight + 1)
        if out is not None:
            return out
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    return (t * (weight + 1)).to(out_dtype)


class ModalityRMSNorm(nn.Module):
    """RMSNorm whose weight (stored minus 1) has one copy per modality, applied to the rows of each modality."""

    def __init__(self, dim, modalities=1, eps=1e-6):
        super().__init__()
        self.dim, self.modalities, self.eps = dim, modalities, eps
        self.weight = nn.Parameter(torch.zeros(dim * modalities, dtype=torch.float32))

    def forward(self, x, seq, out_dtype=None, out=None):
        out = torch.empty_like(x, dtype=out_dtype or x.dtype) if out is None else out
        weights = self.weight.view(self.modalities, self.dim)
        for modality, first, last in seq.chunks(self.modalities > 1):
            out[first:last] = rms_norm(x[first:last], weights[modality], self.eps, out.dtype)
        return out


class ModalityLinear(nn.Module):
    """A linear with one copy per modality (the checkpoint's stacked weight split at load, so MMGP sees ordinary nn.Linear)."""

    def __init__(self, in_features, out_features, modalities):
        super().__init__()
        self.out_features = out_features
        self.experts = nn.ModuleList(nn.Linear(in_features, out_features, bias=False, dtype=LINEAR_DTYPE) for _ in range(modalities))

    def forward(self, x, seq):
        out = x.new_empty(x.shape[0], self.out_features)
        for modality, first, last in seq.spans():
            out[first:last] = self.experts[modality](x[first:last])
        return out


def make_linear(in_features, out_features, modalities):
    return nn.Linear(in_features, out_features, bias=False, dtype=LINEAR_DTYPE) if modalities == 1 else ModalityLinear(in_features, out_features, modalities)


def linear_rows(layer, modality, x):
    return (layer if isinstance(layer, nn.Linear) else layer.experts[modality])(x)


def apply_linear(layer, x, seq):
    return layer(x) if isinstance(layer, nn.Linear) else layer(x, seq)


# ---------------------------------------------------------------------------------------------------------------------------
# mHC (4 residual streams)
# ---------------------------------------------------------------------------------------------------------------------------


@triton.jit
def _rms_norm_proj_kernel(
    x_ptr, wphi_ptr, out_ptr,
    T_rows, eps,
    stride_xt, stride_xd,
    stride_wd, stride_wk,
    stride_ot, stride_ok,
    D_DIM: tl.constexpr, K_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Fused RMSNorm + thin FP32 projection: rsqrt(mean(x^2) + eps) * (x @ ((weight + 1) * phi)),
    # reading x once in registers without materializing the [T, D] FP32 normed intermediate in VRAM.
    pid = tl.program_id(0).to(tl.int64)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = t_offs < T_rows
    k_offs = tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = k_offs < K_DIM

    sum_sq = tl.zeros((BLOCK_T,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_T, BLOCK_K), dtype=tl.float32)

    for d0 in tl.range(0, D_DIM, BLOCK_D):
        d_offs = d0 + tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < D_DIM
        x = tl.load(x_ptr + t_offs[:, None] * stride_xt + d_offs[None, :] * stride_xd, mask=t_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=1)
        wp = tl.load(wphi_ptr + d_offs[:, None] * stride_wd + k_offs[None, :] * stride_wk, mask=d_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(x, wp, acc=acc, input_precision="ieee")

    rstd = tl.rsqrt(sum_sq * (1.0 / D_DIM) + eps)
    tl.store(out_ptr + t_offs[:, None] * stride_ot + k_offs[None, :] * stride_ok, acc * rstd[:, None], mask=t_mask[:, None] & k_mask[None, :])


def rms_norm_proj(x, weight, phi, eps, out):
    """rms_norm(x, weight, eps, float32) @ phi in a single IEEE-FP32 Triton pass over x [T, D]."""
    T_rows, D_dim = x.shape
    if T_rows == 0:
        return out
    K_dim = phi.shape[1]
    wp = ((weight.float() + 1.0)[:, None] * phi.float()).contiguous()
    block_k = 32 if K_dim <= 32 else triton.next_power_of_2(K_dim)
    _rms_norm_proj_kernel[(triton.cdiv(T_rows, 32),)](
        x, wp, out, T_rows, eps,
        x.stride(0), x.stride(1),
        wp.stride(0), wp.stride(1),
        out.stride(0), out.stride(1),
        D_DIM=D_dim, K_DIM=K_dim, BLOCK_T=32, BLOCK_D=64, BLOCK_K=block_k,
        num_warps=4, num_stages=2,
    )
    return out


@triton.jit
def _sinkhorn_kernel(x_ptr, alpha_ptr, bias_ptr, out_ptr, scale, eps, n_batch, N: tl.constexpr, ITERS: tl.constexpr, BLOCK_B: tl.constexpr):
    b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    r = tl.arange(0, N)
    c = tl.arange(0, N)
    offs = b[:, None, None] * (N * N) + r[None, :, None] * N + c[None, None, :]
    mask = (b < n_batch)[:, None, None] & (r[None, :, None] < N) & (c[None, None, :] < N)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h = tl.load(alpha_ptr).to(tl.float32) * scale * x + tl.load(bias_ptr + r[:, None] * N + c[None, :]).to(tl.float32)
    m = tl.exp(h - tl.max(tl.max(h, axis=2), axis=1)[:, None, None])
    for _ in range(ITERS):
        m = m / (tl.sum(m, axis=1)[:, None, :] + eps)
        m = m / (tl.sum(m, axis=2)[:, :, None] + eps)
    tl.store(out_ptr + offs, m.to(out_ptr.dtype.element_ty), mask=mask)


def sinkhorn_affine(x, alpha, bias, scale, out_dtype):
    """Sinkhorn-Knopp of exp(alpha * scale * x + bias) over [T, n, n], 20 iterations (columns then rows)."""
    if not x.is_cuda:
        h = alpha * scale * x.float() + bias.unsqueeze(0)
        m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
        for _ in range(SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
            m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
        return m.to(out_dtype)
    x = x.contiguous()
    out = torch.empty_like(x, dtype=out_dtype)
    n = x.shape[-1]
    block = max(1, 256 // (n * n))
    _sinkhorn_kernel[(triton.cdiv(x.shape[0], block),)](x, alpha, bias.contiguous(), out, scale, 1e-12, x.shape[0], N=n, ITERS=SINKHORN_ITERS, BLOCK_B=block)
    return out


@triton.jit
def _hyper_connect_kernel(s_ptr, out_ptr, h_post_ptr, h_res_ptr, stride_out, C: tl.constexpr, BLOCK_C: tl.constexpr):
    # s [T, 4, C] updated in place: s[i] = sum_j h_res[i, j] s[j] + h_post[i] out (fp32, one rounding)
    t = tl.program_id(0).to(tl.int64)
    base = s_ptr + t * 4 * C
    hp = h_post_ptr + t * 4
    hr = h_res_ptr + t * 16
    for c0 in tl.range(0, C, BLOCK_C):
        offs = c0 + tl.arange(0, BLOCK_C)
        mask = offs < C
        s0 = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(base + C + offs, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(base + 2 * C + offs, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(base + 3 * C + offs, mask=mask, other=0.0).to(tl.float32)
        o = tl.load(out_ptr + t * stride_out + offs, mask=mask, other=0.0).to(tl.float32)
        for i in tl.static_range(4):
            acc = (tl.load(hr + 4 * i).to(tl.float32) * s0 + tl.load(hr + 4 * i + 1).to(tl.float32) * s1
                   + tl.load(hr + 4 * i + 2).to(tl.float32) * s2 + tl.load(hr + 4 * i + 3).to(tl.float32) * s3)
            acc += tl.load(hp + i).to(tl.float32) * o
            tl.store(base + i * C + offs, acc.to(s_ptr.dtype.element_ty), mask=mask)


def hyper_connect_(s, out, h_post, h_res):
    """s [T, 4, C] <- h_res @ s + h_post x out, in place."""
    if not s.is_cuda:
        for first in range(0, s.shape[0], ROWS):
            last = min(first + ROWS, s.shape[0])
            mixed = torch.einsum("tij,tjc->tic", h_res[first:last].float(), s[first:last].float())
            s[first:last] = (mixed + h_post[first:last, :, None].float() * out[first:last, None, :].float()).to(s.dtype)
        return s
    _hyper_connect_kernel[(s.shape[0],)](s, out, h_post.contiguous(), h_res.contiguous(), out.stride(0), C=s.shape[2], BLOCK_C=1024)
    torch.autograd.graph.increment_version(s)
    return s


# ---------------------------------------------------------------------------------------------------------------------------
# Attention (gated, one learned sink logit per head)
# ---------------------------------------------------------------------------------------------------------------------------


def _norm_rope_rows(part, weight, eps, cos, sin):
    """Rows (batch, tokens, heads, head_dim) of q or k: per-head RMSNorm in FP32, RoPE on the first 2 * half channels (split halves),
    rounded once to the activation dtype (upstream: an FP32 norm output, FP32 RoPE, then bf16 for attention)."""
    x = rms_norm(part, weight, eps, torch.float32)
    half = cos.shape[-1]
    a, b = x[..., :half], x[..., half:2 * half]
    cos, sin = cos[None, :, None], sin[None, :, None]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., 2 * half:]], dim=-1).to(part.dtype)


class Attention(nn.Module):
    """Gated attention with one learned sink per head through shared.attention_kit: q, k, v projected from one prepared input (the
    checkpoint's fused linear_qkv split at load), staged SageAttention quantization, head split, the gate and the sinks applied there.
    Modality layers attend their three token streams (video, audio, text) joined, each with its own projections and norms."""

    def __init__(self, hidden_size, heads, head_dim, modalities):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.pre_norm = ModalityRMSNorm(hidden_size, modalities)
        self.linear_g = make_linear(hidden_size, heads, modalities)
        self.linear_q, self.linear_k, self.linear_v = (make_linear(hidden_size, heads * head_dim, modalities) for _ in range(3))
        self.linear_proj = make_linear(heads * head_dim, hidden_size, modalities)
        self.sinks = nn.Parameter(torch.zeros(1, heads, dtype=torch.float32))
        self.q_norm = ModalityRMSNorm(head_dim, modalities)
        self.k_norm = ModalityRMSNorm(head_dim, modalities)

    def _norm_rope(self, seq, spans):
        def norm_rope(query, key, group):
            for tensor, norm in ((query, self.q_norm), (key, self.k_norm)):
                if tensor is None:
                    continue
                weights = norm.weight.view(norm.modalities, norm.dim)
                for modality, first, last in spans:  # one Triton pass in place over the span (ops.norm_rope_once_), else by chunks of rows
                    if ops.norm_rope_once_(tensor[:, first:last], weights[modality] + 1, norm.eps, seq.rope[first:last][None, :, None]) is None:
                        attention_kit.rows_(tensor, lambda part, a, b, w=weights[modality]: _norm_rope_rows(part, w, norm.eps, seq.cos[a:b], seq.sin[a:b]), first, last)
        return norm_rope

    def forward(self, x_list, seq):
        """x_list: the attention input [x (tokens, hidden)], handed off. Smart Inputs Chunker Extreme (single-stream layers): the normed
        input given to the kit by ranges of rows (an mmgp RowSource), never whole; else normed in place."""
        x = x_list.pop()
        n = x.shape[0]
        if isinstance(self.linear_q, nn.Linear) and attention_kit.extreme_low_vram():
            weight, eps = self.pre_norm.weight, self.pre_norm.eps
            fill = lambda first, last: rms_norm(x[first:last], weight, eps, torch.bfloat16)
            gate = torch.empty(1, n, self.heads, dtype=torch.bfloat16, device=x.device)
            for first in range(0, n, ROWS):
                gate[0, first:first + ROWS] = torch.sigmoid(self.linear_g(fill(first, first + ROWS)))
            source = offload.RowSource((1, n, x.shape[1]), torch.bfloat16, x.device, fill)
            return attention_kit.qkv_attention([source], self.linear_q, self.linear_k, self.linear_v, self.heads, self.head_dim, self._norm_rope(seq, [(0, 0, n)]),
                                               head_gate=gate, sinks=self.sinks, out_proj=self.linear_proj)[0]
        self.pre_norm(x, seq, out=x)
        gate = torch.sigmoid(apply_linear(self.linear_g, x, seq)).unsqueeze(0)  # (1, tokens, heads): upstream's bf16 sigmoid of the gate
        if isinstance(self.linear_q, nn.Linear):
            x_list = [x.unsqueeze(0)]
            del x
            return attention_kit.qkv_attention(x_list, self.linear_q, self.linear_k, self.linear_v, self.heads, self.head_dim, self._norm_rope(seq, [(0, 0, n)]),
                                               head_gate=gate, sinks=self.sinks, out_proj=self.linear_proj)[0]
        spans = list(seq.spans())
        streams = [([x[first:last].unsqueeze(0)], tuple(module.experts[modality] for module in (self.linear_q, self.linear_k, self.linear_v))) for modality, first, last in spans]
        del x
        joined = [(modality, offset, offset + last - first) for (modality, first, last), offset in zip(spans, [0] + list(itertools.accumulate(last - first for _, first, last in spans))[:-1])]
        out = attention_kit.joint_qkv_attention(streams, self.heads, self.head_dim, self._norm_rope(seq, joined), head_gate=gate, sinks=self.sinks)[0]
        return apply_linear(self.linear_proj, out.reshape(n, -1), seq)


# ---------------------------------------------------------------------------------------------------------------------------
# Feed-forward: dense (modality layers) and multi-head MoE
# ---------------------------------------------------------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, modalities):
        super().__init__()
        self.pre_norm = ModalityRMSNorm(hidden_size, modalities)
        self.up_gate_proj = make_linear(hidden_size, 2 * intermediate_size, modalities)
        self.down_proj = make_linear(intermediate_size, hidden_size, modalities)

    def forward(self, x_list, seq):
        """The SwiGLU7 FFN of each modality's rows through shared.kernels.ops.mlp, its output written over the input (handed off in
        x_list), normed in place."""
        x = x_list.pop()
        self.pre_norm(x, seq, out=x)
        if isinstance(self.up_gate_proj, nn.Linear):
            return ops.mlp([x], self.up_gate_proj, self.down_proj, "swiglu7")
        for modality, first, last in seq.spans():
            ops.mlp([x[first:last]], self.up_gate_proj.experts[modality], self.down_proj.experts[modality], "swiglu7")
        return x


class _Router(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.expert_bias = nn.Parameter(torch.zeros(experts, dtype=torch.float32), requires_grad=False)
        self.expert_bias_ema = nn.Parameter(torch.zeros(experts, dtype=torch.float32), requires_grad=False)


class MultiHeadMoE(nn.Module):
    """12 heads of 256 channels, each routed (sigmoid scores, expert bias for the choice only, top 6, L1 normalised, x route_scale)
    among its own 256 experts (256 -> 1280 SwiGLU7 -> 256), held by an MMGP expert bank per head (banks.h: the checkpoint's stacked
    tensors split at load; NVFP4 by input rows, the checkpoint's device layout, or INT8 rows): MMGP keeps in VRAM what its budget allows
    of them, the others stream through its ring during the model's pass (Magi2PreviewTransformer.forward), and its dense pass computes
    them (each expert dequantized to BF16, the routed rows of 64 experts in one fused launch)."""

    def __init__(self, hidden_size=3072, heads=12, experts=256, top_k=6, expert_size=1280, route_scale=4.9):
        super().__init__()
        self.heads, self.experts, self.top_k, self.route_scale = heads, experts, top_k, route_scale
        self.d_head = hidden_size // heads
        self.gate = nn.Parameter(torch.empty(heads * experts, self.d_head, dtype=torch.float32), requires_grad=False)
        self.banks = nn.ModuleList(RoutedExperts(experts, self.d_head, expert_size, activation="swiglu7", use_triton=True) for _ in range(heads))
        for bank in self.banks:
            bank.streamed_pairs, bank.dense_pass = 1, True
        self.router = _Router(heads * experts)

    def forward(self, prepared, split_linear, n, device):
        """The routed experts of split_linear(x) (x prepared by mmgp: each head's 256 columns projected on their own, never the whole
        split output), as (n, heads * d_head) bf16."""
        out = torch.empty(n, self.heads, self.d_head, dtype=torch.bfloat16, device=device)
        for head, bank in enumerate(self.banks):
            rows = slice(head * self.experts, (head + 1) * self.experts)
            x_head = offload.linear_rows(split_linear, prepared, head * self.d_head, (head + 1) * self.d_head)
            scores = (x_head.float() @ self.gate[rows].t()).sigmoid_()
            choice = (scores + self.router.expert_bias[rows]).topk(self.top_k, dim=-1).indices
            probs = scores.gather(-1, choice)
            del scores
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-12) * self.route_scale
            out[:, head] = bank(x_head, choice, probs)
            del x_head, choice, probs
        return out.view(n, -1)


class MultiHeadMoELayer(nn.Module):
    def __init__(self, hidden_size, expert_size=1280):
        super().__init__()
        self.pre_norm = ModalityRMSNorm(hidden_size, 3)
        self.split_linear = nn.Linear(hidden_size, hidden_size, bias=False, dtype=LINEAR_DTYPE)
        self.merge_linear = nn.Linear(hidden_size, hidden_size, bias=False, dtype=LINEAR_DTYPE)
        self.moe_mlp = MultiHeadMoE(hidden_size)
        self.shared_expert_fc1 = nn.Linear(hidden_size, 2 * expert_size, bias=False, dtype=LINEAR_DTYPE)
        self.shared_expert_fc2 = nn.Linear(expert_size, hidden_size, bias=False, dtype=LINEAR_DTYPE)
        self.modality_specific_shared_expert_fc1 = ModalityLinear(hidden_size, 2 * expert_size, 3)
        self.modality_specific_shared_expert_fc2 = ModalityLinear(expert_size, hidden_size, 3)

    def forward(self, x_list, seq):
        """Routed experts, then the shared expert and the modality's shared expert added to their output through shared.kernels.ops.mlp
        (upstream sums the two shared experts before adding them: one rounding more here). The input, handed off in x_list, is normed
        in place."""
        x = x_list.pop()
        self.pre_norm(x, seq, out=x)
        prepared = offload.prepare_linear_input([x], [self.split_linear])
        out = self.merge_linear(self.moe_mlp(prepared, self.split_linear, x.shape[0], x.device))
        del prepared
        ops.mlp([x], self.shared_expert_fc1, self.shared_expert_fc2, "swiglu7", residual=out)
        for modality, first, last in seq.spans():
            ops.mlp([x[first:last]], self.modality_specific_shared_expert_fc1.experts[modality], self.modality_specific_shared_expert_fc2.experts[modality],
                    "swiglu7", residual=out[first:last])
        return out


# ---------------------------------------------------------------------------------------------------------------------------
# Layers, adapters, model
# ---------------------------------------------------------------------------------------------------------------------------


class TransformerLayer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        modalities = 3 if index in cfg["mm_layers"] else 1
        hidden, streams = cfg["hidden_size"], MHC_STREAMS
        self.hidden_size = hidden
        self.attention = Attention(hidden, cfg["heads"], cfg["head_dim"], modalities)
        if index in cfg["moe_layers"]:
            self.mlp = MultiHeadMoELayer(hidden, cfg["expert_size"])
        else:
            self.mlp = MLP(hidden, int(hidden * 4 * 2 / 3) // 128 * 128, modalities)
        for stage in ("attn", "mlp"):
            for kind in ("pre", "post", "res"):
                setattr(self, f"mhc_alpha_{kind}_{stage}", nn.Parameter(torch.zeros(1, dtype=torch.float32)))
            setattr(self, f"mhc_bias_pre_{stage}", nn.Parameter(torch.zeros(streams, dtype=torch.float32)))
            setattr(self, f"mhc_bias_post_{stage}", nn.Parameter(torch.zeros(streams, dtype=torch.float32)))
            setattr(self, f"mhc_bias_res_{stage}", nn.Parameter(torch.zeros(streams, streams, dtype=torch.float32)))
            setattr(self, f"mhc_phi_fused_{stage}", nn.Parameter(torch.zeros(streams * hidden, 2 * streams + streams * streams, dtype=torch.float32)))
        self.mhc_norm = ModalityRMSNorm(streams * hidden, modalities)
        self.mhc_scale = 1.0 / math.sqrt(streams * hidden)

    def _mhc(self, s, seq, stage):
        """Coefficients from the normed residual: h_pre [T, 4], h_post [T, 4], h_res [T, 4, 4] (bf16, as the residual)."""
        phi = getattr(self, f"mhc_phi_fused_{stage}")
        h = torch.empty(s.shape[0], phi.shape[1], dtype=torch.float32, device=s.device)
        weights = self.mhc_norm.weight.view(self.mhc_norm.modalities, -1)
        if s.is_cuda and not torch.is_grad_enabled() and phi.shape[1] <= 32:
            spans = seq.spans() if self.mhc_norm.modalities > 1 else ((0, 0, s.shape[0]),)
            for modality, first, last in spans:
                rms_norm_proj(s[first:last], weights[modality], phi, self.mhc_norm.eps, h[first:last])
        else:
            for modality, first, last in seq.chunks(self.mhc_norm.modalities > 1):
                h[first:last] = rms_norm(s[first:last], weights[modality], self.mhc_norm.eps, torch.float32) @ phi
        n = MHC_STREAMS
        alpha = lambda kind: getattr(self, f"mhc_alpha_{kind}_{stage}")
        bias = lambda kind: getattr(self, f"mhc_bias_{kind}_{stage}")
        h_pre = torch.sigmoid(alpha("pre") * self.mhc_scale * h[:, :n] + bias("pre")).to(s.dtype)
        h_post = (2.0 * torch.sigmoid(alpha("post") * self.mhc_scale * h[:, n:2 * n] + bias("post"))).to(s.dtype)
        h_res = sinkhorn_affine(h[:, 2 * n:].view(-1, n, n), alpha("res"), bias("res"), self.mhc_scale, s.dtype)
        return h_pre, h_post, h_res

    def forward(self, s, seq):
        streams = s.view(s.shape[0], MHC_STREAMS, self.hidden_size)
        for stage, sublayer in (("attn", self.attention), ("mlp", self.mlp)):
            h_pre, h_post, h_res = self._mhc(s, seq, stage)
            branch_in = [torch.bmm(h_pre.unsqueeze(1), streams).squeeze(1)]
            branch_out = sublayer(branch_in, seq)
            hyper_connect_(streams, branch_out, h_post, h_res)
            del branch_out, h_pre, h_post, h_res
        return s


class _Rope(nn.Module):
    def __init__(self, bands):
        super().__init__()
        self.bands = nn.Parameter(1.0 / (10000.0 ** (torch.arange(bands, dtype=torch.float32) / bands)), requires_grad=False)


class PreAdapter(nn.Module):
    def __init__(self, width, head_dim, video_channels, audio_channels, text_channels):
        super().__init__()
        self.video_embedder = nn.Linear(video_channels, width, dtype=torch.float32)
        self.text_embedder = nn.Linear(text_channels, width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(audio_channels, width, dtype=torch.float32)
        self.rope = _Rope(head_dim // 8)

    def forward(self, seq, tokens):
        """Embedded tokens [N, width] bf16: fp32 embeddings whose first 64 channels hold the time embedding, rounded once."""
        x = torch.empty(sum(seq.sizes), self.video_embedder.out_features, dtype=torch.bfloat16, device=seq.cos.device)
        embedders = {VIDEO: self.video_embedder, AUDIO: self.audio_embedder, TEXT: self.text_embedder}
        for modality, first, last in seq.spans():
            source, offset = tokens[modality], first
            for start in range(0, source.shape[0], ROWS):
                rows = embedders[modality](source[start:start + ROWS].to(device=x.device, dtype=torch.float32))
                rows[:, :seq.time_emb.shape[1]] = seq.time_emb[offset + start:offset + start + rows.shape[0]]
                x[offset + start:offset + start + rows.shape[0]] = rows.to(torch.bfloat16)
                del rows
        return x


class PostAdapter(nn.Module):
    def __init__(self, width, video_channels, audio_channels):
        super().__init__()
        self.final_norm_video = ModalityRMSNorm(width)
        self.final_norm_audio = ModalityRMSNorm(width)
        self.final_linear_video = nn.Linear(width, video_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, audio_channels, bias=False, dtype=torch.float32)

    def _project(self, x, norm, linear):
        out = torch.empty(x.shape[0], linear.out_features, dtype=torch.float32, device=x.device)
        for start in range(0, x.shape[0], ROWS):
            out[start:start + ROWS] = linear(rms_norm(x[start:start + ROWS], norm.weight, norm.eps, torch.float32))
        return out

    def forward(self, x, seq):
        audio_start = seq.sizes[VIDEO]
        video = self._project(x[:seq.video_tokens], self.final_norm_video, self.final_linear_video)
        audio = self._project(x[audio_start:audio_start + seq.audio_tokens], self.final_norm_audio, self.final_linear_audio)
        return video, audio


class _Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(TransformerLayer(cfg, i) for i in range(cfg["num_layers"]))


PREVIEW_CONFIG = {"num_layers": 40, "hidden_size": 3072, "heads": 24, "head_dim": 128, "mm_layers": (0, 1, 38, 39), "moe_layers": tuple(range(2, 38)),
                  "expert_size": 1280, "video_channels": 48, "audio_channels": 64, "text_channels": 5120}


class Magi2PreviewTransformer(nn.Module):
    def __init__(self, cfg=PREVIEW_CONFIG):
        super().__init__()
        self.config = cfg
        width = cfg["hidden_size"] * MHC_STREAMS
        self.pre_adapter = PreAdapter(width, cfg["head_dim"], cfg["video_channels"], cfg["audio_channels"], cfg["text_channels"])
        self.post_adapter = PostAdapter(width, cfg["video_channels"], cfg["audio_channels"])
        self.block = _Block(cfg)
        self._interrupt_check = None

    def modality_linears(self):
        return [name for name, module in self.named_modules() if isinstance(module, ModalityLinear)]

    def preprocess_loras(self, model_type, state_dict):
        """Native, PEFT, Diffusers and Kohya names through the shared mapper; an adapter on a stacked checkpoint linear (modality copies,
        q | k | v) is split as its weight is (checkpoint_splits): rows of lora_B, the same lora_A and alpha for every part."""
        from shared.utils.lora_mapping import convert_lora_keys
        splits = checkpoint_splits(self)
        state_dict = convert_lora_keys(state_dict, set(name for name, _ in self.named_modules()) | set(splits))
        state_dict = {key.removeprefix("diffusion_model."): value for key, value in state_dict.items()}
        for name, targets in splits.items():
            for down, up in ((".lora_A.weight", ".lora_B.weight"), (".lora_down.weight", ".lora_up.weight")):
                if name + up not in state_dict:
                    continue
                up_weight, down_weight, alpha = state_dict.pop(name + up), state_dict.pop(name + down), state_dict.pop(name + ".alpha", None)
                for target, first, last in targets:
                    state_dict[target + up], state_dict[target + down] = up_weight[first:last], down_weight
                    if alpha is not None:
                        state_dict[target + ".alpha"] = alpha
        return state_dict

    def forward(self, sequences, token_lists):
        """Joint pass: every sequence (CFG branch) goes through each layer before the next one. Returns [(video [Nv, 48], audio [Na, 64])]."""
        xs = [self.pre_adapter(seq, tokens) for seq, tokens in zip(sequences, token_lists)]
        token_lists.clear()
        # Smart Inputs Chunker Auto: the extreme mode where the chunked attention would not fit (single-stream layers, inputs by ranges of rows)
        attn = next((layer.attention for layer in self.block.layers if isinstance(layer.attention.linear_q, nn.Linear)), None)
        rows, device = xs[0].shape[0], xs[0].device
        extreme = (attention_kit.plan_extreme(attn, device, torch.bfloat16, rows, attn.linear_q.in_features, attn.heads, attn.heads, attn.head_dim,
                                              (attn.linear_q, attn.linear_k, attn.linear_v), attn.linear_proj) if attn is not None else contextlib.nullcontext())
        # the expert banks in their order of use: each MoE layer's heads, for every branch
        banks = [bank for layer in self.block.layers if isinstance(layer.mlp, MultiHeadMoELayer) for _ in sequences for bank in layer.mlp.moe_mlp.banks]
        with extreme, runtime.stream_experts(self, banks, rows, ring_bytes=EXPERT_RING_BYTES):
            for layer in self.block.layers:
                for i, seq in enumerate(sequences):
                    xs[i] = layer(xs[i], seq)
                if self._interrupt_check is not None and self._interrupt_check():
                    raise MagiAbortRequested()
        return [self.post_adapter(x, seq) for x, seq in zip(xs, sequences)]


def lock_stored_dtypes(model):
    """Precision locks on the modules that directly hold weights other than bf16 (fp32 norms, mHC, router, sinks, adapters; uint8
    NVFP4 codes): MMGP keeps their stored dtype instead of expecting one dtype for the whole model. Quantized linears (INT8 ConvRot,
    whose scales are fp32) are left to their qtype handler: a lock runs them at fp32 precision, off their INT8 kernels (a dequantized
    fp32 GEMM, 8x slower on the refiner's MLP)."""
    for module in model.modules():
        if getattr(module, "weight_qtype", None) is None and any(p.dtype != torch.bfloat16 for p in module.parameters(recurse=False)):
            module._lock_dtype = torch.float32


def checkpoint_splits(model):
    """{checkpoint module: [(model module, first row, last row)]}: the checkpoint stacks the modality copies of a linear along its output
    rows, and the attention's q | k | v in one linear_qkv (per modality copy)."""
    splits = {}
    for name, module in model.named_modules():
        if isinstance(module, Attention) and hasattr(module, "linear_q"):
            copies = 1 if isinstance(module.linear_q, nn.Linear) else len(module.linear_q.experts)
            width = module.heads * module.head_dim
            splits[name + ".linear_qkv"] = [(f"{name}.{part}" + ("" if copies == 1 else f".experts.{m}"), (3 * m + j) * width, (3 * m + j + 1) * width)
                                            for m in range(copies) for j, part in enumerate(("linear_q", "linear_k", "linear_v"))]
        elif isinstance(module, ModalityLinear) and not any(name.endswith(part) for part in (".linear_q", ".linear_k", ".linear_v")):
            out = module.out_features
            splits[name] = [(f"{name}.experts.{m}", m * out, (m + 1) * out) for m in range(len(module.experts))]
    return splits


def split_modality_weights(model):
    """preprocess_sd for load_model_data (checkpoint_splits). In an INT8 ConvRot file a stacked weight keeps its per-row scales (split
    with it) and its layer config (the same for every part). The routed experts of the MoE heads, stacked along their first dimension,
    go to the expert bank of their head (views: nothing copied), their per-matrix scales as [experts, 1]."""
    splits = checkpoint_splits(model)
    heads = next((module.heads for module in model.modules() if isinstance(module, MultiHeadMoE)), 0)

    def preprocess(sd):
        for key in [key for key in sd if ".moe_mlp.W_" in key]:
            tensor, (base, name) = sd.pop(key), key.rsplit(".", 1)
            per = tensor.shape[0] // heads
            for head in range(heads):
                part = tensor[head * per:(head + 1) * per]
                sd[f"{base}.banks.{head}.{name}"] = part.view(per, 1) if name.endswith("_scale") else part
        for base, targets in splits.items():
            for suffix in (".weight", ".weight_scale", ".comfy_quant"):
                if base + suffix in sd:
                    tensor = sd.pop(base + suffix)
                    for target, first, last in targets:
                        sd[target + suffix] = tensor if suffix == ".comfy_quant" else tensor[first:last]
        return sd

    return preprocess
