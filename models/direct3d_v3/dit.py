# Direct3D-V3 sparse SDF diffusion transformer, inference port of DreamTechAI/Direct3D-V3 (direct3d/models/sparse_dit.py,
# direct3d/models/sparse_atten.py and direct3d/models/decoder.py: MIT License, Copyright (c) 2026 Direct3D-V3 contributors; see LICENSE
# in this folder).
# One token per 8^3 patch of the SDF grid that the coarse mesh touches, holding the patch's 512 raw SDF values (no VAE). A patch-level
# DiT (22 blocks, U-ViT long skips) attends within 3D windows (half the heads in regular windows, half in windows shifted by half a
# window), with 3D RoPE on the patch coordinates before the q / k RMS norms, and cross-attends to DINOv3 features; a voxel-level decoder
# then mixes each patch's voxels (per-voxel modulation by the patch feature, a windowed attention of the patches, a per-voxel MLP) and
# predicts the clean SDF (x0).
# Modified by DeepBeepMeep for WanGP: flash-attn replaced by the shared attention kit (each window partition attended by the kit's head
# groups, the rotation and norm of q and k in one pass, the output projection and gated residual fused), the shared row operations
# (segmented modulation, FFN by chunks), the all-zero condition of the guidance branch reduced to the cross-attention's output bias (its
# keys and values are zero), the first block's self-attention shared by the guidance branches (their inputs are equal), only the long
# skips the second half reads kept, the decoder's modulation projected once (its rows split at checkpoint preparation into the halves
# that its two passes read) and the per-voxel passes by bounded chunks of patches.
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import attention_kit
from shared.attention import pay_attention
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort

ROW_CHUNK = 8192  # patches per chunk of the long-skip projections and of the decoder's per-voxel passes
NORM_EPS = 1e-6


def rope_table(coords, head_dim):
    """Upstream SparseRotaryPositionEmbedder phases of the patch coordinates (tokens, 3) as a cos / sin table (1, tokens, 1, head_dim / 2, 2)
    FP32 of the interleaved channel pairs: head_dim // 6 frequencies per axis, axis-major (no padding for 96-channel heads). The
    frequencies are computed on the CPU, as upstream's."""
    freq_dim = head_dim // 2 // 3
    freqs = (1.0 / (10000.0 ** (torch.arange(freq_dim, dtype=torch.float32, device="cpu") / freq_dim))).to(coords.device)
    phases = torch.outer(coords.reshape(-1).float(), freqs).reshape(coords.shape[0], -1)
    pad = head_dim // 2 - phases.shape[1]
    if pad:
        phases = F.pad(phases, (0, pad))
    return torch.stack((phases.cos(), phases.sin()), dim=-1)[None, :, None]


class Windows:
    """Upstream calc_window_partition: the patches grouped by the window of `window` patches per axis, offset by `shift`, that holds
    them. order (tokens,) sorts the patches window by window, spans are each window's (start, stop) in that order."""

    def __init__(self, coords, window, shift):
        shifted = coords.long() + shift
        counts = (shifted.amax(0) + window) // window
        cells = shifted // window
        keys, self.order = torch.sort((cells[:, 0] * counts[1] + cells[:, 1]) * counts[2] + cells[:, 2], stable=True)
        lengths = torch.unique_consecutive(keys, return_counts=True)[1].tolist()
        ends = [0]
        for length in lengths:
            ends.append(ends[-1] + length)
        self.spans = list(zip(ends[:-1], ends[1:]))

    def attend(self, q, k, v):
        """Attention of q, k, v (tokens, heads, head_dim) within each window, returned in the tokens' order."""
        qs, ks, vs = (x.index_select(0, self.order) for x in (q, k, v))
        del q, k, v
        out = torch.empty_like(qs)
        for start, stop in self.spans:
            out[start:stop] = pay_attention([qs[None, start:stop], ks[None, start:stop], vs[None, start:stop]])[0]
        del qs, ks, vs
        return torch.empty_like(out).index_copy_(0, self.order, out)


class WindowAttention:
    """attention_fn of the shared attention kit: the first half of the heads attend within the regular windows, the second half within
    the shifted ones; a head group may span both halves."""

    def __init__(self, windows, heads):
        self.windows, self.half, self.heads = windows, heads // 2, heads

    def __call__(self, qkv_list, group):
        q, k, v = (x[0] for x in qkv_list)
        qkv_list.clear()
        start, stop = group.q.start, group.q.stop
        out = torch.empty_like(q)
        for windows, first, last in ((self.windows[0], 0, self.half), (self.windows[1], self.half, self.heads)):
            low, high = max(start, first) - start, min(stop, last) - start
            if low < high:
                out[:, low:high] = windows.attend(q[:, low:high], k[:, low:high], v[:, low:high])
        del q, k, v
        return out.unsqueeze(0)


class SparsePlan:
    """Per-stage structures of one set of patches (tokens, 3) int32: the RoPE table and the two window partitions."""

    def __init__(self, coords, window, shift, heads, head_dim):
        self.tokens = coords.shape[0]
        self.rope = rope_table(coords, head_dim)
        self.attention = WindowAttention((Windows(coords, window, 0), Windows(coords, window, shift)), heads)


class Attention(nn.Module):
    """Windowed self-attention: q / k rotated by the 3D RoPE, then their per-head RMS norms (FP32, rounded once)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.to_q, self.to_k, self.to_v = (nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim, eps=NORM_EPS), nn.RMSNorm(self.head_dim, eps=NORM_EPS)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x_list, plan, residual=None, gate=None):
        """x handed off in x_list (1, tokens, dim). Returns out_proj(attention) (1, tokens, dim), or with residual (tokens, dim) residual
        += gate * out_proj(attention), returned."""
        def rope_norm(query, key, group):
            ops.interleaved_norm_rope_(query, key, plan.rope, (self.q_norm.weight, NORM_EPS), (self.k_norm.weight, NORM_EPS), rope_first=True)

        return attention_kit.qkv_attention(x_list, self.to_q, self.to_k, self.to_v, self.heads, self.head_dim, rope_norm, attention_fn=plan.attention,
                                           out_proj=self.out_proj, residual=residual, gate=gate)


class CrossAttention(nn.Module):
    def __init__(self, dim, context_dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k, self.to_v = nn.Linear(context_dim, dim, bias=False), nn.Linear(context_dim, dim, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim, eps=NORM_EPS), nn.RMSNorm(self.head_dim, eps=NORM_EPS)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x_list, context, residual):
        """residual (tokens, dim) += out_proj(attention of x (handed off, (1, tokens, dim)) to context (1, image tokens, context_dim))."""
        q_norm, k_norm = (self.q_norm.weight, NORM_EPS), (self.k_norm.weight, NORM_EPS)

        def norms(query, key, group):
            ops.interleaved_norm_rope_(query, key, None, q_norm, k_norm)

        def fused_quant(query, key, group, core, settings):
            return ops.split_half_norm_rope_quant_(query, key, None, q_norm, k_norm, core, settings)

        return attention_kit.cross_qkv_attention(x_list, [context], self.to_q, self.to_k, self.to_v, self.heads, self.head_dim, norms, fused_quant=fused_quant,
                                                 out_proj=self.out_proj, residual=residual)


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, width * 4), nn.Linear(width * 4, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class TimestepEmbedder(nn.Module):
    """Upstream Timesteps (sin then cos, max period 10000) of the model time, then a GELU MLP."""

    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.mlp = nn.Sequential(nn.Linear(hidden_size, hidden_size * 4), nn.GELU(), nn.Linear(hidden_size * 4, hidden_size))

    def forward(self, t, dtype):
        half = self.hidden_size // 2
        exponent = -math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
        args = t[:, None].float() * torch.exp(exponent / half)[None, :]
        return self.mlp(torch.cat([torch.sin(args), torch.cos(args)], dim=-1).to(dtype))


class SparseDiTBlock(nn.Module):
    def __init__(self, dim, heads, context_dim, skip):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=NORM_EPS)
        self.attn1 = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=NORM_EPS)
        self.attn2 = CrossAttention(dim, context_dim, heads)
        self.norm3 = nn.LayerNorm(dim, eps=NORM_EPS)
        if skip:
            self.skip_norm = nn.LayerNorm(dim, eps=NORM_EPS)
            self.skip_linear = nn.Linear(2 * dim, dim)
        else:
            self.skip_linear = None
        self.mlp = MLP(dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def modulation(self, c):
        """The six (1, dim) modulation rows of the timestep embedding c (1, dim)."""
        return self.adaLN_modulation(c).chunk(6, dim=1)

    def join_skip(self, x, skip):
        """x (tokens, dim) = skip_norm(skip_linear([skip, x])) in place, by chunks of rows."""
        for start in range(0, x.shape[0], ROW_CHUNK):
            rows = slice(start, start + ROW_CHUNK)
            x[rows] = self.skip_norm(self.skip_linear(torch.cat((skip[rows], x[rows]), dim=1)))

    def self_attention(self, x, mod, plan):
        spans = [(0, x.shape[0], 0)]
        y = ops.norm_modulate([x], self.norm1, mod[0], mod[1], spans)
        self.attn1([y.unsqueeze(0)], plan, residual=x, gate=mod[2][0])

    def cross_and_mlp(self, x, mod, context):
        """context (1, image tokens, context_dim), None for the all-zero condition of the guidance branch: its keys and values are zero
        (no projection biases), so the attention output is zero and the cross-attention adds its output bias."""
        if context is None:
            x.add_(self.attn2.out_proj.bias)
        else:
            self.attn2([self.norm2(x).unsqueeze(0)], context, x)
        y = ops.norm_modulate([x], self.norm3, mod[3], mod[4], [(0, x.shape[0], 0)])
        ops.mlp([y], self.mlp.fc1, self.mlp.fc2, "gelu_erf", residual=x, gate=mod[5][0])


class PixelAttentionBlock(nn.Module):
    """Per-voxel modulation by the patch feature, a windowed attention of the compacted patches, a per-voxel MLP. The modulation
    projection is stored as its two halves: the shift and scale of the first norm, then the gate, shift, scale and MLP gate (upstream's
    single projection is computed again in the second pass)."""

    def __init__(self, channels, z_channels, patch_size, heads):
        super().__init__()
        self.channels, self.patches = channels, patch_size ** 3
        self.norm1 = nn.LayerNorm(channels, eps=NORM_EPS)
        self.compact_proj = nn.Linear(self.patches * channels, z_channels)
        self.compact_unproj = nn.Linear(z_channels, self.patches * channels)
        self.attn1 = Attention(z_channels, heads)
        self.norm2 = nn.LayerNorm(channels, eps=NORM_EPS)
        self.mlp = MLP(channels)
        self.adaLN_input = nn.Linear(z_channels, self.patches * 2 * channels)
        self.adaLN_output = nn.Linear(z_channels, self.patches * 4 * channels)

    def forward(self, x, y, plan):
        """x (patches, voxels, channels) updated in place; y (patches, z_channels) the patch features."""
        voxels, channels = self.patches, self.channels
        compact = y.new_empty(x.shape[0], self.compact_proj.out_features)
        for start in range(0, x.shape[0], ROW_CHUNK):
            rows = slice(start, start + ROW_CHUNK)
            shift, scale = self.adaLN_input(F.silu(y[rows])).view(-1, voxels, 2, channels).unbind(2)
            compact[rows] = self.compact_proj(((1 + scale) * self.norm1(x[rows]) + shift).flatten(1))
            del shift, scale
        attended = self.attn1([compact.unsqueeze(0)], plan)[0]
        del compact
        for start in range(0, x.shape[0], ROW_CHUNK):
            rows = slice(start, start + ROW_CHUNK)
            gate, shift, scale, mlp_gate = self.adaLN_output(F.silu(y[rows])).view(-1, voxels, 4, channels).unbind(2)
            residual = x[rows] + gate * self.compact_unproj(attended[rows]).view(-1, voxels, channels)
            x[rows] = residual + mlp_gate * self.mlp((1 + scale) * self.norm2(residual) + shift)
            del gate, shift, scale, mlp_gate, residual
        return x


class PixelAttentionDecoder(nn.Module):
    def __init__(self, in_channels, model_channels, z_channels, num_res_blocks, patch_size, heads):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.res_blocks = nn.ModuleList(PixelAttentionBlock(model_channels, z_channels, patch_size, heads) for _ in range(num_res_blocks))
        self.final_layer = nn.Module()
        self.final_layer.norm_final = nn.LayerNorm(model_channels, eps=NORM_EPS, elementwise_affine=False)
        self.final_layer.linear = nn.Linear(model_channels, in_channels)

    def forward(self, x, c, plan):
        """x (patches, voxels, in_channels) the noisy SDF, c (patches, z_channels) the DiT's patch features. Returns (patches, voxels)."""
        x = self.input_proj(x)
        for block in self.res_blocks:
            block(x, c, plan)
            check_abort()
        return self.final_layer.linear(self.final_layer.norm_final(x)).squeeze(-1)


class SparseDiT(nn.Module):
    """One stage (512, 1024 or 1536 grid) of the Direct3D-V3 cascade."""

    def __init__(self, in_channels=1, hidden_size=1536, context_dim=5120, depth=22, num_heads=16, patch_size=8, decoder_hidden_size=4,
                 num_decoder_blocks=2, window_size=64, shift_window=32, time_factor=1000.0, **kwargs):
        super().__init__()
        self.in_channels, self.patch_size, self.depth, self.heads = in_channels, patch_size, depth, num_heads
        self.window_size, self.shift_window, self.time_factor = window_size, shift_window, time_factor
        self.dtype = torch.bfloat16  # compute dtype, set by the loader to the checkpoint's
        self.x_embedder = nn.Linear(in_channels * patch_size ** 3, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.blocks = nn.ModuleList(SparseDiTBlock(hidden_size, num_heads, context_dim, layer > depth // 2) for layer in range(depth))
        self.decoder = PixelAttentionDecoder(in_channels, decoder_hidden_size, hidden_size, num_decoder_blocks, patch_size, num_heads)
        # These hold no weights themselves: their locks keep MMGP from rounding the FP32 model time to BF16 before the FP32 sinusoid
        self.t_embedder._lock_dtype = self._lock_dtype = torch.float32

    def plan(self, coords):
        return SparsePlan(coords, self.window_size, self.shift_window, self.heads, self.blocks[0].attn1.head_dim)

    def preprocess_loras(self, model_type, state_dict):
        return convert_lora_keys(state_dict, dict(self.named_modules()))

    def forward(self, x, t, contexts, plan):
        """x (patches, voxels * in_channels) the noisy SDF, FP32 or the compute dtype; t (1,) FP32 model time in [0, 1] (0: pure noise);
        contexts: the conditions of the guidance branches, (1, image tokens, context_dim) or None for the all-zero condition, run block by
        block while each block's weights are loaded. Returns one (patches, voxels) prediction of the clean SDF per context, clamped to
        [-1, 1], in the compute dtype."""
        dtype = self.dtype
        c = self.t_embedder(t * self.time_factor, dtype)
        x = x.to(dtype)
        hidden = self.x_embedder(x)
        branches, half = len(contexts), self.depth // 2
        skips = [[] for _ in contexts]
        for layer, block in enumerate(self.blocks):
            mod = block.modulation(c)
            if layer == 0:  # the branches only differ from the first cross-attention on
                block.self_attention(hidden, mod, plan)
                hidden = [hidden] + [hidden.clone() for _ in range(branches - 1)]
            else:
                for h, kept in zip(hidden, skips):
                    if block.skip_linear is not None:
                        block.join_skip(h, kept.pop())
                    block.self_attention(h, mod, plan)
            for h, context, kept in zip(hidden, contexts, skips):
                block.cross_and_mlp(h, mod, context)
                if 0 < layer < half:  # the outputs the second half joins (upstream also keeps the first block's, never read)
                    kept.append(h.clone())
            del mod
            check_abort()
        del skips
        voxels = x.view(x.shape[0], -1, self.in_channels)
        outputs = []
        while hidden:
            outputs.append(self.decoder(voxels, hidden.pop(0), plan).clamp_(-1.0, 1.0))
        return outputs


class Cascade(nn.Module):
    """The three stages, packed in one checkpoint (each stage is then a model of its own for MMGP)."""

    def __init__(self, configs):
        super().__init__()
        self.stage512, self.stage1024, self.stage1536 = (SparseDiT(**configs[level]) for level in (512, 1024, 1536))
