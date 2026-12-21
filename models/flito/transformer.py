# Inference port of apple-aiml-research/ml-flito (Copyright (C) 2026 Apple Inc. All Rights Reserved. See LICENSE).
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The two released LiTo generators. The MeanFlow models attend jointly to shape, image and interval tokens.
The flow matching models cross-attend to image features and share timestep modulation across blocks."""
import torch
import torch.nn.functional as F
from mmgp import cuda_graphs
from torch import nn

from models.hunyuan3d.dinov2 import Dinov2Embeddings, Dinov2Layer
from shared import attention_kit
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort


def split_map(width):
    return {"linear_qkv": {"mapped_modules": ["linear_q", "linear_k", "linear_v"], "split_sizes": [width] * 3},
            "linear_kv": {"mapped_modules": ["linear_k", "linear_v"], "split_sizes": [width] * 2}}


class Dino(nn.Module):
    """Stock DINOv2-L with registers. LiTo normalizes the concatenation, skipping the backbone's final norm."""

    def __init__(self):
        super().__init__()
        self.embeddings = Dinov2Embeddings(1024, 14, 37 ** 2)
        self.register_tokens = nn.Parameter(torch.empty(1, 4, 1024))
        self.layer = nn.ModuleList(Dinov2Layer(1024, 16, False, 1e-6) for _ in range(24))

    def forward(self, rgb):
        x = self.embeddings(rgb)
        x = torch.cat((x[:, :1], self.register_tokens, x[:, 1:]), dim=1)
        features = []
        for i, block in enumerate(self.layer):
            x = block(x)
            check_abort()
            if i in (4, 11, 17, 23):
                features.append(x)
        return F.layer_norm(torch.cat(features, dim=-1).float(), (4096,)).to(x.dtype)


class PatchEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.learnable_model = nn.Conv2d(4, 1024, 14, stride=14)
        self.learnable_paddings = nn.Parameter(torch.empty(5, 1024))

    def forward(self, rgba):
        x = self.learnable_model(rgba.to(self.learnable_paddings.dtype)).flatten(2).transpose(1, 2)
        return torch.cat((self.learnable_paddings[None], x), dim=1)


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(width))
        self.eps = eps

    def forward(self, x, variance=None, heads=None):
        if variance is not None:
            weight = self.scale.view(-1, x.shape[-1])[heads.start:heads.stop].flatten()
            return (x.flatten(2).float() * torch.rsqrt(variance + self.eps)).to(x.dtype).mul_(weight).view_as(x)
        # Also used on activations which are still needed by the residual.
        return F.rms_norm(x, (self.scale.numel(),), self.scale, self.eps)


class Attention(nn.Module):
    """Global or windowed, with q/k RMS over all heads, before splitting them up."""

    def __init__(self, dim, width, heads, context=None):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        if context is not None:
            self.layernorm_q = nn.LayerNorm(dim)
            self.layernorm_kv = nn.LayerNorm(context)
        self.linear_q = nn.Linear(dim, width)
        self.linear_k = nn.Linear(context or dim, width)
        self.linear_v = nn.Linear(context or dim, width)
        self.linear_out = nn.Linear(width, dim)
        self.rmsnorm_q = RMSNorm(width, 1e-8)
        self.rmsnorm_k = RMSNorm(width, 1e-8)

    def normalize(self, query, key, group):
        for index, (tensor, norm, heads) in enumerate(((query, self.rmsnorm_q, group.q), (key, self.rmsnorm_k, group.kv))):
            if tensor is None:
                continue
            if group.mean_squares is None:
                if ops.rms_norm_(tensor.flatten(2), norm.eps, norm.scale) is None:
                    attention_kit.rows_(tensor, lambda x, start, end: norm(x.flatten(2)).view_as(x))
            else:
                attention_kit.rows_(tensor, lambda x, start, end: norm(x, group.mean_squares[index][:, start:end], heads))

    def forward(self, x_list, residual, gate=None, windows=None):
        return attention_kit.qkv_attention(x_list, self.linear_q, self.linear_k, self.linear_v, self.heads, self.head_dim, self.normalize,
                                           norm_spans_heads=True, attention_fn=windows, out_proj=self.linear_out, residual=residual, gate=gate)

    def cross(self, x, context):
        return attention_kit.cross_qkv_attention([self.layernorm_q(x)], [self.layernorm_kv(context)], self.linear_q, self.linear_k, self.linear_v,
                                                 self.heads, self.head_dim, self.normalize, norm_spans_heads=True, out_proj=self.linear_out, residual=x)


class Fourier(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.register_buffer("freq_bands", torch.empty(count))

    def forward(self, x):
        phases = (x[..., None] * self.freq_bands).flatten(-2)
        return torch.cat((phases.sin(), phases.cos()), dim=-1)


class GeluMLP(nn.Module):
    def __init__(self, dim, hidden, out):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, out)

    def forward(self, x, residual=None):
        if residual is not None:
            return ops.mlp([x], self.fc1, self.fc2, "gelu", residual=residual)
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, dim, heads, mean_flow):
        super().__init__()
        self.attn = Attention(dim, dim, heads)
        self.mean_flow = mean_flow
        if mean_flow:
            self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
            self.attn_scale = nn.Parameter(torch.empty(dim))
            self.mlp_scale = nn.Parameter(torch.empty(dim))
        else:
            self.scale_shift_table = nn.Parameter(torch.empty(6, dim))
            self.cross_attn = Attention(dim, dim, heads, dim)
        self.mlp = nn.Module()
        self.mlp.w1 = nn.Linear(dim, 3072, bias=False)
        self.mlp.w3 = nn.Linear(dim, 3072, bias=False)
        self.mlp.w2 = nn.Linear(3072, dim)

    def forward(self, x, modulation=None, context=None):
        if self.mean_flow:
            self.attn([self.norm1(x)], x, self.attn_scale)
            mlp_input, gate = self.norm2(x), self.mlp_scale
        else:
            shift, scale, gate, shift_m, scale_m, gate_m = (modulation + self.scale_shift_table).unbind(0)
            self.attn([F.layer_norm(x, x.shape[-1:], eps=1e-6).mul_(1 + scale).add_(shift)], x, gate)
            self.cross_attn.cross(x, context)
            # The FM checkpoint uses the normalized sequence itself as its FFN residual.
            x = F.layer_norm(x, x.shape[-1:], eps=1e-6)
            mlp_input, gate = x * (1 + scale_m) + shift_m, gate_m
        return ops.mlp([mlp_input], self.mlp.w1, self.mlp.w2, "swiglu", up=self.mlp.w3, residual=x, gate=gate)


def time_mlp(inputs, dim):
    return nn.Sequential(nn.Linear(inputs, dim), nn.SiLU(), nn.Linear(dim, dim))


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("freqs", torch.empty(128))
        self.mlp = time_mlp(256, dim)

    def forward(self, time, dtype):
        phases = time.view(1, 1) * self.freqs
        return self.mlp(torch.cat((phases.cos(), phases.sin()), dim=-1).to(dtype))


class Generator(nn.Module):
    # These small projections wrap the transformer stack. Keep them with the base to avoid
    # streaming each of the single-element towers again for the next image or texture pass.
    _offload_base_modules = ("time_embedder_dict", "modality_final_layers")

    def __init__(self, mean_flow):
        super().__init__()
        self.mean_flow = mean_flow
        dim = 1536 if mean_flow else 1152
        self.split_linear_modules_map = split_map(dim)
        self.patch_encoder = PatchEncoder()
        self.z_proj = nn.Linear(32, dim)
        self.pos_mtx = nn.Parameter(torch.empty(8192, dim))
        self.cond_embedder = nn.Module()
        self.cond_embedder.register_buffer("y_embedding", torch.empty(5120))
        self.cond_embedder.y_proj = GeluMLP(5120, dim, dim)
        if mean_flow:
            self.cond_pos_mtx = nn.Parameter(torch.empty(96, dim))
            self.time_embedder_dict = nn.ModuleDict({k: TimeEmbedding(dim) for k in ("time_start", "time_end", "time_delta")})
            self.shared_blocks = nn.ModuleList(Block(dim, 24, True) for _ in range(30))
            self.modality_final_layers = nn.ModuleList([nn.Module()])
            self.modality_final_layers[0].norm = RMSNorm(dim)
            self.modality_final_layers[0].linear = nn.Linear(dim, 32)
        else:
            self.z_proj_ln = nn.LayerNorm(dim, eps=1e-6)
            self.pos_proj = nn.Linear(dim, dim)
            self.t_embedder = Fourier(32)
            self.t_proj = time_mlp(64, dim)
            self.t0_proj = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
            self.blocks = nn.ModuleList(Block(dim, 16, False) for _ in range(28))
            self.final_layer = nn.Module()
            self.final_layer.adaLN_modulation = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, 2 * dim))
            self.final_layer.linear = nn.Linear(dim, 32)

    def preprocess_loras(self, model_type, state_dict):
        return convert_lora_keys(state_dict, dict(self.named_modules()), split_linear_modules_map=self.split_linear_modules_map)

    def _embed(self, latent, start, end, features, rgba, guidance):
        dtype = self.pos_mtx.dtype
        context = torch.cat((features, self.patch_encoder(rgba)), dim=-1)
        cond = self.cond_embedder.y_proj(context)
        x = self.z_proj(latent.to(dtype))
        if self.mean_flow:
            times = [embed(t, dtype).expand(32, -1) for embed, t in zip(self.time_embedder_dict.values(), (start, end, end - start))]
            return torch.cat((x + self.pos_mtx, cond, (torch.cat(times) + self.cond_pos_mtx)[None]), dim=1)

        t = self.t_proj(self.t_embedder(start.view(1, 1)).to(dtype))
        modulation = self.t0_proj(t).view(6, -1)
        x = self.z_proj_ln(x) + self.pos_proj(self.pos_mtx)
        branches = [(x, cond)]
        if guidance > 1:
            # Dropout replaces every image token with the same learned vector.
            branches.append((x.clone(), self.cond_embedder.y_proj(self.cond_embedder.y_embedding.view(1, 1, -1))))
        return branches, t, modulation

    def _output(self, x, guidance, t=None):
        if self.mean_flow:
            head = self.modality_final_layers[0]
            return head.linear(head.norm(x[:, :self.pos_mtx.shape[0]])).float()
        shift, scale = self.final_layer.adaLN_modulation(t).chunk(2, dim=-1)
        velocities = [self.final_layer.linear(F.layer_norm(seq, seq.shape[-1:], eps=1e-6) * (1 + scale) + shift).float() for seq, _ in x]
        return velocities[0] if guidance <= 1 else velocities[1].lerp(velocities[0], guidance)

    def forward(self, latent, start, end, features, rgba, guidance):
        with cuda_graphs.scope():
            x = cuda_graphs.pooled(self, self._embed, latent, start, end, features, rgba, guidance)
            if self.mean_flow:
                for block in self.shared_blocks:
                    x = block(x)
                    check_abort()
                return cuda_graphs.pooled(self, self._output, x, guidance)
            branches, t, modulation = x
            del x
            for block in self.blocks:
                for i, (seq, cond) in enumerate(branches):
                    branches[i] = (block(seq, modulation, cond), cond)
                    check_abort()
            return cuda_graphs.pooled(self, self._output, branches, guidance, t)
