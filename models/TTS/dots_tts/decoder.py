# Adapted from studio-dots-ai/dots.tts, dots.tts Team, Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Continuous audio feedback into Qwen2.5. Two causal streams, with distinct clocks and KV caches."""
import torch
from torch import nn
from mmgp import cuda_graphs
from shared import attention_kit
from shared.kernels import ops
from shared.llm_engines.lmgp.layerwise import cached_attention
from shared.utils.lora_mapping import convert_lora_keys

DTYPE = torch.bfloat16
RMS_EPS = torch.finfo(torch.float32).eps


def rope_table(length, dim, base, device):
    inv = base ** (-torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
    phase = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv)
    return torch.stack((phase.cos(), phase.sin()), -1)[:, None]


def cache_tensors(owner, shapes, device):
    state = cuda_graphs.state_tensors(owner, "speech", [(shape, DTYPE) for shape in shapes], device)
    for tensor in state:
        tensor.zero_()
    return tuple(state)


class Attention(nn.Module):
    def __init__(self, *, language=False, flow=False):
        super().__init__()
        self.heads, self.kv_heads, self.dim = (12, 2, 128) if language else (16, 16, 64)
        width = self.heads * self.dim
        self.q_proj = nn.Linear(width, width, bias=language)
        self.k_proj = nn.Linear(width, self.kv_heads * self.dim, bias=language)
        self.v_proj = nn.Linear(width, self.kv_heads * self.dim, bias=language)
        self.o_proj = nn.Linear(width, width, bias=not language)
        self.q_norm = nn.RMSNorm(self.dim, eps=RMS_EPS) if flow else None
        self.k_norm = nn.RMSNorm(self.dim, eps=RMS_EPS) if flow else None

    def forward(self, x, cache, positions, rope, residual, *, features=None, mask=None, gate=None):
        def normalize(q, k, group):
            if self.q_norm is not None:
                ops.split_half_norm_rope_(q, k, rope, None, self.q_norm, self.k_norm)
            elif rope is not None:
                for value in (q, k):
                    if value is not None:
                        ops.paired_rope_(value, rope[..., 0], rope[..., 1])

        def quantize(q, k, group, core, settings):
            return ops.split_half_norm_rope_quant_(q, k, rope, self.q_norm, self.k_norm, core, settings)

        def causal(qkv, group):
            return cached_attention(qkv, group, cache, positions, cache.shape[2], features, triton_cache=True)

        def history(which, projected, heads):
            # Previous patch rows are committed causally. The current noisy rows attend each
            # other and are replaced by the clean history projection on the next call.
            rows = cache[which - 1, :, :, heads.start:heads.stop]
            rows.index_copy_(1, positions, projected)
            return rows.clone()

        return attention_kit.qkv_attention(
            [x], self.q_proj, self.k_proj, self.v_proj, self.heads, self.dim, normalize,
            kv_heads=self.kv_heads, out_proj=self.o_proj, residual=residual, gate=gate,
            attention_fn=causal if mask is None else None, kv_prefix=history if mask is not None else None,
            attention_mask=mask, fused_quant=quantize if mask is not None else None)


class FeedForward(nn.Module):
    def __init__(self, flow=False):
        super().__init__()
        self.fc1 = nn.Linear(1024, 4096)
        self.act = nn.GELU(approximate="tanh") if flow else nn.SiLU()
        self.fc2 = nn.Linear(4096, 1024)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SemanticLayer(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.features = features
        self.attn_norm = nn.RMSNorm(1024, eps=RMS_EPS)
        self.attn = Attention()
        self.ffn_norm = nn.RMSNorm(1024, eps=RMS_EPS)
        self.ffn = FeedForward()

    def forward(self, x, cache, positions, rope):
        x = self.attn(self.attn_norm(x), cache, positions, None, x, features=self.features)
        return x + self.ffn(self.ffn_norm(x))


class LanguageLayer(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.features = features
        self.input_layernorm = nn.RMSNorm(1536, eps=1e-6)
        self.post_attention_layernorm = nn.RMSNorm(1536, eps=1e-6)
        self.self_attn = Attention(language=True)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(1536, 8960, bias=False)
        self.mlp.up_proj = nn.Linear(1536, 8960, bias=False)
        self.mlp.down_proj = nn.Linear(8960, 1536, bias=False)

    def forward(self, x, cache, positions, rope):
        x = self.self_attn(self.input_layernorm(x), cache, positions, rope, x, features=self.features)
        hidden = self.post_attention_layernorm(x)
        return x + self.mlp.down_proj(ops.swiglu([self.mlp.gate_proj(hidden), self.mlp.up_proj(hidden)], packed=False))


class SpeechLM(nn.Module):
    def __init__(self, features, check):
        super().__init__()
        self.check = check
        self.patch_encoder = nn.Module()
        self.patch_encoder.ds_proj = nn.Conv1d(128, 128, 2, stride=2)
        self.patch_encoder.in_proj = nn.Linear(128, 1024)
        self.patch_encoder.encoder = nn.Module()
        self.patch_encoder.encoder.layers = nn.ModuleList(SemanticLayer(features) for _ in range(24))
        self.patch_encoder.out_proj = nn.Linear(2048, 1536)
        self.llm = nn.Module()
        self.llm.model = nn.Module()
        self.llm.model.embed_tokens = nn.Embedding(151672, 1536)
        self.llm.model.layers = nn.ModuleList(LanguageLayer(features) for _ in range(28))
        self.llm.model.norm = nn.RMSNorm(1536, eps=1e-6)
        self.eos_proj = nn.Sequential(nn.Linear(1536, 1536), nn.SiLU(), nn.Linear(1536, 2))
        self._mm_pinned_pool = True
        self._mm_runtime_vram = self._mm_cpu_compute_reserve = 256 << 20

    def preprocess_loras(self, model_type, state_dict):
        return convert_lora_keys(state_dict, dict(self.named_modules()))

    def allocate(self, patches, rows, device):
        shapes = [(2, 1, patches * 2, 16, 64)] * 24 + [(2, 1, rows, 2, 128)] * 28
        caches = cache_tensors(self, shapes, device)
        return caches[:24], caches[24:]

    def _step(self, index, block, carry, caches, positions, rope):
        self.check()
        return [block(carry.pop(), caches[index], positions, rope)]

    def _layers(self, layers, x, caches, positions, rope=None, completed=None):
        if completed is not None:
            for index, block in enumerate(layers):
                x = self._step(index, block, [x], caches, positions, rope)[0]
                completed()
            return x
        return cuda_graphs.run_blocks(self, layers, self._step, [x], caches, positions, rope)[0]

    def encode_audio(self, latents, tail, caches, positions, completed=None):
        # The stride-two causal projection sees one sample from the preceding patch.
        encoder = self.patch_encoder
        raw = latents.transpose(1, 2).to(DTYPE)
        x = encoder.ds_proj(torch.cat((tail, raw), -1)).transpose(1, 2)
        x = self._layers(encoder.encoder.layers, encoder.in_proj(x), caches, positions, completed=completed)
        return encoder.out_proj(x.reshape(1, -1, 2048)), raw[..., -1:].contiguous()

    def forward(self, embeddings, caches, positions, rope, completed=None):
        lm = self.llm.model
        x = self._layers(lm.layers, embeddings, caches, positions, rope, completed)
        hidden = lm.norm(x)
        return hidden, self.eos_proj(hidden[:, -1:]).softmax(-1)[0, 0, 1] > .8
