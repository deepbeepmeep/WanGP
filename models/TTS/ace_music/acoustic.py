# Adapted from ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash, Apache-2.0, see LICENSE-APACHE-2.0.txt).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Single-song Flash acoustic towers, packed without padding."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from mmgp import runtime
from shared import attention_kit
from shared.attention import pay_attention
from shared.kernels import ops
from shared.prompt_enhancer.qwen3_5 import modeling_qwen3_5 as qwen
from shared.prompt_enhancer.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import GenerationAborted


def _read(query, key, value, start, group=None):
    """The learned rows have a separate softmax, only for the audio suffix."""
    def rows(t):
        t = t.unflatten(-1, (-1, query.size(-1)))
        if group is not None:
            t = t[:, group.start:group.stop]
        return t.unsqueeze(0).contiguous()
    return pay_attention([query[:, start:].contiguous(), rows(key), rows(value)])


class Attention(nn.Module):
    def __init__(self, config, causal):
        super().__init__()
        self.causal = causal
        self.heads, self.kv_heads, self.width = config.num_attention_heads, config.num_key_value_heads, config.head_dim
        size = config.hidden_size
        self.q_proj = nn.Linear(size, self.heads * self.width, bias=False)
        self.gate_proj = nn.Linear(size, self.heads * self.width, bias=False)
        self.k_proj = nn.Linear(size, self.kv_heads * self.width, bias=False)
        self.v_proj = nn.Linear(size, self.kv_heads * self.width, bias=False)
        self.o_proj = nn.Linear(self.heads * self.width, size, bias=False)
        self.q_norm = qwen.Qwen3_5RMSNorm(self.width, config.rms_norm_eps)
        self.k_norm = qwen.Qwen3_5RMSNorm(self.width, config.rms_norm_eps)

    def forward(self, x, rope, refiner):
        updates = []

        def normalize(q, k, group):
            # Zero-centred Qwen norms accumulate the offset in FP32.
            ops.split_half_norm_rope_(q, k, rope, None, self.q_norm, self.k_norm, allow_fusion=False)

        def attend(qkv, group, gate):
            if refiner is not None:
                updates.append(_read(qkv[0], *refiner, group.q))
            return ops.sigmoid_gate_(pay_attention(qkv, causal=self.causal), gate)

        output = attention_kit.qkv_attention(
            [x], self.q_proj, self.k_proj, self.v_proj, self.heads, self.width, normalize,
            kv_heads=self.kv_heads, extra_proj=self.gate_proj, attention_fn=attend, out_proj=self.o_proj)
        return output, torch.cat(updates, 2).flatten(2) if updates else None


class DeltaNet(qwen.Qwen3_5GatedDeltaNet):
    def forward(self, x, reverse, refiner):
        if reverse:
            x = x.flip(1)
        batch, length, _ = x.shape
        projected = self.in_proj_qkv(x).transpose(1, 2)
        mixed = F.silu(self.conv1d(projected)[..., :length]).transpose(1, 2)
        q, k, v = (t.reshape(batch, length, -1, self.head_k_dim) for t in mixed.chunk(3, dim=-1))
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
        rule = qwen.chunk_gated_delta_rule if x.is_cuda and qwen.chunk_gated_delta_rule is not None else qwen.torch_chunk_gated_delta_rule
        out, _ = rule(q, k, v, g=g, beta=self.in_proj_b(x).sigmoid(), initial_state=None,
                      output_final_state=False, use_qk_l2norm_in_kernel=True)
        out = self.norm(out.reshape(-1, self.head_v_dim), self.in_proj_z(x).reshape(-1, self.head_v_dim))
        out = self.out_proj(out.reshape(batch, length, -1))
        update = None
        if refiner is not None:
            update = _read(q.flip(1) if reverse else q, *refiner).flatten(2)
        return out.flip(1) if reverse else out, update


class Block(nn.Module):
    def __init__(self, config, index, causal):
        super().__init__()
        self.reverse = not causal and index % 2 == 1
        if config.layer_types[index] == "full_attention":
            self.self_attn = Attention(config, causal)
        else:
            self.linear_attn = DeltaNet(config, index)
        width = config.hidden_size
        self.input_layernorm = qwen.Qwen3_5RMSNorm(width, config.rms_norm_eps)
        self.post_attention_layernorm = qwen.Qwen3_5RMSNorm(width, config.rms_norm_eps)
        self.mlp = qwen.Qwen3_5MLP(config, config.intermediate_size)
        if not causal and index >= 18:
            self.register_buffer("refiner_key", torch.empty(16, width, dtype=torch.bfloat16))
            self.register_buffer("refiner_value", torch.empty(16, width, dtype=torch.bfloat16))
            self.register_buffer("refiner_scale", torch.empty((), dtype=torch.float32))

    def forward(self, hidden, rope, start):
        x = self.input_layernorm(hidden)
        refiner = (self.refiner_key, self.refiner_value, start) if hasattr(self, "refiner_key") else None
        if hasattr(self, "self_attn"):
            mixed, update = self.self_attn(x, rope, refiner)
        else:
            mixed, update = self.linear_attn(x, self.reverse, refiner)
        if update is not None:
            mixed[:, start:].add_((self.refiner_scale * update).to(mixed.dtype))
        residual = hidden + mixed
        return residual + self.mlp(self.post_attention_layernorm(residual))


class Tower(nn.Module):
    def __init__(self, spec, causal):
        super().__init__()
        config = Qwen3_5TextConfig(**spec)
        config._prompt_enhancer_safe_legacy = True
        self.layers = nn.ModuleList(Block(config, i, causal) for i in range(config.num_hidden_layers))
        self.pairs = int(config.head_dim * spec["rope_parameters"]["partial_rotary_factor"]) // 2
        self.theta = spec["rope_parameters"]["rope_theta"]

    def forward(self, hidden, abort, start=None):
        positions = torch.arange(hidden.size(1), dtype=torch.float32, device=hidden.device)
        inv = 1.0 / self.theta ** (torch.arange(self.pairs, device=hidden.device, dtype=torch.float32) / self.pairs)
        angles = torch.outer(positions, inv)
        rope = torch.stack((angles.cos(), angles.sin()), -1).to(hidden.dtype)[None, :, None]
        for layer in self.layers:
            hidden = layer(hidden, rope, start)
            if abort():
                raise GenerationAborted
        return hidden


class Encoder(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.embed_tokens = nn.Embedding(spec["vocab_size"], spec["hidden_size"])
        self.transformer = Tower(spec, True)
        self.norm = qwen.Qwen3_5RMSNorm(spec["hidden_size"], spec["rms_norm_eps"])

    def forward(self, ids, abort):
        return self.norm(self.transformer(self.embed_tokens(ids), abort))


class Flow(nn.Module):
    def __init__(self, spec, text_width):
        super().__init__()
        h = spec["hidden_size"]
        self.target_proj = nn.Linear(128, h)
        self.src_proj = nn.Linear(128, h)
        self.proj_in = nn.Linear(4 * h, h)
        self.proj_out = nn.Linear(h, h)
        self.prompt_proj = nn.Linear(text_width, h)
        self.lyric_proj = nn.Linear(text_width, h)
        self.flow_head = nn.Linear(h, 128)
        self.t_embed = nn.Module()
        self.t_embed.mlp = nn.Sequential(nn.Linear(256, h), nn.SiLU(), nn.Linear(h, h))
        self.embeddings = nn.Module()
        self.embeddings.mask_embed = nn.Embedding(2, h)
        self.embeddings.time_embed = nn.Embedding(4096, h)
        self.embeddings.ace_music_token_embed = nn.Embedding(32768, 512)
        self.embeddings.ace_music_token_proj = nn.Linear(512, h, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, h))
        self.transformer = Tower(spec, False)
        self.final_norm = qwen.Qwen3_5RMSNorm(h, spec["rms_norm_eps"])

    def forward(self, value, silence, codes, time, prompt, lyrics, abort):
        pos = torch.arange(len(codes), device=codes.device)
        marks = torch.where(pos % 5 == 0, pos // 5 + 1, 0)
        dtype = prompt.dtype
        emb = self.embeddings
        features = torch.cat((self.target_proj(value.to(dtype)), self.src_proj(silence.to(dtype)),
                              emb.mask_embed(torch.ones_like(pos)), emb.time_embed(marks)), dim=-1)
        audio = self.proj_in(features) + emb.ace_music_token_proj(emb.ace_music_token_embed(codes))
        freqs = torch.exp(-math.log(10000) * torch.arange(128, device=value.device, dtype=torch.float32) / 128)
        phase = time * freqs
        step = self.t_embed.mlp(torch.cat((phase.cos(), phase.sin())).to(dtype).view(1, 1, -1))
        packed = torch.cat((self.prompt_proj(prompt), self.lyric_proj(lyrics),
                            self.vocal_ref_encoder.null_token, step, audio.unsqueeze(0)), dim=1)
        start = packed.size(1) - len(codes)
        hidden = self.transformer(packed, abort, start)
        return self.flow_head(self.proj_out(self.final_norm(hidden[0, start:])))


class Acoustic(nn.Module):
    _convertWeightsFloatTo = None

    def __init__(self, spec):
        super().__init__()
        width = spec["text_tower"]["hidden_size"]
        self.prompt_encoder = Encoder(spec["text_tower"])
        self.lyrics_encoder = Encoder(spec["text_tower"])
        self.model = Flow(spec["tower"], width)
        self.register_buffer("prompt_null_emb", torch.empty(1, width, dtype=torch.bfloat16))
        self.register_buffer("lyrics_null_emb", torch.empty(1, width, dtype=torch.bfloat16))
        self.register_buffer("silence_latents", torch.empty(1, 10000, 128, dtype=torch.float32))

    def prepare(self):
        runtime.lookup_on_cpu(self.prompt_encoder.embed_tokens, self.lyrics_encoder.embed_tokens)

    def forward(self, value, codes, time, prompt, lyrics, abort):
        return self.model(value, self.silence_latents[0, :len(codes)], codes, time, prompt, lyrics, abort)

    def preprocess_loras(self, model_type, sd):
        mapped = convert_lora_keys(sd, dict(self.named_modules()))
        # Upstream q_proj interleaves Q and gate per head. The down factor and alpha are shared.
        for key in list(mapped):
            if ".self_attn.q_proj." not in key or not key.endswith((".lora_B.weight", ".lora_up.weight")):
                continue
            up = mapped[key]
            if up.size(0) != 4096:
                continue
            prefix = key.split(".q_proj.")[0]
            if any(name.startswith(prefix + ".gate_proj.") for name in mapped):
                raise ValueError(f"Adapter supplies both a fused query and a separate gate for {prefix}.")
            query, gate = up.unflatten(0, (8, 2, 256)).unbind(1)
            mapped[key] = query.flatten(0, 1)
            mapped[key.replace(".q_proj.", ".gate_proj.")] = gate.flatten(0, 1)
            for suffix in ("lora_A.weight", "lora_down.weight", "alpha"):
                source = f"{prefix}.q_proj.{suffix}"
                if source in mapped:
                    mapped[f"{prefix}.gate_proj.{suffix}"] = mapped[source]
        return mapped
