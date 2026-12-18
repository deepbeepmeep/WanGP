# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# DeepSeek-V2 decoder with multi-head attention (use_mla=False: DeepSeek-OCR and its derivatives), written for the LM engine after the
# DeepSeek-OCR release (MIT, modeling_deepseekv2.py): Llama attention with split-half RoPE, a dense MLP in the first layers, then DeepSeek
# MoE (softmax top-k routing, routed experts as MMGP expert banks, always-on shared experts).
import torch
from torch import nn
from mmgp import cuda_graphs, runtime
from mmgp.expert_compute import RoutedExperts

from ..layers.activation import SiluAndMul
from ..layers.attention import Attention
from ..layers.layernorm import RMSNorm
from ..layers.linear import ColumnParallelLinear, RowParallelLinear
from ..layers.moe import SoftmaxRouter, routed_experts
from ..layers.rotary_embedding import RotaryEmbedding
from ..utils.context import get_context
from .base import LMEngineModel

STREAMED_PAIRS = 512  # prompt passes of more pairs (rows x experts) bring each expert out of VRAM over the bus once rather than computing its rows on the CPU


class DeepseekV2Attention(nn.Module):
    def __init__(self, config, rotary_emb):
        super().__init__()
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = config.hidden_size // self.num_heads
        bias = getattr(config, "attention_bias", False)
        self.q_proj = ColumnParallelLinear(config.hidden_size, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = ColumnParallelLinear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = ColumnParallelLinear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = RowParallelLinear(self.num_heads * self.head_dim, config.hidden_size, bias=bias)
        object.__setattr__(self, "rotary_emb", rotary_emb)  # the model's table, outside the blocks (one copy, not one per layer)
        self.attn = Attention(self.num_heads, self.head_dim, self.head_dim ** -0.5, self.num_kv_heads)

    def forward(self, positions, x):
        q = self.q_proj(x).view(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(-1, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(-1, self.num_kv_heads, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        return self.o_proj(self.attn(q, k, v).flatten(1, -1))


class DeepseekV2MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = ColumnParallelLinear(hidden_size, intermediate_size, bias=False)
        self.up_proj = ColumnParallelLinear(hidden_size, intermediate_size, bias=False)
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=False)
        self.act_fn = SiluAndMul()

    def forward(self, x):
        return self.down_proj(self.act_fn(torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1)))


class DeepseekV2MoE(nn.Module):
    def __init__(self, config, use_triton=False):
        super().__init__()
        self.gate = SoftmaxRouter(config.hidden_size, config.n_routed_experts, config.num_experts_per_tok, getattr(config, "norm_topk_prob", False),
                                  getattr(config, "routed_scaling_factor", 1.0))
        self.experts = RoutedExperts(config.n_routed_experts, config.hidden_size, config.moe_intermediate_size, activation="swiglu", device="meta", use_triton=use_triton)
        self.experts.streamed_pairs = STREAMED_PAIRS
        self.experts.doorbell_free = True  # with every expert in VRAM, decoding passes leave out the CPU expert job (the same bits)
        self.shared_experts = DeepseekV2MLP(config.hidden_size, config.moe_intermediate_size * config.n_shared_experts)

    def forward(self, x):
        ids, weights = self.gate(x)
        shared = []
        # the shared experts read nothing of the routed ones: queued while the CPU computes the experts out of VRAM (decoding passes)
        routed = routed_experts(self.experts, x, ids, weights, None, lambda: shared.append(self.shared_experts(x)))
        return routed + shared[0]


class DeepseekV2DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx, rotary_emb, use_triton=False):
        super().__init__()
        self.self_attn = DeepseekV2Attention(config, rotary_emb)
        moe = config.n_routed_experts is not None and layer_idx >= config.first_k_dense_replace and layer_idx % getattr(config, "moe_layer_freq", 1) == 0
        self.mlp = DeepseekV2MoE(config, use_triton) if moe else DeepseekV2MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, residual):
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


def _run_layer(index, layer, carry, positions):
    hidden_states, residual = carry
    carry.clear()
    result = list(layer(positions, hidden_states, residual))
    runtime.checkpoint()
    return result


class DeepseekV2Model(nn.Module):
    def __init__(self, config, use_triton=False):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        head_dim = config.hidden_size // config.num_attention_heads
        self.rotary_emb = RotaryEmbedding(head_dim, head_dim, config.max_position_embeddings, getattr(config, "rope_theta", 10000.0), use_triton=use_triton)
        self.layers = nn.ModuleList([DeepseekV2DecoderLayer(config, index, self.rotary_emb, use_triton) for index in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class DeepseekV2ForCausalLM(LMEngineModel):
    """The LM engine's DeepSeek-V2 (MHA): forward(input_ids, positions, inputs_embeds) over the flattened tokens of the pass; compute_logits applies the
    head to the last token of each sequence of a prompt pass."""
    _lm_engine_tower_prefix = "model.layers."
    _lm_engine_adaptive_experts = True  # its routing follows the picture: its GPU experts follow the routing

    def __init__(self, config, use_triton=False):
        super().__init__()
        self.config = config
        self.model = DeepseekV2Model(config, use_triton)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def embed_tokens(self):
        return self.model.embed_tokens

    @property
    def layers(self):
        return self.model.layers

    def forward(self, input_ids=None, positions=None, inputs_embeds=None, **_kwargs):
        hidden_states = self.model.embed_tokens(input_ids.view(-1)) if inputs_embeds is None else inputs_embeds.reshape(-1, inputs_embeds.shape[-1])
        # embedded prompts carry multimodal position rows [3, 1, tokens]: the three are equal for a text model
        positions = positions.reshape(-1) if positions.ndim == 1 else positions.reshape(positions.shape[0], -1)[0]
        # MMGP: inside a graph scope, each run of layers kept in VRAM is one graph, the streamed layers go through their hooks
        hidden_states, residual = cuda_graphs.run_blocks(self, self.model.layers, _run_layer, [hidden_states, None], positions)
        hidden_states, _ = self.model.norm(hidden_states, residual)
        return hidden_states

    def lm_engine_graph_forward(self, input_ids, positions, outputs, draft_features=None):
        """A decoding pass of the engine (cuda_graphs.run stage): the hidden states of input_ids written into outputs."""
        outputs.copy_(self(input_ids, positions).view(outputs.shape))

    def compute_logits(self, hidden_states):
        context = get_context()
        if context.is_prefill and context.cu_seqlens_q is not None:
            hidden_states = hidden_states[context.cu_seqlens_q[1:] - 1]
        return self.lm_head(hidden_states)
