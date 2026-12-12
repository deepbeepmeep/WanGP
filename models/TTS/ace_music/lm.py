# Adapted from ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash, Apache-2.0, see LICENSE-APACHE-2.0.txt).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Physical Flash weights with one independent LMGP state per logical visit."""
from copy import deepcopy
import math
import weakref

import torch
from torch import nn
from torch.nn import functional as F
from mmgp import cuda_graphs, offload
from shared.llm_engines.lmgp.models.qwen3_5 import Qwen3_5Block, Qwen3_5ForCausalLM
from shared.llm_engines.lmgp.vllm_support import configure_engine_kernels
from shared.prompt_enhancer.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from shared.utils.phase_progress import GenerationAborted

CONTEXT = 32768


class LoopInjection(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.projection = nn.Linear(width, width, bias=False)
        self.dt_bias = nn.Parameter(torch.empty(width))
        self.log_a = nn.Parameter(torch.empty(width))
        self.eps = eps

    def prepare(self):
        step = F.softplus(self.dt_bias.float())
        self.register_buffer("scale", step.to(self.dt_bias.dtype), persistent=False)
        self.register_buffer("decay", torch.exp(-step * self.log_a.float().exp()).to(self.dt_bias.dtype), persistent=False)
        # Match the released NanoVLLM reference. Absolute positions are stable across prefill and decode.
        generator = torch.Generator(device="cpu").manual_seed(42)
        width = self.dt_bias.numel()
        initial = torch.empty(CONTEXT, width, dtype=self.dt_bias.dtype, device="cpu")
        for rows in initial.split(1024):
            rows.copy_(torch.randn(rows.shape, device="cpu", dtype=torch.float32, generator=generator) / math.sqrt(width))
        self.register_buffer("initial", initial, persistent=False)

    def forward(self, hidden, positions, write):
        if write is None:
            write = self.projection(hidden) * self.scale
            hidden = self.initial[positions]
        value, anchor = (hidden * self.decay).float(), write.float()
        coeff = (value * anchor).sum(-1, keepdim=True) / (anchor.square().sum(-1, keepdim=True) + self.eps)
        return (value - coeff * anchor).to(write.dtype) + write, write


class LoopEntry(Qwen3_5Block):
    """The first block of each visit of the loop, with the injection that opens the visit. The injection runs inside the block's call:
    MMGP loads its weights with the block, and the CUDA graph of a run of blocks kept in VRAM keys and reads them as weights."""

    def forward(self, x_list, position_embeddings, layer_idx, positions, write):
        hidden, residual = x_list
        x_list.clear()
        hidden, write = self.injection(hidden + residual, positions, write)
        del residual
        hidden, residual = super().forward([hidden, None], position_embeddings, layer_idx)
        return hidden, residual, write


class FlashLM(Qwen3_5ForCausalLM):
    _convertWeightsFloatTo = None
    # one LM runtime for the whole context (the VRAM _mm_runtime_vram leaves for it): every stage reuses its KV cache, so its graphs stay
    _prompt_enhancer_min_model_len_hint = CONTEXT

    def __init__(self, spec, features):
        config = Qwen3_5TextConfig(**spec["lm"])
        config._prompt_enhancer_safe_legacy = not features.triton
        config._prompt_enhancer_flash_attention = features.flash
        config.max_position_embeddings = CONTEXT
        super().__init__(config)
        loop = spec["loop"]
        start, length, _ = loop["layout"]
        self.entries = tuple(start + i * length for i in range(loop["depth"]))
        entry = self.blk[start] = LoopEntry(config, start)
        entry._owner, entry.injection = weakref.ref(self), LoopInjection(config.hidden_size, loop["ortho_eps"])
        self._lm_engine_mmgp = True
        self._lm_engine_mmgp_graphs = features.graphs
        self._mm_pinned_pool = True
        self._mm_runtime_vram = CONTEXT * (8 * 2 * config.num_key_value_heads * config.head_dim * 2) + (32 << 20)
        self._mm_cpu_compute_reserve = self._mm_runtime_vram + (512 << 20)

    def checkpoint_names(self, sd, quant_map, tied):
        # the released files keep the injection at the root: it belongs to the loop's first block
        rename = lambda names: names and {f"blk.{self.entries[0]}." + k if k.startswith("injection.") else k: v for k, v in names.items()}
        return rename(sd), rename(quant_map), {"token_embd.weight": ["output.weight"]}

    @classmethod
    def load(cls, spec, path, features, abort):
        with torch.device("meta"):
            model = cls(spec, features)
        offload.load_model_data(model, path, preprocess_sd=model.checkpoint_names, default_dtype=torch.bfloat16)
        model.output.weight = model.token_embd.weight
        model.eval().requires_grad_(False)
        model.blk[model.entries[0]].injection.prepare()
        model.abort = abort
        # The engine enumerates attention and GDN modules. A repeated module would overwrite its first visit's state.
        start, length, _ = spec["loop"]["layout"]
        core = model.blk[start:start + length]
        for entry in model.entries[1:]:
            visit = deepcopy(core, {id(t): t for t in (*core.parameters(), *core.buffers())})
            model.blk = model.blk[:entry] + visit + model.blk[entry:]
        model.config.layer_types = [block.layer_type for block in model.blk]
        model.config.num_hidden_layers = len(model.blk)
        for block in model.blk:
            if block.layer_type == "linear_attention":
                block._log_ssm_a = True
                block._gdn_state_dtype = torch.float32
        configure_engine_kernels(model, features)
        return model

    def _step(self, index, block, carry, positions, rotary):
        hidden, residual, write = carry
        carry.clear()
        if index in self.entries:
            hidden, residual, write = block([hidden, residual], rotary, layer_idx=index, positions=positions, write=write)
        else:
            hidden, residual = block([hidden, residual], rotary, layer_idx=index)
        if self.abort():
            raise GenerationAborted
        return [hidden, residual, write if index < self.entries[-1] else None]

    def forward(self, input_ids, positions, **kwargs):
        hidden = self.token_embd(input_ids.reshape(1, -1))
        positions = positions.reshape(1, -1)
        rotary = self.rotary_emb(hidden, positions)
        carry = [hidden, None, None]
        del hidden
        hidden, residual, _ = cuda_graphs.run_blocks(self, self.blk, self._step, carry, positions, rotary)
        return self.output_norm.forward_list([hidden, residual])[0]
