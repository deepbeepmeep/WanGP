# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Qwen3.8 Flash-Next (qwen4_exp), written for the LM engine after the Hugging Face Transformers implementation (Apache 2.0,
# models/qwen4_exp/modular_qwen4_exp.py) and llama.cpp's qwen4exp graph (MIT License, src/models/qwen4exp.cpp), with ideas of Strata (MIT License,
# https://github.com/Niko1221/Strata) for running it beyond the VRAM. Hyper-connections keep parallel residual streams, the mixers are the Gated DeltaNet of
# Qwen3.5 (shared with lmgp.models.qwen3_5) and indexed sparse attention, every layer ends in routed experts (MMGP expert banks in their GGUF storage),
# and one layer reads hashed n-gram embeddings from a table left on the drive. One sequence at a time.

import math
import os
import weakref
from contextlib import nullcontext
from copy import copy

import torch
from torch import nn
from torch.nn import functional as F
from mmgp import cuda_graphs, expert_stream, offload, runtime
from mmgp.expert_compute import RoutedExperts

from ..layers import branches, expert_placement
from ..layers.attention_indexed import LAUNCH_QUERIES, IndexedAttention, fused_kernels, rms_norm, rotate_
from ..layers.layernorm import RMSNorm
from ..layers.linear import ColumnParallelLinear, RowParallelLinear
from ..layers.moe import routed_experts, softmax_topk
from ..layers.ngram_table import QUEUED_ROWS
from ..engine.draft_sources import WIDE_ROWS
from ..utils.context import get_context
from . import gdn_ref
from .base import LMEngineModel, OutputStage, last_rows
from .qwen3_5 import Qwen3_5Block, Qwen3_5RMSNormGated, Qwen3_5StaticCache, Qwen3_5TextRotaryEmbedding, _fla_fused_norm_gate
from shared.kernels import expert_rows_triton, lm_parts, pdl
from shared.kernels.dispatch import triton_dtype_supported
from shared.qtypes.gguf import branch_safe, linear_group, swiglu_group

try:
    from shared.kernels import hyper_connection_triton as hc_kernels
except ImportError:
    hc_kernels = None
try:
    from shared.kernels import refusal_edit_triton as refusal_kernels
except ImportError:
    refusal_kernels = None

DRAFT = "draft" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the drafter's norm of the target's streams, one per stream
SHARED_BESIDE = "shared_beside" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the shared expert of a decoding pass computed while the CPU computes the routed experts out of VRAM, until the switches go
FUSED_HC = hc_kernels is not None and "hc" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # validated: a switch for the comparisons of the other work under way
STATE_RING = 256 if WIDE_ROWS else 32  # the token ids and convolution inputs of the n-gram layer, by position: a verification pass and its history (a wide copy window's 128 rows and 9 before them)
PLE_SLOT = 2  # the side stream of the n-gram layer's rows queued ahead (layers.branches: the layers' own branches use the first ones)
PROMPT_CHUNKS = (32768, 24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048, 1024)  # the prompt chunks to choose from
PROMPT_BYTES_PER_TOKEN = 340 << 10  # VRAM of a prompt pass per token: streams, activations, the routed experts' rows
PROMPT_VRAM_MARGIN = 256 << 20  # left free by a prompt pass
PROMPT_GRAPH_ROWS = (32, 64, 128, 256)  # the padded sizes of the short prompt passes the engine replays as graphs (lm_engine_prompt_graph_rows)
PROMPT_GRAPHS = False  # short prompt passes replayed as padded graphs: 20-45 ms saved a read of up to 256 tokens, for the graphs' VRAM; off, eager
UNCENSORED = os.environ.get("WGP_QWEN4_UNCENSORED", "1") != "0"  # the refusal edit of the spec's refusal file applied at load (install_refusal_edit); 0: the stock model, for comparisons


def _last_rows(tokens, count, device):
    """The rows of a pass whose state its last count positions keep: its last rows, or in a padded prompt pass its last real ones (the first repeated where they are fewer)."""
    real = get_context().real_rows
    return slice(tokens - count, None) if real is None else (real.long() - count + torch.arange(count, device=device)).clamp_min(0)


def _rotary_tables(rotary, positions):
    """float32 cos, sin [1, tokens, rotary]: the rotation of queries and keys and of the blocks of the indexer. Computed here rather than by the module, whose
    hook gives its float32 arguments the model's compute dtype."""
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    needed = rotary.table_positions
    if not (positions.is_cuda and torch.cuda.is_current_stream_capturing()):  # an eager pass beyond the registered table (outside the runner): the table its positions need
        needed = max(needed, int(positions.max().item()) + 1)
    table = rotary.freq_table(positions.device, needed)
    if positions.ndim == 2:  # text: the same position on the three axes, which their interleaving keeps
        freqs = table[positions.long()]
    else:
        freqs = rotary.apply_interleaved_mrope(torch.stack([table[positions[axis].long()] for axis in range(3)], dim=0))
    angles = torch.cat((freqs, freqs), dim=-1)
    return angles.cos(), angles.sin()


def _route(linear, rows):
    """A router's product: a router stored in float32 (as llama.cpp's newer conversions keep it) reads float32 rows."""
    return linear(rows.float() if linear.weight.dtype == torch.float32 else rows)


def _grouped_rms(x, weight, hidden, eps):
    """float32 RMS norm of x [..., streams * hidden] over each stream, weighted over all of them."""
    y = x.float().view(*x.shape[:-1], -1, hidden)
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    return y.flatten(-2) * weight.float()


def parts_buffers(module, shapes):
    """The weights of a module of a parts checkpoint (gguf_parts_checkpoint), in the layouts of the LM decoding parts: persistent buffers parts_<name>, where
    lm_parts.registered looks for them, that the loader fills with the file's tensors as they are. shapes: {name: (shape, dtype)}."""
    for name, (shape, dtype) in shapes.items():
        module.register_buffer("parts_" + name, torch.empty(shape, dtype=dtype))


class Qwen4ExpHyperConnection(nn.Module):
    """Mixes the residual streams into a mixer's input and gives the weights injecting its output back into them (a learned mix replacing layer norms)."""
    def __init__(self, config, inject=True, dense=True):
        super().__init__()
        hidden, self.streams = int(config.hidden_size), int(config.hc_count)
        self.hidden, self.eps = hidden, float(config.rms_norm_eps)
        width, rank = hidden * self.streams, int(config.hc_lowrank)
        self.injects = bool(inject)
        if dense:
            self.norm = nn.Parameter(torch.ones(width))
            self.down = ColumnParallelLinear(width, rank, bias=False)
            self.up = ColumnParallelLinear(rank, width, bias=False)
            self.inject = ColumnParallelLinear(width, self.streams, bias=False) if inject else None
        else:  # a parts checkpoint: its read on the LM decoding parts at every pass
            self.norm = self.down = self.up = self.inject = None
            parts_buffers(self, {"norm": ((width,), torch.float32), "down_codes": ((rank, width), torch.uint8), "down_scales": ((rank,), torch.bfloat16), "up_codes": ((width, rank), torch.uint8),
                                 "up_scales": ((width,), torch.bfloat16), **({"inject": ((self.streams, width), torch.bfloat16)} if inject else {})})
        self._lock_dtype = torch.float32  # precision lock of its own float32 norm weights; its linears are not concerned

    PARTS = ("norm", "down_codes", "down_scales", "up_codes", "up_scales", "inject")

    @property
    def parts(self):
        """The weights of its read on the LM decoding parts (attach_parts) once they are in VRAM, else None."""
        return lm_parts.registered(self, self.PARTS)

    def fused(self, state):
        """The fused kernels: a few rows of a float32 state on a GPU whose Triton computes in the dtype of the projections, these in VRAM (MMGP's CPU compute may keep them in RAM)."""
        if self.down is None:  # a parts checkpoint: the rows of the parts' decoding kernels
            return state.is_cuda and state.dtype == torch.float32 and state.numel() <= lm_parts.MAX_ROWS * state.shape[-1] and self.parts is not None
        return (FUSED_HC and state.is_cuda and state.dtype == torch.float32 and state.numel() <= hc_kernels.MAX_ROWS * state.shape[-1] and triton_dtype_supported(state.device, self.down.weight.dtype)
                and hc_kernels.supported(self.down.weight) and hc_kernels.supported(self.up.weight) and self.norm.is_cuda and (self.inject is None or hc_kernels.supported(self.inject.weight)))

    def fused_rows(self, state):
        """The fused norms and mixes of a pass of many rows, BLAS keeping the projections."""
        return self.down is not None and FUSED_HC and state.is_cuda and state.dtype == torch.float32 and triton_dtype_supported(state.device, self.down.weight.dtype) and self.down.weight.dtype == torch.bfloat16 and self.norm.is_cuda

    def rows_parts(self, state):
        """The weights of its read on the LM decoding parts for a pass of more rows than their decoding kernels take (state [tokens, streams * hidden]), else None."""
        return self.parts if state.dtype == torch.float32 and lm_parts.serves_rows(state) else None

    def _read_rows_parts(self, tensors, state, output, weights):
        """read_rows on the LM decoding parts, in their forms for any number of rows: the norm of the streams with the inject weights, the down projection, then the up
        projection with the mix of the streams (BF16, as their decoding pass gives it)."""
        parts, tokens, device = lm_parts.library(state.device), state.shape[0], state.device
        norm, down_codes, down_scales, up_codes, up_scales, inject = tensors
        if output is not None:
            hc_kernels.combine_(state, output, weights, self.streams, self.hidden)
        normed = torch.empty(tokens, self.streams * self.hidden, dtype=torch.bfloat16, device=device)
        connection = None if inject is None else torch.empty(tokens, self.streams, dtype=torch.float32, device=device)
        parts.gr_norm(state, norm, inject, normed, connection)
        low = parts.linear_fp8(normed, down_codes, down_scales, parts.SILU_QUARTER, torch.empty(tokens, down_codes.shape[0], dtype=torch.bfloat16, device=device))
        return parts.linear_fp8(low, up_codes, up_scales, parts.GR_MIX, torch.empty(tokens, self.hidden, dtype=torch.bfloat16, device=device), xn=normed), connection

    def read_rows(self, state, output=None, weights=None):
        """state [tokens, streams * hidden]: (mixed, weights), the output of the mixer before it injected first into state, in place."""
        tensors = self.rows_parts(state)
        if tensors is not None:
            return self._read_rows_parts(tensors, state, output, weights)
        normed, low = hc_kernels.norm_rows(state, self.norm, self.eps, self.streams, self.hidden, output, weights)
        gate = self.up(F.silu(self.down(low) / self.streams))
        injection = None if self.inject is None else (self.inject(low).float() / self.streams).sigmoid() * 2
        low = None
        return hc_kernels.mix_rows(gate, normed, self.streams, self.hidden, self.down.weight.dtype), injection

    def read(self, state, output=None, weights=None, unrounded=None):
        """The fused kernels on rows [tokens, streams * hidden], with the injection of a previous output if any (see hc_kernels.read)."""
        weights_parts = self.parts if lm_parts.serves(state) else None
        if weights_parts is not None:
            return self._read_parts(weights_parts, state, output, weights, unrounded)
        weights_parts = self.rows_parts(state)
        if weights_parts is not None:  # more rows than their decoding kernels take
            state = state if output is None else state.clone()
            mixed, connection = self._read_rows_parts(weights_parts, state, output, weights)
            if unrounded is not None:
                unrounded.copy_(mixed)
            return mixed, connection, state
        return hc_kernels.read(state, self.norm, self.down.weight, self.up.weight, None if self.inject is None else self.inject.weight, self.streams, self.hidden, self.eps, self.down.weight.dtype, output, weights, unrounded)

    def _read_parts(self, tensors, state, output, weights, unrounded):
        """read() on the LM decoding parts (shared.kernels.lm_parts), two launches: the norm of the streams with the inject weights and the down projection, then the up
        projection with the mix of the streams. The normed streams and the mix are rounded to BF16 where WanGP's kernels keep them in float32 (unrounded receives the
        BF16 mix). The output of the mixer before this connection is injected by WanGP's kernel: the parts write it from the epilogue of the mixer's output projection,
        the next part to come."""
        parts, tokens, device = lm_parts.library(state.device), state.shape[0], state.device
        norm, down_codes, down_scales, up_codes, up_scales, inject = tensors
        if output is not None:
            state = hc_kernels.combine_(state.clone(), output, weights, self.streams, self.hidden)
        normed = torch.empty(tokens, self.streams * self.hidden, dtype=torch.bfloat16, device=device)
        connection = None if inject is None else torch.empty(tokens, self.streams, dtype=torch.float32, device=device)
        low = torch.empty(tokens, down_codes.shape[0], dtype=torch.bfloat16, device=device)
        parts.gr_norm_down(state, norm, inject, down_codes, down_scales, normed, connection, low)
        mixed = torch.empty(tokens, self.hidden, dtype=torch.bfloat16, device=device)
        parts.linear_fp8(low, up_codes, up_scales, parts.GR_MIX, mixed, xn=normed)
        if unrounded is not None:
            unrounded.copy_(mixed)
        return mixed, connection, state

    def forward(self, state):
        if self.fused(state):
            mixed, weights, _ = self.read(state.reshape(-1, state.shape[-1]))
            mixed = mixed.view(*state.shape[:-1], self.hidden)
            return (mixed, weights.view(*state.shape[:-1], self.streams)) if self.injects else mixed
        rows = state.reshape(-1, state.shape[-1])
        tensors = self.rows_parts(rows)
        if tensors is not None:
            mixed, weights = self._read_rows_parts(tensors, rows, None, None)
            mixed = mixed.view(*state.shape[:-1], self.hidden)
            return (mixed, weights.view(*state.shape[:-1], self.streams)) if self.injects else mixed
        dtype = self.down.weight.dtype  # the compute dtype of its projections
        normed = _grouped_rms(state, self.norm, self.hidden, self.eps)
        low = normed.to(dtype)
        gate = self.up(F.silu(self.down(low) / self.streams)).float().sigmoid()
        mixed = (gate * normed).view(*state.shape[:-1], self.streams, self.hidden).mean(-2).to(dtype)
        if self.inject is None:
            return mixed
        return mixed, (self.inject(low).float() / self.streams).sigmoid() * 2

    @staticmethod
    def combine(state, output, weights):
        """The mixer's output injected into every stream, each with its weight. A pass of many tokens owns its streams and writes them in place: the VRAM of a copy of the streams less."""
        if expert_stream.ENABLED and state.shape[-2] > QUEUED_ROWS:
            hidden, output = output.shape[-1], output.float()
            for stream in range(weights.shape[-1]):
                state[..., stream * hidden:(stream + 1) * hidden].add_(output * weights[..., stream:stream + 1])
            return state
        return state + (output.float().unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


class Qwen4ExpMoE(nn.Module):
    """Routed experts (softmax top-k, an MMGP expert bank) and a shared expert behind a sigmoid gate."""
    def __init__(self, config, use_triton=False, dense=True):
        super().__init__()
        hidden, intermediate = int(config.hidden_size), int(config.moe_intermediate_size)
        self.top_k = int(config.num_experts_per_tok)
        self.router = ColumnParallelLinear(hidden, int(config.num_experts), bias=False) if dense else None
        self.experts = RoutedExperts(int(config.num_experts), hidden, intermediate, activation="swiglu", use_triton=use_triton)
        self.experts.streamed_pairs = 1 if use_triton else None  # the passes that do not run queued (more rows than QUEUED_ROWS)
        self.experts.doorbell_free = True  # with every expert in VRAM, decoding passes leave out the CPU expert job (its ask, wait and read kernels: ~11 us a layer on Qwen4), the same bits
        shared = int(config.shared_expert_intermediate_size)
        if dense:
            self.shared_router = ColumnParallelLinear(hidden, 1, bias=False)
            self.shared_gate = ColumnParallelLinear(hidden, shared, bias=False)
            self.shared_up = ColumnParallelLinear(hidden, shared, bias=False)
            self.shared_down = RowParallelLinear(shared, hidden, bias=False)
        else:  # a parts checkpoint: the router with the shared expert's gate as its last row, the shared expert's gate | up and down projections
            self.shared_router = self.shared_gate = self.shared_up = self.shared_down = None
            parts_buffers(self, {"router": ((int(config.num_experts) + 1, hidden), torch.bfloat16), "gate_up_codes": ((2 * shared, hidden), torch.uint8), "gate_up_scales": ((2 * shared,), torch.bfloat16),
                                 "down_codes": ((hidden, shared), torch.uint8), "down_scales": ((hidden,), torch.bfloat16)})

    PARTS = ("router", "gate_up_codes", "gate_up_scales", "down_codes", "down_scales", "ones")

    @property
    def parts(self):
        """The weights of its router and shared expert on the LM decoding parts (attach_parts) once they are in VRAM, else None."""
        return lm_parts.registered(self, self.PARTS)

    def forward(self, x):
        rows = x.reshape(-1, x.shape[-1])
        ids, weights = softmax_topk(_route(self.router, rows), self.top_k, True)
        output = routed_experts(self.experts, rows, ids, weights.float()).float()
        ids = weights = None
        shared = self.shared_down(F.silu(self.shared_gate(rows)) * self.shared_up(rows)).float()
        output = output + _route(self.shared_router, rows).float().sigmoid() * shared
        return output.view(x.shape).to(x.dtype)

    def fused(self, hc, state):
        return hc.fused(state) and (self.parts is not None if self.router is None else self.router.weight.is_cuda and self.shared_router.weight.is_cuda)

    def _shared_mid(self, mixed):
        """silu(gate) * up of the shared expert: in one launch where the GGUF kernels fuse them, else its two projections from one quantization of the input."""
        mid = swiglu_group(self.shared_gate, self.shared_up, mixed)
        return hc_kernels.silu_product(*linear_group((self.shared_gate, self.shared_up), mixed)) if mid is None else mid

    def forward_after(self, hc, state, output, weights, owner=None):
        """The second half of a layer on the fused kernels: the output of its mixer injected (state, output, weights [1, tokens, ...]), the streams read through hc, the experts,
        their output injected. The rows of the routed experts stay in float32, in the host job's payload along with the routing. owner: a weak reference to the model, for
        the shared expert as a concurrent branch of the graph (layers.branches) beside the router and the routed experts."""
        state, output, weights = state[0], None if output is None else output[0], weights[0]  # no output: the mixer's projection wrote it into the streams
        tokens, hidden = state.shape[0], hc.hidden
        payload = torch.empty(tokens * hidden + 2 * tokens * self.top_k, dtype=torch.int32, device=state.device)
        rows = payload[:tokens * hidden].view(torch.float32).view(tokens, hidden)
        # the experts' kernels read the BF16 mix, count their routing and write the streams themselves (no float32 copy of the mix, no count, no combine)
        fuse = "fused" in lm_parts.PARTS and hc.parts is not None and self.parts is not None and lm_parts.serves(state) and self.experts.fused_pass(state.device, tokens, self.top_k)
        mixed, weights, state = hc.read(state, output, weights, None if fuse else rows)
        output = None
        tensors = self.parts if lm_parts.serves(mixed) and mixed.dtype == torch.bfloat16 else None
        if tensors is not None:
            return self._after_parts(tensors, hc, state, mixed, weights, rows, payload, owner, fuse)
        branch = branches.fork(owner, rows) if branch_safe((self.shared_gate, self.shared_up, self.shared_down), mixed) else None
        if branch is not None:
            with branch:
                shared = self.shared_down(self._shared_mid(mixed))
        logits, gate = hc_kernels.router_rows(rows, self.router.weight, self.shared_router.weight)
        ids = payload[tokens * (hidden + self.top_k):].view(tokens, self.top_k)
        probabilities = payload[tokens * hidden:tokens * (hidden + self.top_k)].view(torch.float32).view(tokens, self.top_k)
        hc_kernels.softmax_topk(logits, self.top_k, ids, probabilities)
        logits = None
        if branch is not None:
            routed = routed_experts(self.experts, rows, ids, probabilities, payload)
            branch.join(shared)
        elif SHARED_BESIDE:  # the shared expert reads nothing of the routed ones: queued before the wait for the CPU's, it runs while the CPU works
            beside = []
            routed = routed_experts(self.experts, rows, ids, probabilities, payload, lambda: beside.append(self.shared_down(self._shared_mid(mixed))))
            shared = beside[0]
        else:
            routed = routed_experts(self.experts, rows, ids, probabilities, payload)
            shared = self.shared_down(self._shared_mid(mixed))
        rows = ids = probabilities = payload = None
        return hc_kernels.combine_(state, routed, weights, hc.streams, hc.hidden, shared, gate)[None]


    def _after_parts(self, tensors, hc, state, mixed, weights, rows, payload, owner, fuse=False):
        """forward_after from the mix of the streams on, with the router and the shared expert on the LM decoding parts (shared.kernels.lm_parts), three launches: the
        router with the shared expert's gate as its last row; on a concurrent branch, the shared expert's gate | up projection with its SwiGLU, then its down projection
        scaled by the sigmoid of the gate's logit. The routing, the routed experts and the write into the streams stay WanGP's until their part."""
        parts, tokens, device = lm_parts.library(state.device), state.shape[0], state.device
        router_rows, gate_up_codes, gate_up_scales, down_codes, down_scales, ones = tensors
        hidden = router_rows.shape[1]
        logits = parts.linear_bf16(mixed, router_rows, parts.STORE_F32, torch.empty(tokens, router_rows.shape[0], dtype=torch.float32, device=device))

        def shared_expert():
            mid = parts.linear_fp8(mixed, gate_up_codes, gate_up_scales, parts.SWIGLU, torch.empty(tokens, gate_up_codes.shape[0] // 2, dtype=torch.bfloat16, device=device))
            return parts.linear_fp8(mid, down_codes, down_scales, parts.SHARED_SCALE, torch.empty(tokens, hidden, dtype=torch.float32, device=device), gate_logit=logits[:, -1], gate_stride=logits.shape[1])

        branch = branches.fork(owner, logits)  # after the router's launch: the shared expert reads its last column
        if branch is not None:
            with branch:
                shared = shared_expert()
        ids = payload[tokens * (hidden + self.top_k):].view(tokens, self.top_k)
        probabilities = payload[tokens * hidden:tokens * (hidden + self.top_k)].view(torch.float32).view(tokens, self.top_k)
        if "copies" in lm_parts.PARTS and self.top_k == 8:  # the parts' routing kernel reads the router's output where it is (its last column is the shared gate's)
            parts.moe_route(logits, ids, probabilities)
        else:
            hc_kernels.softmax_topk(logits[:, :-1].contiguous(), self.top_k, ids, probabilities)
        if fuse:
            def joined():
                if branch is None:
                    return shared_expert()
                branch.join(shared)
                return shared

            routed_experts(self.experts, mixed, ids, probabilities, fused=expert_rows_triton.Fused(state, weights, joined))
            return state[None]
        with expert_rows_triton.bf16_rows() if "rows1" in lm_parts.PARTS else nullcontext():  # rows: a float32 copy of the BF16 mix
            routed = routed_experts(self.experts, rows, ids, probabilities, payload)
        if branch is not None:
            branch.join(shared)
        else:
            shared = shared_expert()
        return hc_kernels.combine_(state, routed, weights, hc.streams, hc.hidden, shared, ones[:tokens])[None]

    def forward_rows(self, hc, state, output, weights):
        """The second half of a layer in a pass of many rows: the mixer's output injected and the streams read through hc in one pass, the experts, then their output and the shared expert's injected in one pass."""
        state, output, weights = state[0], None if output is None else output[0], weights[0]
        tensors = self.parts if hc.rows_parts(state) is not None else None
        if tensors is not None:
            return self._rows_parts(tensors, hc, state, output, weights)
        rows, weights = hc.read_rows(state, output, weights)
        output = None
        ids, probabilities = softmax_topk(_route(self.router, rows), self.top_k, True)
        routed = routed_experts(self.experts, rows, ids, probabilities.float()).float()
        ids = probabilities = None
        shared = self.shared_down(hc_kernels.silu_product(self.shared_gate(rows), self.shared_up(rows)))
        gate = _route(self.shared_router, rows).float().sigmoid()
        rows = None
        return hc_kernels.combine_(state, routed, weights, hc.streams, hc.hidden, shared, gate)[None]


    def _rows_parts(self, tensors, hc, state, output, weights):
        """forward_rows with the router and the shared expert on the LM decoding parts' weights, in their forms for any number of rows (the router, a BF16 weight,
        through BLAS beyond the rows of their kernel: exact products, float32 sums)."""
        parts, tokens, device = lm_parts.library(state.device), state.shape[0], state.device
        router_rows, gate_up_codes, gate_up_scales, down_codes, down_scales, _ = tensors
        mixed, weights = hc.read_rows(state, output, weights)
        if tokens <= parts.MAX_ROWS:
            logits = parts.linear_bf16(mixed, router_rows, parts.STORE_F32, torch.empty(tokens, router_rows.shape[0], dtype=torch.float32, device=device))
        else:
            logits = torch.matmul(mixed.float(), router_rows.float().t())
        ids, probabilities = softmax_topk(logits[:, :-1], self.top_k, True)
        routed = routed_experts(self.experts, mixed, ids, probabilities.float()).float()
        ids = probabilities = None
        mid = parts.linear_fp8(mixed, gate_up_codes, gate_up_scales, parts.SWIGLU, torch.empty(tokens, gate_up_codes.shape[0] // 2, dtype=torch.bfloat16, device=device))
        shared = parts.linear_fp8(mid, down_codes, down_scales, parts.SHARED_SCALE, torch.empty(tokens, hc.hidden, dtype=torch.float32, device=device), gate_logit=logits[:, -1], gate_stride=logits.shape[1])
        return hc_kernels.combine_(state, routed, weights, hc.streams, hc.hidden, shared, torch.ones(tokens, dtype=torch.float32, device=device))[None]


class Qwen4ExpPLE(nn.Module):
    """Per-layer embedding: hashed n-grams of the tokens gate a value per stream, a dilated convolution adds their local context. The rows come from a table
    on the drive (table: lmgp.layers.ngram_table.NgramTable, set by the loader). The ids and convolution inputs are kept by position: a rejected draft is
    simply overwritten."""
    def __init__(self, config, dense=True):
        super().__init__()
        hidden, self.streams = int(config.hidden_size), int(config.hc_count)
        self.hidden, self.eps = hidden, float(config.rms_norm_eps)
        width = hidden * self.streams
        embedding = int(config.ple_embed_dim)
        self.key = ColumnParallelLinear(embedding, width, bias=False) if dense else None
        self.value = ColumnParallelLinear(embedding, hidden, bias=False) if dense else None
        if not dense:  # a parts checkpoint
            parts_buffers(self, {"key_codes": ((width, embedding), torch.uint8), "key_scales": ((width,), torch.bfloat16), "value_codes": ((hidden, embedding), torch.uint8), "value_scales": ((hidden,), torch.bfloat16)})
        self.norm_key = nn.Parameter(torch.ones(width))
        self.norm_query = nn.Parameter(torch.ones(width))
        self.norm_conv = nn.Parameter(torch.ones(width))
        self.conv = nn.Parameter(torch.zeros(width, int(config.ple_conv_kernel_size)))
        self.kernel, self.dilation = int(config.ple_conv_kernel_size), int(config.ngram_size)
        self.context_length = int(config.ngram_size) - 1
        eos = config.eos_token_id
        self.eos = int(eos[0] if isinstance(eos, (list, tuple)) else eos)
        self.table = None
        self.id_ring = self.conv_ring = self._ahead = None
        self._lock_dtype = torch.float32  # its own float32 norm and convolution weights; its linears are not concerned

    def prepare_sequence_state(self, max_batch_size, device, dtype):
        if self.id_ring is None or self.id_ring.device != device:
            self.id_ring = torch.full((STATE_RING,), self.eos, dtype=torch.int32, device=device)
            self.conv_ring = torch.zeros(STATE_RING, self.streams * self.hidden, dtype=torch.float32, device=device)
        else:
            self.reset_sequence_state()

    def reset_sequence_state(self):
        if self.id_ring is not None:
            self.id_ring.fill_(self.eos)
            self.conv_ring.zero_()

    def release_sequence_state(self):
        self.id_ring = self.conv_ring = None
        if self.table is not None:
            self.table.release_jobs()

    def snapshot_sequence_state(self):
        return {name: getattr(self, name).to("cpu", copy=True) for name in ("id_ring", "conv_ring") if getattr(self, name) is not None}

    def restore_sequence_state(self, snapshot):
        for name, copy in (snapshot or {}).items():
            getattr(self, name).copy_(copy)  # into the live rings, which a new engine has reallocated and its graphs read

    def read_ahead(self, ids):
        """ids: int32 CPU tensor, the tokens of the next pass of a prompt after the context_length tokens before it: their rows are read while the GPU works."""
        before, tokens = self.context_length, ids.shape[0] - self.context_length
        columns, cut = [ids[before:]], torch.zeros(tokens, dtype=torch.bool, device="cpu")
        for back in range(1, before + 1):
            token = ids[before - back:before - back + tokens]
            cut = cut | (token == self.eos)
            columns.append(torch.where(cut, self.eos, token))
        self.table.read_ahead(torch.stack(columns, 1).contiguous())

    def _token_context(self, ids, sequence):
        """int32 [tokens, ngram_size]: each token and its predecessors; an end token cuts what is before it, and the start of the sequence reads as end tokens."""
        tokens = ids.shape[0]
        before = self.context_length
        previous = self.id_ring[(sequence[0] - before + torch.arange(before, device=ids.device)) % STATE_RING]
        window = torch.cat((previous, ids.to(torch.int32)))
        last = _last_rows(tokens, min(tokens, STATE_RING), ids.device)
        self.id_ring[sequence[last] % STATE_RING] = ids[last].to(torch.int32)
        columns, cut = [window[before:]], torch.zeros(tokens, dtype=torch.bool, device=ids.device)
        for back in range(1, before + 1):
            token = window[before - back:before - back + tokens]
            cut = cut | (sequence < back) | (token == self.eos)
            columns.append(torch.where(cut, self.eos, token))
        return torch.stack(columns, 1)

    def _key_value(self, ids, sequence, tokens, device):
        """The key and value projections of the tokens' n-gram rows. Nothing of the streams is read: a short pass queues them beside the layers before this one (ahead)."""
        context = self._token_context(ids, sequence)
        engine = get_context()
        rows = self.table.queue_embed(context) if (tokens <= QUEUED_ROWS or engine.real_rows is not None or engine.speculative_verify) and device.type == "cuda" else self.table.embed(context, device)  # (a padded pass, a wide copy window: a graph)
        rows = rows.to(torch.bfloat16 if self.key is None else self.key.weight.dtype).contiguous()
        tensors = lm_parts.registered(self, ("key_codes", "key_scales", "value_codes", "value_scales")) if (lm_parts.serves(rows) or lm_parts.serves_rows(rows)) and rows.dtype == torch.bfloat16 else None
        if tensors is not None:  # its key and value projections on the LM decoding parts (BF16 outputs)
            parts = lm_parts.library(rows.device)
            key = parts.linear_fp8(rows, tensors[0], tensors[1], parts.STORE_BF16, torch.empty(tokens, tensors[0].shape[0], dtype=torch.bfloat16, device=rows.device))
            value = parts.linear_fp8(rows, tensors[2], tensors[3], parts.STORE_BF16, torch.empty(tokens, tensors[2].shape[0], dtype=torch.bfloat16, device=rows.device))
        elif tokens <= fused_kernels.PROJECT_MAX_TOKENS and rows.is_cuda and self.key.weight.is_cuda and self.value.weight.is_cuda:  # each row as a pass of one row computes it (cuBLAS changes kernels with the rows): verification passes read the logits of plain decoding
            key, value = fused_kernels.project_pair(rows.contiguous(), self.key.weight, self.value.weight)
        else:
            key, value = self.key(rows), self.value(rows).float()
        return key, value

    def ahead(self, owner, state, ids, sequence):
        """At the start of a short pass captured as one graph: _key_value on a branch of its own, beside the layers before this one; forward joins it. The table's rows
        (a host job the stream waits for) and the two projections then cost the main chain nothing. Nothing is queued for other passes."""
        branch = branches.fork(owner, state[0], slot=PLE_SLOT) if "ple_ahead" in lm_parts.PARTS and state.shape[1] <= QUEUED_ROWS else None
        self._ahead = None
        if branch is not None:
            with branch:
                self._ahead = (sequence, branch, *self._key_value(ids, sequence, state.shape[1], state.device))

    def forward(self, state, ids, sequence):
        tokens = state.shape[0]
        queued, self._ahead = self._ahead, None
        if queued is not None and queued[0] is sequence:  # (of this pass)
            _, branch, key, value = queued
            branch.join(key, value)
        else:
            key, value = self._key_value(ids, sequence, tokens, state.device)
        engine = get_context()
        fresh = engine.is_prefill and not engine.has_previous_state and not engine.speculative_verify
        fused_conv = ("ple_conv" in lm_parts.PARTS and lm_parts.ENABLED and FUSED_HC and engine.real_rows is None
                      and state.is_cuda and state.dtype == torch.float32)
        if FUSED_HC and state.is_cuda and self.norm_key.is_cuda:  # PyTorch's reductions change their order with the rows of the pass
            if fused_conv and tokens >= hc_kernels.NGRAM_PREFILL_MIN and engine.is_prefill and not engine.speculative_verify:
                return hc_kernels.ngram_prefill(state.contiguous(), key.contiguous(), value.contiguous(), self.norm_query, self.norm_key, self.norm_conv,
                                                self.eps, self.streams, self.hidden, self.conv_ring, self.conv, sequence.contiguous(), self.dilation, fresh=fresh)
            gated, normalized = hc_kernels.ngram_gate(state.contiguous(), key.contiguous(), value.contiguous(), self.norm_query, self.norm_key, self.norm_conv, self.eps, self.streams, self.hidden)
        else:
            key = _grouped_rms(key, self.norm_key, self.hidden, self.eps).view(tokens, self.streams, self.hidden)
            query = _grouped_rms(state, self.norm_query, self.hidden, self.eps).view(tokens, self.streams, self.hidden)
            score = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden)
            query = None
            gate = (score.abs().clamp_min(1e-6).sqrt() * score.sign()).sigmoid()
            gated = (gate * value[:, None, :]).flatten(1)
            normalized = _grouped_rms(gated, self.norm_conv, self.hidden, self.eps)
        key = value = None
        history = (self.kernel - 1) * self.dilation
        if fused_conv and normalized.dtype == torch.float32:
            return hc_kernels.ngram_conv(state.contiguous(), gated, normalized, self.conv_ring, self.conv, sequence.contiguous(), self.dilation,
                                         fresh=fresh, reuse_gated=tokens > QUEUED_ROWS)
        if fresh:
            previous = torch.zeros(history, normalized.shape[1], dtype=normalized.dtype, device=normalized.device)
        else:
            previous = self.conv_ring[(sequence[0] - history + torch.arange(history, device=ids.device)) % STATE_RING]
        padded = torch.cat((previous, normalized))
        last = _last_rows(tokens, min(tokens, STATE_RING), normalized.device)
        self.conv_ring[sequence[last] % STATE_RING] = normalized[last]
        output = gated
        tapped = None
        for tap in range(self.kernel):
            start = history - (self.kernel - 1 - tap) * self.dilation
            term = padded[start:start + tokens] * self.conv[:, tap].float()
            tapped = term if tapped is None else tapped + term
        return (state.float() + output + F.silu(tapped)).to(state.dtype)


class Qwen4ExpSigmoidGatedNorm(Qwen3_5RMSNormGated):
    """The Gated DeltaNet's output norm of Qwen3.5 with a sigmoid gate."""
    sigmoid_gate = True

    def forward(self, hidden_states, gate):
        return self.forward_list([hidden_states, gate])

    def forward_list(self, state_list):
        hidden_states, gate = state_list
        state_list.clear()
        if self.use_triton and hidden_states.is_cuda and gate.dtype == hidden_states.dtype and _fla_fused_norm_gate is not None and triton_dtype_supported(hidden_states.device, hidden_states.dtype):
            return _fla_fused_norm_gate.rms_norm_gated(hidden_states, gate, self.weight, None, "sigmoid", eps=self.eps)
        dtype = hidden_states.dtype
        output = rms_norm(hidden_states.float(), self.weight, self.eps) * gate.float().sigmoid()
        return output.to(dtype)


class Qwen4RefusalEdit(nn.Module):
    """The uncensoring of a layer (SC117's rank-2 LoRA, refitted on the checkpoint's weights) as a correction of what its two residual writers add, writer 0
    the mixer and 1 the FFN (shared and routed experts together): y += u^T (k (u y)), u [2, hidden] orthonormal rows, k [2, 2] (eigenvalues -1.75 and -1.5).
    Applied to an output as it is injected into the streams, else to the streams it was written into: stream s received w_s y, so u (s_after - s_before) is
    w_s (u y) and adding u^T k of it is the edit, whatever the inject weights. Float32 throughout, as the streams; on CUDA the row-invariant kernels of
    shared.kernels.refusal_edit_triton (a token's result does not depend on the size of its pass)."""
    def __init__(self, u, k):
        super().__init__()
        self.register_buffer("u", u.float().contiguous())  # [writer, 2, hidden]
        self.register_buffer("k", k.float().contiguous())  # [writer, 2, 2]
        self.hidden = int(u.shape[-1])

    def _kernels(self, state):
        return refusal_kernels if refusal_kernels is not None and state.is_cuda else None

    def components(self, state, writer):
        """u . each stream of state [tokens, streams * hidden]: [tokens * streams, 2]."""
        kernels = self._kernels(state)
        if kernels is not None:
            return kernels.components(state, self.u[writer], self.hidden)
        return state.reshape(-1, self.hidden) @ self.u[writer].T

    def streams_(self, state, writer, before, following=None):
        """The edit of what the writer added to state since components() gave before, in place; with following, the corrected streams' components along
        that writer's directions."""
        kernels = self._kernels(state)
        if kernels is not None:
            return kernels.correct_(state, self.u[writer], self.k[writer], before, self.hidden, None if following is None else self.u[following])
        rows = state.view(-1, self.hidden)
        rows.add_(((rows @ self.u[writer].T - before) @ self.k[writer].T) @ self.u[writer])
        return None if following is None else rows @ self.u[following].T

    def inject(self, state, output, weights, following):
        """A new state [tokens, streams * hidden]: state plus the mixer's edited output [tokens, hidden] times its inject weights [tokens, streams]; and the new
        streams' components along the following writer's directions."""
        kernels = self._kernels(state)
        if kernels is not None:
            return kernels.inject(state, output.contiguous(), weights.contiguous(), self.u[0], self.k[0], self.u[following], self.hidden, weights.shape[-1])
        y = output.float()
        y = y + ((y @ self.u[0].T) @ self.k[0].T) @ self.u[0]
        state = state + (y.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
        return state, state.reshape(-1, self.hidden) @ self.u[following].T


def install_refusal_edit(model, path):
    """The refusal edit of a refusal file (u [layers, 2, 2, hidden], k [layers, 2, 2, 2], layers [layers]) on the blocks it names."""
    from safetensors.torch import load_file
    edit = load_file(path)
    for index, layer in enumerate(edit["layers"].tolist()):
        model.blk[layer].refusal_edit = Qwen4RefusalEdit(edit["u"][index], edit["k"][index])
    print(f"[Qwen4] Uncensored: the refusal edit of {os.path.basename(path)} on the mixer and FFN outputs of layers {int(edit['layers'][0])}-{int(edit['layers'][-1])}.")


class Qwen4ExpBlock(Qwen3_5Block):
    def __init__(self, config, layer_idx, use_triton=False, ple=False, dense=True):
        super().__init__(config, layer_idx)
        # the layer norms and the feed-forward of Qwen3.5 are replaced by the hyper-connections and the routed experts
        del self.attn_norm, self.post_attention_norm, self.ffn_gate, self.ffn_up, self.ffn_gate_up, self.ffn_down, self.mlp_act_fn
        self.eps = float(config.rms_norm_eps)
        self.hc_attn = Qwen4ExpHyperConnection(config, dense=dense)
        self.hc_ffn = Qwen4ExpHyperConnection(config, dense=dense)
        self.moe = Qwen4ExpMoE(config, use_triton, dense)
        self.ple = Qwen4ExpPLE(config, dense) if ple else None
        self._draft_tap = False  # a block drafter reads the mix of the streams this block's attention reads: forward returns it with the streams
        self._state_owned = False  # its pass owns the streams it receives (the blocks of a pass called one after the other): written in place
        self._stream_write = None  # during a pass on the parts: (streams, inject weights, codes, scales), the mixer's output projection writing into the streams itself
        self.refusal_edit = None  # Qwen4RefusalEdit of an uncensored model (install_refusal_edit)
        hidden = int(config.hidden_size)
        if self.layer_type == "full_attention":
            self.index_heads, self.index_dim = int(config.indexer_n_heads), int(config.indexer_head_dim)
            self.index_q = ColumnParallelLinear(hidden, self.index_heads * self.index_dim, bias=False)
            self.index_k = ColumnParallelLinear(hidden, self.index_dim, bias=False)
            self.index_q_norm = nn.Parameter(torch.ones(self.index_dim))
            self.index_k_norm = nn.Parameter(torch.ones(self.index_dim))
            attention = IndexedAttention(self.num_heads, self.head_dim, self.scaling, self.num_kv_heads, self.index_heads, self.index_dim, int(config.indexer_budget), int(config.indexer_compress_ratio), self.eps)
            attention.use_triton_kv_cache = self.attn.use_triton_kv_cache
            attention.flash_attn_varlen_func = attention.flash_attn_with_kvcache = None
            self.attn = attention
            self._lock_dtype = torch.float32  # its index norm weights; its linears are not concerned
        else:
            use = self.ssm_norm.use_triton
            self.ssm_norm = Qwen4ExpSigmoidGatedNorm(self.head_v_dim, eps=float(config.rms_norm_eps))
            self.ssm_norm.use_triton = use
            self._lock_dtype = torch.float32  # its float32 SSM parameters; its linears are not concerned
        if not dense and self.layer_type == "full_attention":  # a parts checkpoint: q | k | v and the output projection in the layouts of the LM decoding parts
            self.attn_q = self.attn_k = self.attn_v = self.attn_output = None
            rows = 2 * (self.num_heads + self.num_kv_heads) * self.head_dim
            parts_buffers(self, {"qkv_codes": ((rows, hidden), torch.uint8), "qkv_scales": ((rows,), torch.bfloat16), "out_codes": ((hidden, self.num_heads * self.head_dim), torch.uint8), "out_scales": ((hidden,), torch.bfloat16)})
        elif not dense:  # the Gated DeltaNet on the parts' kernels at every pass (models.gdn_ref), its weights as they read them
            self.attn_qkv = self.attn_gate = self.ssm_alpha = self.ssm_beta = self.ssm_out = self.ssm_conv1d = self.ssm_norm = self.ssm_dt = self.ssm_a = None
            channels = 2 * self.key_dim + self.value_dim
            parts_buffers(self, {"ref_qkvz_codes": ((channels + self.value_dim, hidden), torch.uint8), "ref_qkvz_scales": ((channels + self.value_dim,), torch.bfloat16), "ref_ab": ((2 * self.num_v_heads, hidden), torch.bfloat16),
                                 "ref_conv": ((channels, self.conv_kernel_size), torch.float32), "ref_a_log": ((self.num_v_heads,), torch.float32), "ref_dt_bias": ((self.num_v_heads,), torch.float32),
                                 "ref_norm": ((self.head_v_dim,), torch.float32), "out_codes": ((hidden, self.value_dim), torch.uint8), "out_scales": ((hidden,), torch.bfloat16)})
            self._gdn_ref = True

    @property
    def parts(self):
        """The codes and scales of its mixer's output projection on the LM decoding parts (attach_parts) once they are in VRAM, else None."""
        return lm_parts.registered(self, ("out_codes", "out_scales"))

    @property
    def _parts_qkv_gate(self):
        """A Gated DeltaNet layer's q k v | gate projection on the parts (codes, scales), or None."""
        return lm_parts.registered(self, ("qkv_gate_codes", "qkv_gate_scales"))

    _gdn_ref, _gdn_index = False, 0  # a Gated DeltaNet layer on the reference's kernels (models.gdn_ref): its states are its part of the 30 layers', in their layout

    def prepare_sequence_state(self, max_batch_size, device, dtype):
        if not self._gdn_ref:
            return super().prepare_sequence_state(max_batch_size, device, dtype)
        held = gdn_ref.states(self._owner(), device)
        self.conv_state_buffer, self.recurrent_state_buffer = held.conv[:, self._gdn_index], held.recurrent[:, self._gdn_index]
        self.conv_state_buffer.zero_()
        self.recurrent_state_buffer.zero_()

    def release_sequence_state(self):
        super().release_sequence_state()
        if self._gdn_ref:
            gdn_ref.release(self._owner())

    def prepare_speculative_state(self, max_verify_tokens, tree_rows=0):
        if not self._gdn_ref:
            return super().prepare_speculative_state(max_verify_tokens, tree_rows)
        self.speculative_replay = None  # its verifications write the kernels' records, which one fold takes into the states: nothing to snapshot or replay here

    @property
    def _parts_qkv(self):
        """An attention layer's q | k | v projection on the parts (codes, scales), or None."""
        return lm_parts.registered(self, ("qkv_codes", "qkv_scales"))

    def _forward_indexed_parts(self, joined, x, cos, sin, sequence):
        """The fused path of _forward_indexed with q, k and v on the LM decoding parts' projection (its rows in WanGP's order), in three chains side by side (below)."""
        parts, (codes, scales), tokens = lm_parts.library(x.device), joined, x.shape[0]
        q_rows, kv_rows = 2 * self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim

        def project(first, rows):
            return parts.linear_fp8(x, codes[first:first + rows], scales[first:first + rows], parts.STORE_BF16, torch.empty(tokens, rows, dtype=torch.bfloat16, device=x.device))

        def blocks():  # the indexer: its projections, its keys appended, the blocks each query reads
            index_q, index_raw = fused_kernels.project_pair(x, self.index_q.weight, self.index_k.weight)
            index_q = fused_kernels.norm_rope(index_q, self.index_q_norm, cos, sin, self.eps, self.index_heads, self.index_dim)
            return self.attn.select_fused(index_q, index_raw, cos, sin, sequence, self.index_k_norm)

        def keys():  # the keys and values of the pass into the cache
            k = fused_kernels.norm_rope(project(q_rows, kv_rows), self.attn_k_norm.weight, cos, sin, self.eps, self.num_kv_heads, self.head_dim)
            self.attn.store_keys(k, project(q_rows + kv_rows, kv_rows).view(tokens, self.num_kv_heads, self.head_dim))

        # three chains that read nothing of each other until the attention: the queries on the main one, the indexer and the cache each on a branch
        first = branches.fork(self._owner, x)
        second = branches.fork(self._owner, x, slot=1) if first is not None else None
        if first is not None:
            with first:
                selection = blocks()
            with second:
                keys()
        q_full = project(0, q_rows)
        q = fused_kernels.norm_rope(q_full, self.attn_q_norm.weight, cos, sin, self.eps, self.num_heads, self.head_dim, self.head_dim * 2)
        if first is not None:
            first.join(*selection[:2])
            second.join()
        else:
            selection = blocks()
            keys()
        output = self.attn.attend_fused(q, q_full, selection, sequence)
        q = q_full = selection = None
        return write_streams(self._stream_write, output.to(torch.bfloat16))

    def _forward_indexed(self, x, cos, sin, sequence):
        tokens = x.shape[0]
        if self.attn.fused(x, self.index_q_norm, self.index_k_norm, self.attn_q_norm.weight, self.attn_k_norm.weight):
            pair = tokens <= fused_kernels.PROJECT_MAX_TOKENS and self.index_q.weight.is_cuda and self.index_k.weight.is_cuda
            joined = self._parts_qkv if pair and self._stream_write is not None and x.dtype == torch.bfloat16 and lm_parts.serves(x) else None
            if joined is not None:
                return self._forward_indexed_parts(joined, x, cos, sin, sequence)
            joined = self._parts_qkv if self._stream_write is not None and x.dtype == torch.bfloat16 and lm_parts.serves_rows(x) else None
            if joined is not None:  # more rows than a decoding pass: q, k and v on the same weights, in their forms for any number of rows
                parts, q_rows, kv_rows = lm_parts.library(x.device), 2 * self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
                q_full, k_raw, v_raw = (parts.linear_fp8(x, joined[0][first:first + rows], joined[1][first:first + rows], parts.STORE_BF16, torch.empty(tokens, rows, dtype=torch.bfloat16, device=x.device))
                                        for first, rows in ((0, q_rows), (q_rows, kv_rows), (q_rows + kv_rows, kv_rows)))
            else:
                q_full, k_raw, v_raw = linear_group((self.attn_q, self.attn_k, self.attn_v), x)  # one quantization of their input
            branch = branches.fork(self._owner, x) if pair else None  # the indexer's projections and norm beside the attention's
            if branch is not None:
                with branch:
                    index_q, index_raw = fused_kernels.project_pair(x, self.index_q.weight, self.index_k.weight)
                    index_q = fused_kernels.norm_rope(index_q, self.index_q_norm, cos, sin, self.eps, self.index_heads, self.index_dim)
            elif pair:
                index_q, index_raw = fused_kernels.project_pair(x, self.index_q.weight, self.index_k.weight)
            else:
                index_q, index_raw = self.index_q(x), self.index_k(x)
            if branch is None:
                index_q = fused_kernels.norm_rope(index_q, self.index_q_norm, cos, sin, self.eps, self.index_heads, self.index_dim)
            # Defer the norm until block selection only when at least two full launches benefit.
            q = None
            if tokens < 2 * LAUNCH_QUERIES:
                q = fused_kernels.norm_rope(q_full, self.attn_q_norm.weight, cos, sin, self.eps, self.num_heads, self.head_dim, self.head_dim * 2)
            k = fused_kernels.norm_rope(k_raw, self.attn_k_norm.weight, cos, sin, self.eps, self.num_kv_heads, self.head_dim)
            k_raw = None
            if branch is not None:
                branch.join(index_q, index_raw)
            output = self.attn.forward_fused(q, q_full, k, v_raw.view(tokens, self.num_kv_heads, self.head_dim), index_q, index_raw, cos, sin, sequence, self.index_k_norm, q_norm=self.attn_q_norm.weight)
            q = k = q_full = v_raw = index_q = index_raw = None
            if self._stream_write is not None:
                return write_streams(self._stream_write, output.to(torch.bfloat16))
            return self.attn_output(output.to(x.dtype))
        index_q = rotate_(rms_norm(self.index_q(x).float().view(tokens, self.index_heads, self.index_dim), self.index_q_norm, self.eps), cos, sin)
        index_raw = self.index_k(x).float()
        q, gate = self.attn_q(x).view(tokens, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
        q = rotate_(rms_norm(q.float(), self.attn_q_norm.weight, self.eps), cos, sin)
        k = rotate_(rms_norm(self.attn_k(x).float().view(tokens, self.num_kv_heads, self.head_dim), self.attn_k_norm.weight, self.eps), cos, sin)
        v = self.attn_v(x).float().view(tokens, self.num_kv_heads, self.head_dim)
        output = self.attn.forward_indexed(q, k, v, index_q, index_raw, cos, sin, sequence, self.index_k_norm)
        q = k = v = index_q = index_raw = None
        output = output * gate.float().sigmoid().reshape(tokens, -1)
        return self.attn_output(output.to(x.dtype))

    def forward(self, state, cos, sin, sequence, ids, layer_idx):
        """state [1, tokens, streams * hidden], or a one-element carry at the n-gram layer during a long prompt."""
        if self.ple is not None:
            # A long prompt passes the streams in a disposable carry. Drop the
            # original allocation as soon as the n-gram layer replaces it.
            if isinstance(state, list):
                state = state.pop()
            state = self.ple(state[0], ids, sequence)[None]
        rows_parts = self.parts is not None and self.hc_attn.rows_parts(state[0]) is not None  # more rows than a decoding pass, every step on the LM decoding parts' weights
        many = rows_parts or state.shape[1] > QUEUED_ROWS and self.hc_attn.fused_rows(state)
        if many:
            if rows_parts and not (self._state_owned or state.shape[1] > QUEUED_ROWS):
                state = state.clone()  # (a pass of many rows owns its streams)
            mixed, weights = self.hc_attn.read_rows(state[0])
            mixed = mixed[None]
            weights = weights[None]
        else:
            mixed, weights = self.hc_attn(state)
        tap = mixed if self._draft_tap else None  # a block drafter reads the mix this layer's attention reads (read only by the attention)
        out = self.parts if rows_parts or not many and lm_parts.serves(mixed[0]) and mixed.dtype == torch.bfloat16 and self.moe.fused(self.hc_ffn, state) else None
        if out is not None:
            if not (rows_parts or self._state_owned and "copies" in lm_parts.PARTS):
                state = state.clone()  # the output projection of the mixer adds its result to the streams itself (the write epilogue of the LM decoding parts)
            self._stream_write = (state[0], weights[0], *out)
        edit = self.refusal_edit
        before = edit.components(state[0], 0) if edit is not None and out is not None else None  # the mixer writes into the streams itself
        try:
            if self.layer_type == "full_attention":
                output = self._forward_indexed(mixed[0], cos, sin, sequence)
            elif self._gdn_ref:
                output = gdn_ref.mixer(self, mixed)
                output = None if output is None else output[0]
            else:
                output = self._forward_linear_attention([mixed], layer_idx, None, None)
                output = None if output is None else output[0]
        finally:
            self._stream_write = None
        output = None if output is None else output[None]
        mixed = None
        if edit is not None:  # the mixer's output edited and injected, then the streams' components before the FFN writes
            if output is None:
                before = edit.streams_(state[0], 0, before, following=1)
            else:
                injected, before = edit.inject(state[0], output[0], weights[0], 1)
                state, output = injected[None], None
        if many:
            state = self.moe.forward_rows(self.hc_ffn, state, output, weights)
        elif self.moe.fused(self.hc_ffn, state):
            state = self.moe.forward_after(self.hc_ffn, state, output, weights, self._owner)
        else:
            state = state if output is None else self.hc_attn.combine(state, output, weights)
            output = weights = None
            mixed, weights = self.hc_ffn(state)
            state = self.hc_ffn.combine(state, self.moe(mixed), weights)
        if edit is not None:
            edit.streams_(state[0], 1, before)
        # returned with the streams: MMGP keeps a block's outputs (it runs a block twice to record its graph, and later blocks' graphs reuse its other memory)
        return state if tap is None else (state, tap)


class Qwen4ExpOutput(OutputStage, nn.Module):
    """The last mix of the streams, which stands for the output norm, then the head."""
    def __init__(self, config, dense=True, parts_head=None, gguf_head=True):
        super().__init__()
        self.mixer = Qwen4ExpHyperConnection(config, inject=False, dense=dense)
        self.head = nn.Linear(int(config.hidden_size), int(config.vocab_size), bias=False) if gguf_head else None  # (with the parts' head below: only the drafter layer's head)
        if not dense if parts_head is None else parts_head:  # the head as the LM decoding parts read it (its own component file, or with the layers' in a parts checkpoint)
            parts_buffers(self, {"head_codes": ((int(config.vocab_size), int(config.hidden_size)), torch.uint8), "head_scales": ((int(config.vocab_size),), torch.bfloat16)})
        self._lock_dtype = torch.float32  # MMGP would round the float32 streams it receives to BF16 (it holds no weight of its own)

    @property
    def weight(self):
        return self.parts_head_codes if self.head is None else self.head.weight

    def forward(self, state):
        mixed = self.mixer(state)
        rows = mixed.reshape(-1, mixed.shape[-1])
        head = lm_parts.registered(self, ("head_codes", "head_scales")) if (lm_parts.serves(rows) or lm_parts.serves_rows(rows)) and rows.dtype == torch.bfloat16 else None
        if head is None:
            return self.head(mixed)
        parts = lm_parts.library(rows.device)  # the head on the LM decoding parts: its weight read once whatever the rows of the pass, float32 logits
        return parts.linear_fp8(rows, head[0], head[1], parts.STORE_F32, torch.empty(rows.shape[0], head[0].shape[0], dtype=torch.float32, device=rows.device)).view(*mixed.shape[:-1], -1)


class Qwen4ExpForCausalLM(LMEngineModel):
    """The LM engine's Qwen3.8 Flash-Next. forward returns the residual streams [1, tokens, streams * hidden], which the drafter also reads; output (or
    compute_logits) mixes them and applies the head."""
    _lm_engine_tower_prefix = "blk."
    _lm_engine_prefill_block_tables = True  # its attention reads the cache in every pass
    _lm_engine_ids_with_embeds = True  # its n-gram layer reads the token ids of embedded prompts too
    _lm_engine_capture_on_demand = True  # the first prompt can change which experts are in VRAM and hence the decoding graph
    _lm_engine_adaptive_experts = True  # its routing follows the topic of the text: its GPU experts follow the routing
    _lm_engine_ring_rows = True  # its indexed attention starts each row's exact keys at the row's own position: rows of a verification window read what plain decoding reads

    def __init__(self, config, use_triton=False):
        super().__init__()
        self.config = config
        ple_layers = {layer - 1 for layer in config.ple_layer_ids}  # one-indexed in the configuration
        self.token_embd = nn.Embedding(int(config.vocab_size), int(config.hidden_size))
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
        dense = not bool(getattr(config, "_parts_checkpoint", False))  # a parts checkpoint (gguf_parts_checkpoint): no weight of its layers in another layout
        self.blk = nn.ModuleList([Qwen4ExpBlock(config, index, use_triton, index in ple_layers, dense) for index in range(int(config.num_hidden_layers))])
        self.output = Qwen4ExpOutput(config, dense, getattr(config, "_parts_head", None), getattr(config, "_gguf_head", True))
        self._lm_engine_parts = not dense  # its passes on the LM decoding parts (also set by attach_parts)
        if not dense:
            for index, block in enumerate(block for block in self.blk if block.layer_type == "linear_attention"):
                block._gdn_index = index
        self.streams = int(config.hc_count)
        self._lm_engine_output_size = self.streams * int(config.hidden_size)
        self._lm_engine_output_dtype = torch.float32  # its streams reach the output norm (and the drafter) unrounded
        self._prompt_bytes_per_token = PROMPT_BYTES_PER_TOKEN * int(config.hidden_size) // 2560  # measured at Flash-Next's width; its streams and activations follow the width
        self.mtp = Qwen4ExpMTP(config, use_triton) if bool(getattr(config, "_prompt_enhancer_enable_mtp_speculative", False)) else None
        for block in self.blk:
            block._owner = weakref.ref(self)  # its residency decides the concurrent branches of the blocks' graphs (layers.branches)
        self._block_draft, self._block_draft_tree = False, None  # a parallel drafter (DFlash2) verifies its drafts as a chain
        self._draft_features = None

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def embed_tokens(self):
        return self.token_embd

    @property
    def layers(self):
        return self.blk

    @property
    def lm_head(self):
        return self.output.head

    def prepare_kernel_plans(self, device):
        """The launch plans of the hyper-connection kernels and the precise routed expert kernels on `device`, probed (once per GPU and weight format) before any pass:
        no probe runs while MMGP records."""
        if FUSED_HC and device.type == "cuda":
            for hc in (module for module in self.modules() if isinstance(module, Qwen4ExpHyperConnection) and module.down is not None):
                weights = (hc.down.weight, hc.up.weight) + (() if hc.inject is None else (hc.inject.weight,))
                if all(hc_kernels.gguf_rows.ggml_type(weight) in hc_kernels.gguf_rows.TYPES for weight in weights) and triton_dtype_supported(device, hc.down.weight.dtype):
                    hc_kernels.launch_plan(hc.down.weight, hc.up.weight, None if hc.inject is None else hc.inject.weight, hc.streams, hc.hidden, device)
        for moe in (module for module in self.modules() if isinstance(module, Qwen4ExpMoE)):
            if FUSED_HC and device.type == "cuda" and moe.router is not None and moe.router.weight.dtype in (torch.float32, torch.bfloat16, torch.float16):
                hc_kernels.router_plan(moe.router.weight, device)
            experts = moe.experts
            if device.type == "cuda" and experts.blocks is not None:
                prepare = getattr(experts.format, "prepare_kernel_plans", None)
                if prepare is not None:
                    prepare(experts, moe.top_k, device)

    def lm_engine_read_ahead(self, token_ids, start, stop):
        """The tokens [start, stop) of token_ids are the next pass of a prompt: what a layer reads from a drive for them is read now."""
        if expert_stream.ENABLED and stop - start > QUEUED_ROWS:
            for block in self.blk:
                if block.ple is not None:
                    before = block.ple.context_length
                    ids = torch.tensor(token_ids[max(0, start - before):stop], dtype=torch.int32, device="cpu")
                    block.ple.read_ahead(torch.cat((torch.full((max(0, before - start),), block.ple.eos, dtype=torch.int32, device="cpu"), ids)))

    def _prompt_experts(self, tokens):
        """Size the copy ring for a layer and a half of Qwen4 experts, counting whole transfer batches."""
        banks = [block.moe.experts for block in self.blk]
        ring_bytes = None
        if tokens >= expert_stream.AHEAD_TOKENS and not runtime.shared_memory() and runtime.streamed_experts(self):
            # Leave room for the next layer while this one runs. Below six regions copy overlap suffered on long prompts.
            batches = max(math.ceil(bank.num_experts / expert_stream.batch_experts(bank)) for bank in banks)
            regions = max(6, math.ceil(1.5 * batches))
            if regions < expert_stream.RING_REGIONS:
                ring_bytes = regions * expert_stream.REGION_BYTES
        return runtime.stream_experts(self, banks, tokens, tokens * self._prompt_bytes_per_token + PROMPT_VRAM_MARGIN, ring_bytes=ring_bytes)

    def lm_engine_prefill_chunk(self, tokens):
        """The tokens of a prompt read together (expert_placement.prompt_chunk): equal passes of about 8K tokens that fit in the free VRAM while every expert is in VRAM;
        while experts are out of it, which each pass reads once, the whole prompt or the longest chunk that fits with what the experts may lend."""
        return expert_placement.prompt_chunk(self, tokens, PROMPT_CHUNKS, self._prompt_bytes_per_token, PROMPT_VRAM_MARGIN) if expert_stream.ENABLED else self._prefill_chunk_tokens

    @property
    def lm_engine_prompt_graph_rows(self):
        """The padded sizes of the short prompt passes the engine may replay as graphs: on the LM decoding parts and the fused attention kernels."""
        return PROMPT_GRAPH_ROWS if PROMPT_GRAPHS and self._lm_engine_parts and fused_kernels is not None else ()

    def lm_engine_prompt_graph_ready(self):
        """Whether a short prompt pass may replay its graph now: every expert in VRAM (a graph streams nothing)."""
        return all(bool(block.moe.experts.resident_flags.all()) for block in self.blk)

    @property
    def lm_engine_wide_rows(self):
        """The rows of the copy windows wider than the drafter's it verifies (draft_sources.WIDE_ROWS): on the LM decoding parts and the fused attention kernels, every
        Gated DeltaNet layer on the reference's kernels (gdn_ref keeps and replays a wide window's states)."""
        return WIDE_ROWS if self._lm_engine_parts and fused_kernels is not None and all(block._gdn_ref for block in self.blk if block.layer_type != "full_attention") else ()

    def lm_engine_wide_ready(self):
        """Whether a wide copy window may run now: every expert in VRAM, as for a prompt graph (it runs the rows of a prompt)."""
        return self.lm_engine_prompt_graph_ready()

    def lm_engine_prepare_wide(self, rows, device):
        gdn_ref.prepare_wide(self, rows, device)

    def lm_engine_commit_wide(self, processed, rows):
        gdn_ref.commit_wide(self, processed, rows)

    def lm_engine_prompt_forward(self, input_ids, positions, outputs, real, draft_features=None):
        """A padded short prompt pass (a cuda_graphs.run stage of ModelRunner._prompt_graph_pass): its streams into outputs, a block drafter's features of its rows
        into draft_features. Its rows after the real ones (real, get_context().real_rows) write no state: KV slots of -1 from the engine, the n-gram and indexer
        rings and the Gated DeltaNet states from the real rows only. Its positions come from the context (the engine's position buffer is not filled)."""
        state = self(input_ids=input_ids, positions=self._sequence_positions(input_ids.numel(), input_ids.device))
        outputs.copy_(state.view(outputs.shape))
        if draft_features is not None:
            draft_features.copy_(self._draft_features.view(draft_features.shape))

    def forward(self, input_ids=None, positions=None, inputs_embeds=None, **_kwargs):
        if input_ids is not None and input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        hidden = self.token_embd(input_ids) if inputs_embeds is None else inputs_embeds
        tokens, device = hidden.shape[1], hidden.device
        if positions.ndim == 3 and positions.shape[0] == 4:
            positions = positions[1:]
        cos, sin = _rotary_tables(self.rotary_emb, positions)
        sequence = self._sequence_positions(tokens, device)
        carry = [hidden.float().repeat(1, 1, self.streams)]  # the residual streams accumulate in float32: small contributions are lost in BF16
        hidden = None
        if self._block_draft:  # a block drafter reads the streams of its target layers: the blocks one after the other, inside the pass's own stage (as Qwen3.5's)
            with pdl.rows(tokens):
                # Hand off the streams so the original allocation can be released when the n-gram layer replaces it.
                return self._forward_with_taps(carry.pop(), cos[0], sin[0], sequence, None if input_ids is None else input_ids[0])
        # MMGP: inside a graph scope, each run of blocks kept in VRAM is one graph, the streamed blocks go through their hooks
        if tokens <= QUEUED_ROWS or torch.cuda.is_current_stream_capturing() or get_context().speculative_verify:  # (a wide copy window: experts in VRAM, no prompt progress)
            with pdl.rows(tokens):
                (state,) = cuda_graphs.run_blocks(self, self.blk, self._run_block, carry, cos[0], sin[0], sequence, None if input_ids is None else input_ids[0])
        else:
            with self._prompt_experts(tokens):  # the experts of a prompt chunk stream ahead of their use
                (state,) = cuda_graphs.run_blocks(self, self.blk, self._run_prompt_block, carry, cos[0], sin[0], sequence, None if input_ids is None else input_ids[0])
        return state

    def _forward_with_taps(self, state, cos, sin, sequence, ids):
        """The blocks one after the other, each block after a target layer of the drafter giving the mix of the streams its attention reads (DFlash's
        convention: target layer L is the input of layer L + 1; measured on Qwen4's DFlash2: 4.7-5.0 tokens per pass against 3.2-4.0 for the streams' mean)."""
        tokens, taps = state.shape[1], []
        tapped = {layer + 1 for layer in self.mtp.target_layer_ids}
        streaming = tokens > QUEUED_ROWS and not torch.cuda.is_current_stream_capturing() and not get_context().speculative_verify
        if streaming:
            self._draft_features = None  # the previous chunk has already been appended to the drafter's context
        for block in self.blk[1:]:  # (a first layer's n-gram rows have no layer to run beside)
            if block.ple is not None:
                block.ple.ahead(block._owner, state, ids, sequence)
        with self._prompt_experts(tokens) if streaming else nullcontext():
            for layer_idx, block in enumerate(self.blk):
                block._draft_tap = layer_idx in tapped  # the same for every pass: a block's graph keeps its outputs
                block._state_owned = True  # the streams are this pass's own from the embeddings on
                if streaming and block.ple is not None:
                    state = [state]
                state = block(state, cos, sin, sequence, ids, layer_idx)
                if block._draft_tap:
                    state, tap = state
                    taps.append(tap)
        self._draft_features = torch.cat(taps, dim=-1)
        return state

    @staticmethod
    def _run_block(layer_idx, block, carry, cos, sin, sequence, ids):
        state = carry[0]
        carry.clear()
        return [block(state, cos, sin, sequence, ids, layer_idx)]

    def _run_prompt_block(self, layer_idx, block, carry, cos, sin, sequence, ids):
        """A layer of a prompt pass, whose progress reaches a loading context (a first call reads the experts out of VRAM from the drive)."""
        if block.ple is not None:
            carry = [block(carry, cos, sin, sequence, ids, layer_idx)]
        else:
            carry = self._run_block(layer_idx, block, carry, cos, sin, sequence, ids)
        offload.report_progress("Reading the Prompt", layer_idx + 1, len(self.blk))
        return carry

    def lm_engine_prefetch(self, token_ids, first, offset=0):
        """The n-gram rows of the coming pass start reaching the cache before the pass: token_ids (a list), the tokens from position first being those of the pass. offset: the position of token_ids[0] in the sequence."""
        for block in self.blk:
            if block.ple is not None:
                ple = block.ple
                eos, before = ple.eos, ple.context_length
                context = []
                for position in range(first, len(token_ids)):
                    cut = False
                    context.append(token_ids[position])
                    for back in range(1, before + 1):
                        token = token_ids[position - back] if position - back >= 0 else eos
                        cut = cut or position - back + offset < 0 or token == eos
                        context.append(eos if cut else token)
                ple.table.prefetch(context, len(token_ids) - first)
                return

    def lm_engine_graph_forward(self, input_ids, positions, outputs, draft_features=None):
        """A decoding pass of the engine (cuda_graphs.run stage): the streams of input_ids written into outputs, a block drafter's target features into draft_features."""
        outputs.copy_(self(input_ids, positions).view(outputs.shape))
        if draft_features is not None:
            draft_features.copy_(self._draft_features.view(draft_features.shape))

    @property
    def draft_output(self):
        """A block drafter's hidden states (one per token) go through the head: the output stage reads the streams."""
        return self.output.head

    def compute_logits(self, hidden_states):
        return self.output(last_rows(hidden_states))


class Qwen4ExpDraftBlock(nn.Module):
    """The drafter's layer: dense attention over its own K/V (no indexer), then routed experts."""
    def __init__(self, config, use_triton=False):
        super().__init__()
        hidden = int(config.hidden_size)
        self.heads, self.kv_heads, self.dim = int(config.num_attention_heads), int(config.num_key_value_heads), int(config.head_dim)
        self.eps, self.scaling = float(config.rms_norm_eps), self.dim ** -0.5
        self.hc_attn = Qwen4ExpHyperConnection(config)
        self.hc_ffn = Qwen4ExpHyperConnection(config)
        self.attn_q = ColumnParallelLinear(hidden, self.heads * self.dim * 2, bias=False)
        self.attn_k = ColumnParallelLinear(hidden, self.kv_heads * self.dim, bias=False)
        self.attn_v = ColumnParallelLinear(hidden, self.kv_heads * self.dim, bias=False)
        self.attn_output = RowParallelLinear(self.heads * self.dim, hidden, bias=False)
        self.attn_q_norm = RMSNorm(self.dim, eps=self.eps)
        self.attn_k_norm = RMSNorm(self.dim, eps=self.eps)
        self.attn_q_norm._lock_dtype = self.attn_k_norm._lock_dtype = torch.float32  # float32 weights, as stored
        self.moe = Qwen4ExpMoE(config, use_triton)


class Qwen4ExpMTP(nn.Module):
    """The single-layer next-token predictor of Flash-Next: the target's streams and the next token's embedding make its own streams, one layer refines them, a last mix and the
    target's head give the logits. Its streams feed the next draft. Its experts are small (Q2_0 rows) and all kept in VRAM: a draft must cost less than a target pass. Tokens of a
    prompt only write their K/V (compute_logits=False): the rest of the layer reads them, it needs nothing else from them."""
    def __init__(self, config, use_triton=False):
        super().__init__()
        hidden, self.streams = int(config.hidden_size), int(config.hc_count)
        self.hidden, self.eps = hidden, float(config.rms_norm_eps)
        self.embed_tokens = nn.Embedding(int(config.vocab_size), hidden)
        self.rotary_emb = Qwen3_5TextRotaryEmbedding(config)
        self.pre_fc_norm_embedding = nn.Parameter(torch.ones(hidden))
        self.pre_fc_norm_hidden = nn.Parameter(torch.ones(hidden * self.streams))
        self.fc_embedding = ColumnParallelLinear(hidden, hidden, bias=False)
        self.fc_hidden = ColumnParallelLinear(hidden, hidden, bias=False)
        self.eh_proj = None  # or, set by the loader, [fc_embedding | fc_hidden] as one weight over the joined inputs (see join_projections)
        self.block = Qwen4ExpDraftBlock(config, use_triton)
        self.mixer = Qwen4ExpHyperConnection(config, inject=False)
        self.lm_head = nn.Linear(hidden, int(config.vocab_size), bias=False)
        self._lock_dtype = torch.float32  # its float32 norm weights; its linears are not concerned
        self._mm_graph_keys, self._mm_graph_check_once, self._mm_graph_placement_key = 32, True, True  # as the blocks of the target (lm_engine_graph_forward)
        self._cache = None
        self._cache_config = copy(config)
        self._cache_config.num_hidden_layers = 1
        self._cache_config.layer_types = ["full_attention"]

    def join_projections(self):
        """The input projections as one weight [fc_embedding | fc_hidden] (eh_proj, the layout of a GGUF file holding the drafter as a layer), set before loading."""
        hidden = self.hidden
        self.fc_embedding = self.fc_hidden = None
        self.eh_proj = ColumnParallelLinear(2 * hidden, hidden, bias=False)

    def lm_engine_graph_forward(self, input_ids, positions, hidden_states, outputs, logits, next_token):
        """A pass of the engine (cuda_graphs.run stage): the streams, the logits and the likeliest token of the last token into their buffers."""
        state, head = self(input_ids, positions, hidden_states, last_logits_only=True, cache_prepared=True)
        outputs.copy_(state)
        logits.copy_(head)
        next_token.copy_(head[0, -1].argmax().reshape(1))

    def prepare_cache(self, max_cache_len, device, dtype):
        if self._cache is None or self._cache.max_cache_len != int(max_cache_len) or self._cache.key_cache[0].device != device or self._cache.key_cache[0].dtype != dtype:
            self._cache = Qwen3_5StaticCache(self._cache_config, max_cache_len, device, dtype)
        else:
            self._cache.reset()

    def reset_sequence_state(self):
        if self._cache is not None:
            self._cache.reset()

    def release_sequence_state(self):
        clear_head_cache = getattr(self.lm_head, "clear_cache", None)
        if callable(clear_head_cache):
            clear_head_cache()
        self._cache = None

    def snapshot_sequence_state(self, previous=None, reuse_tokens=0):
        return None if self._cache is None else self._cache.snapshot(previous=previous, reuse_tokens=reuse_tokens)

    def restore_sequence_state(self, snapshot):
        if snapshot is None:
            self.reset_sequence_state()
        else:
            self._cache.restore(snapshot)

    def get_cache_length(self):
        return self._cache.get_seq_length()

    def truncate_cache(self, seq_length):
        self._cache.truncate(seq_length)

    def forward(self, input_ids, positions, hidden_states, inputs_embeds=None, compute_logits=True, last_logits_only=False, cache_prepared=False):
        """hidden_states: the streams [1, tokens, streams * hidden], of the target or of the previous draft. (streams, logits), or nothing for the tokens of a prompt."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        tokens, block, cache = hidden_states.shape[1], self.block, self._cache
        if inputs_embeds is None:
            embedded = self.embed_tokens(input_ids)
        elif inputs_embeds.shape[1] == tokens - 1:
            embedded = torch.cat((inputs_embeds, self.embed_tokens(input_ids[:, -1:])), dim=1)
        else:
            embedded = inputs_embeds
        dtype = (self.fc_hidden if self.eh_proj is None else self.eh_proj).weight.dtype
        fused = (DRAFT and block.hc_attn.fused(hidden_states[0]) and self.pre_fc_norm_hidden.is_cuda and self.pre_fc_norm_embedding.is_cuda and block.attn_q_norm.weight.is_cuda and block.attn_k_norm.weight.is_cuda
                 and dtype == torch.bfloat16 and fused_kernels is not None)  # a drafter's pass has about 100 small operations: one launch per norm, its rotation with it
        if fused:
            token = hc_kernels.norm_rows(embedded[0].float(), self.pre_fc_norm_embedding, self.eps, 1, self.hidden)[1]
            embedded = None
            hidden = hc_kernels.norm_rows(hidden_states[0], self.pre_fc_norm_hidden, self.eps, self.streams, self.hidden)[1].view(tokens * self.streams, self.hidden)
        else:
            token = rms_norm(embedded[0].float(), self.pre_fc_norm_embedding, self.eps).to(dtype)
            embedded = None
            normed = _grouped_rms(hidden_states[0], self.pre_fc_norm_hidden, self.hidden, self.eps) if DRAFT else rms_norm(hidden_states[0].float(), self.pre_fc_norm_hidden, self.eps)
            hidden = normed.view(tokens * self.streams, self.hidden).to(dtype)
            normed = None
        if self.eh_proj is None:
            state = (self.fc_hidden(hidden).view(tokens, self.streams, self.hidden) + self.fc_embedding(token)[:, None]).float().flatten(1)[None]
        else:  # fc_embedding(token) + fc_hidden(stream) for each stream, as one product over [token | stream]
            joined = torch.cat((token[:, None].expand(tokens, self.streams, self.hidden), hidden.view(tokens, self.streams, self.hidden)), dim=-1)
            state = self.eh_proj(joined.view(tokens * self.streams, 2 * self.hidden)).float().view(1, tokens, self.streams * self.hidden)
            joined = None
        hidden = token = None
        cos, sin = _rotary_tables(self.rotary_emb, positions)
        cos, sin = cos[0], sin[0]
        if not cache_prepared:
            cache.prepare_append()
        mixed, weights = block.hc_attn(state)
        rows = mixed[0]
        mixed = None
        if fused:
            k = fused_kernels.norm_rope(block.attn_k(rows), block.attn_k_norm.weight, cos, sin, self.eps, block.kv_heads, block.dim)
        else:
            k = rotate_(rms_norm(block.attn_k(rows).float().view(tokens, block.kv_heads, block.dim), block.attn_k_norm.weight, self.eps), cos, sin)
        v = block.attn_v(rows).view(tokens, block.kv_heads, block.dim)
        key, value = cache.key_cache[0], cache.value_cache[0]
        slots = cache.cache_seqlens + cache.cache_positions[:tokens]
        key.index_copy_(1, slots, k[None].to(key.dtype))
        value.index_copy_(1, slots, v[None].to(value.dtype))
        k = v = None
        if not compute_logits:
            if not cache_prepared:
                cache.advance(tokens)
            return None, None
        seqlens = cache.cache_seqlens
        if last_logits_only and tokens > 1:  # the tokens of a catch-up before the last one only write their K/V, as those of a prompt
            state, weights, rows, cos, sin = state[:, -1:], weights[:, -1:], rows[-1:], cos[-1:], sin[-1:]
            seqlens = seqlens + tokens - 1
            tokens = 1
        if fused:
            q_full = block.attn_q(rows)
            q = fused_kernels.norm_rope(q_full, block.attn_q_norm.weight, cos, sin, self.eps, block.heads, block.dim, block.dim * 2)
            attended = cache.attend_written(q[None].to(key.dtype), seqlens, 0, block.scaling)
            q = None
            output = block.attn_output(fused_kernels.gate_rows(attended[0].contiguous(), q_full, tokens * block.heads, block.dim, dtype))
            q_full = None
        else:
            q, gate = block.attn_q(rows).view(tokens, block.heads, block.dim * 2).chunk(2, dim=-1)
            q = rotate_(rms_norm(q.float(), block.attn_q_norm.weight, self.eps), cos, sin)
            attended = cache.attend_written(q[None].to(key.dtype), seqlens, 0, block.scaling)
            q = None
            output = block.attn_output((attended[0].float() * gate.float().sigmoid()).reshape(tokens, -1).to(dtype))
            gate = None
        attended = rows = None
        if block.moe.fused(block.hc_ffn, state):
            state = block.moe.forward_after(block.hc_ffn, state, output[None], weights)
        else:
            state = block.hc_attn.combine(state, output[None], weights)
            output = weights = None
            mixed, weights = block.hc_ffn(state)
            state = block.hc_ffn.combine(state, block.moe(mixed), weights)
        output = mixed = weights = None
        if not cache_prepared:
            cache.advance(hidden_states.shape[1])
        return state, self.lm_head(self.mixer(state))


# ----------------------------------------------------------------------------------------------------------------------------------------
# Loading from llama.cpp's GGUF layout

_HYPER_CONNECTIONS = {"norm.weight": "norm", "down.weight": "down.weight", "up.weight": "up.weight", "inject.weight": "inject.weight", "down_inject.weight": "down_inject.weight"}
_EXPERT_TENSORS = {"ffn_gate_exps.weight": "moe.experts.gate_exps", "ffn_up_exps.weight": "moe.experts.up_exps", "ffn_down_exps.weight": "moe.experts.down_exps"}
_BLOCK_TENSORS = {"ffn_gate_inp.weight": "moe.router.weight", "ffn_gate_shexp.weight": "moe.shared_gate.weight", "ffn_up_shexp.weight": "moe.shared_up.weight", "ffn_down_shexp.weight": "moe.shared_down.weight",
                  "indexer.q_proj.weight": "index_q.weight", "indexer.k_proj.weight": "index_k.weight", "indexer.q_norm.weight": "index_q_norm", "indexer.k_norm.weight": "index_k_norm",
                  "ple_key.weight": "ple.key.weight", "ple_value.weight": "ple.value.weight", "ple_norm_key.weight": "ple.norm_key", "ple_norm_query.weight": "ple.norm_query", "ple_norm_conv.weight": "ple.norm_conv",
                  "ssm_dt.bias": "ssm_dt"}
_NEXTN_TENSORS = {"eh_proj.weight": "eh_proj.weight", "enorm.weight": "pre_fc_norm_embedding", "hnorm.weight": "pre_fc_norm_hidden", "hc_head_norm.weight": "mixer.norm",
                  "hc_head_down.weight": "mixer.down.weight", "hc_head_up.weight": "mixer.up.weight"}  # the drafter's own tensors in a GGUF file holding it as an extra layer


def write_streams(write, output):
    """The output projection of a mixer on the LM decoding parts, its result added to the residual streams by the kernel's epilogue (each stream with its inject
    weight): write = (streams float32 [tokens, streams * hidden], inject weights [tokens, streams], codes, scales); output BF16 [tokens, width]. Returns None: nothing is
    left to inject."""
    streams, weights, codes, scales = write
    parts = lm_parts.library(streams.device)
    parts.linear_fp8(output.contiguous(), codes, scales, parts.GR_WRITE, streams, inj=weights)
    return None


def attach_parts(model, path, device):
    """The weights of the LM decoding parts (shared.kernels.lm_parts) of a parts file, as buffers of the modules beside the checkpoint's own (the layouts differ: a
    repacked checkpoint will hold one of the two; MMGP places them with the modules' weights; device: where the permutations are computed): so far the read side of every hyper-connection of the layers and of the output, and the router and shared expert of every layer. Under validation, part by part
    (lm_parts.PARTS: the parts switched on)."""
    model._lm_engine_parts = True
    connections = {f"blk.{index}.{name}": getattr(block, name) for index, block in enumerate(model.blk) for name in ("hc_attn", "hc_ffn")} if "hc" in lm_parts.PARTS else {}
    if connections:
        connections["output.mixer"] = model.output.mixer
    weights = lm_parts.load_weights(path, tuple(f"{name}." for name in connections), "cpu")
    for name, connection in connections.items():
        lm_parts.register(connection, connection.PARTS, [weights.get(f"{name}.{key}") for key in ("norm", "down.codes", "down.scales", "up.codes", "up.scales", "inject")])
    if "out" in lm_parts.PARTS:
        weights = lm_parts.load_weights(path, tuple(f"blk.{index}.{kind}.out." for index in range(len(model.blk)) for kind in ("attn", "gdn")), "cpu")
        device = "cpu"
        for index, block in enumerate(model.blk):
            kind = "attn" if block.layer_type == "full_attention" else "gdn"
            codes, scales = weights[f"blk.{index}.{kind}.out.codes"], weights[f"blk.{index}.{kind}.out.scales"]
            if kind == "gdn" and "gdnref" in lm_parts.PARTS:  # (the reference's own mixer: its output projection as it is)
                pass
            elif kind == "gdn":  # the Gated DeltaNet's output in the order of value heads of WanGP's checkpoint (the GGUF conversion's: head r * key heads + j there is head j * ratio + r here)
                ratio, heads, width = block.num_v_heads // block.num_k_heads, block.num_k_heads, block.head_v_dim
                order = torch.arange(block.num_v_heads, device=device).view(heads, ratio).T.reshape(-1)  # the original head of each head of WanGP's order
                codes = codes.view(codes.shape[0], block.num_v_heads, width)[:, order].reshape(codes.shape).contiguous()
            lm_parts.register(block, ("out_codes", "out_scales"), (codes, scales))
            if kind == "gdn" and "gdnref" in lm_parts.PARTS:  # every pass of the layer on the reference's kernels, its weights as the parts file holds them
                gdn_ref.attach(block, sum(other.layer_type == "linear_attention" for other in model.blk[:index]), lm_parts.load_weights(path, (f"blk.{index}.gdn.",), "cpu"), f"blk.{index}.gdn")
            elif kind == "gdn" and "gdn" in lm_parts.PARTS:  # q k v | gate in one projection, the rows of the value heads (v and the gate) in the same order
                joined = lm_parts.load_weights(path, (f"blk.{index}.gdn.qkvz.",), device)
                keys, head_rows = 2 * block.key_dim, (order[:, None] * width + torch.arange(width, device=device)).reshape(-1)
                rows = torch.cat((torch.arange(keys, device=device), keys + head_rows, keys + block.value_dim + head_rows))
                lm_parts.register(block, ("qkv_gate_codes", "qkv_gate_scales"), (joined[f"blk.{index}.gdn.qkvz.codes"][rows].contiguous(), joined[f"blk.{index}.gdn.qkvz.scales"][rows].contiguous()))
    if "attn" in lm_parts.PARTS and "out" in lm_parts.PARTS:  # the attention layers' q | k | v (with their output projection writing the streams)
        weights = lm_parts.load_weights(path, tuple(f"blk.{index}.attn.qkv." for index, block in enumerate(model.blk) if block.layer_type == "full_attention"), "cpu")
        for index, block in enumerate(model.blk):
            if block.layer_type == "full_attention":
                lm_parts.register(block, ("qkv_codes", "qkv_scales"), (weights[f"blk.{index}.attn.qkv.codes"], weights[f"blk.{index}.attn.qkv.scales"]))
    if "ple" in lm_parts.PARTS:
        for index, block in enumerate(model.blk):
            if block.ple is not None:
                weights = lm_parts.load_weights(path, (f"blk.{index}.ple.key.", f"blk.{index}.ple.value."), "cpu")
                if weights:
                    lm_parts.register(block.ple, ("key_codes", "key_scales", "value_codes", "value_scales"), [weights[f"blk.{index}.ple.{name}"] for name in ("key.codes", "key.scales", "value.codes", "value.scales")])
    if "head" in lm_parts.PARTS and connections:  # (with the output's mix on the parts: the head reads its BF16 rows)
        weights = lm_parts.load_weights(path, ("output.head.",), "cpu")
        lm_parts.register(model.output, ("head_codes", "head_scales"), (weights["output.head.codes"], weights["output.head.scales"]))
    if "moe" in lm_parts.PARTS:
        weights = lm_parts.load_weights(path, tuple(f"blk.{index}.moe." for index in range(len(model.blk))), "cpu")
        for index, block in enumerate(model.blk):
            ones = torch.ones(lm_parts.MAX_ROWS, dtype=torch.float32, device="cpu")  # the shared expert arrives scaled by its gate
            lm_parts.register(block.moe, block.moe.PARTS, [weights[f"blk.{index}.moe.{key}"] for key in ("router", "shared_gate_up.codes", "shared_gate_up.scales", "shared_down.codes", "shared_down.scales")] + [ones])


PARTS_LAYOUT_KEY, PARTS_LAYOUT = "qwen4exp.lm_parts.layout", "fp8_rows_1"


def gguf_parts_checkpoint(path):
    """Whether a GGUF file is a parts checkpoint: the dense weights of the model's layers and of its output mix in the layouts of the LM decoding parts alone (row-scaled
    FP8 codes with BF16 row scales, each stored once under the name of the buffer its module reads it from), which then run every pass; the routed experts, the token
    table, the drafters' head, the indexer and the drafter's layer as in the other checkpoints."""
    from .gguf_metadata import read_metadata
    layout = read_metadata(path, (PARTS_LAYOUT_KEY,)).get(PARTS_LAYOUT_KEY)
    if layout not in (None, PARTS_LAYOUT):
        raise ValueError(f"{path}: layout {layout!r} of the LM decoding parts is not one this version reads")
    return layout is not None


def finish_parts_checkpoint(model):
    """After the load of a parts checkpoint: what its modules read beside the file's tensors (the shared expert arrives scaled by its gate)."""
    for block in model.blk:
        lm_parts.register(block.moe, ("ones",), [torch.ones(lm_parts.MAX_ROWS, dtype=torch.float32, device="cpu")])


def fused_split_map(config):
    """MMGP's split map of the projections that newer llama.cpp conversions store as one weight [a | b] (rows of a, then rows of b): split into row views of it, nothing copied."""
    key_dim = int(config.linear_num_key_heads) * int(config.linear_key_head_dim)
    value_dim, value_heads, rank, streams = int(config.linear_num_value_heads) * int(config.linear_value_head_dim), int(config.linear_num_value_heads), int(config.hc_lowrank), int(config.hc_count)
    return {"attn_qkv_gate": {"mapped_modules": ["attn_qkv", "attn_gate"], "split_sizes": [2 * key_dim + value_dim, value_dim]},
            "ssm_beta_alpha": {"mapped_modules": ["ssm_beta", "ssm_alpha"], "split_sizes": [value_heads, value_heads]},
            "down_inject": {"mapped_modules": ["down", "inject"], "split_sizes": [rank, streams]}}


def gguf_has_drafter(path):
    """Whether a GGUF file holds the drafter as an extra layer (newer llama.cpp conversions)."""
    from .gguf_metadata import read_metadata
    return bool(read_metadata(path, ("qwen4exp.nextn_predict_layers",)).get("qwen4exp.nextn_predict_layers"))


def gguf_state_dict_names(state_dict, quant_map=None, tied_map=None, layers=None, drafter=False):
    """The GGUF tensors under the names of this module tree (a preprocess_sd of MMGP's loader). Expert rows become plain tensors in their storage, with their type. layers: the
    target's layer count, beyond which a layer is the drafter's (kept with drafter, else left out)."""
    from shared.qtypes.gguf import expert_tensor
    new = {}
    for name, tensor in state_dict.items():
        if name == "per_layer_token_embd.weight":
            continue  # the n-gram table stays on the drive
        if ".parts_" in name:  # a parts checkpoint: the tensors of the LM decoding parts under their buffers' names, the E4M3 codes stored as I8
            tensor = tensor.as_subclass(torch.Tensor)
            new[name] = tensor.view(torch.uint8) if tensor.dtype == torch.int8 else tensor
            continue
        if name.startswith("output_hc_"):
            new["output.mixer." + _HYPER_CONNECTIONS[name[len("output_hc_"):]]] = tensor
        elif name == "output.weight":
            new["output.head.weight"] = tensor
        elif name.startswith("blk."):
            _, layer, rest = name.split(".", 2)
            prefix = f"blk.{layer}."
            if layers is not None and int(layer) >= layers:
                if not drafter or rest.startswith("indexer."):  # the drafter attends to all its keys: no indexer
                    continue
                if rest.startswith("nextn."):
                    new["mtp." + _NEXTN_TENSORS[rest[len("nextn."):]]] = tensor
                    continue
                prefix = "mtp.block."
            if rest in _EXPERT_TENSORS:
                new[prefix + _EXPERT_TENSORS[rest]] = expert_tensor(tensor)
            elif rest.startswith("exps_nvfp4."):  # NVFP4 routed experts in the layout of the row banks: codes and E4M3 scales stored as I8, viewed as they are read
                part = rest[len("exps_nvfp4."):]
                tensor = tensor.as_subclass(torch.Tensor)
                new[prefix + "moe.experts." + part] = tensor.view(torch.float8_e4m3fn if part.endswith("_scale") else torch.uint8) if tensor.dtype == torch.int8 else tensor
            elif rest == "ffn_gate_inp_shexp.weight":
                new[prefix + "moe.shared_router.weight"] = tensor.as_subclass(torch.Tensor).view(1, -1)
            elif rest == "ple_conv1d.weight":
                new[prefix + "ple.conv"] = tensor.as_subclass(torch.Tensor)  # a small kernel stored in FP16, read in float32
            elif rest == "ssm_conv1d.weight":
                new[prefix + rest] = tensor.unsqueeze(1)
            elif rest.startswith(("hc_attn_", "hc_ffn_")):
                group, part = rest.split("_", 2)[1:]
                new[f"{prefix}hc_{group}." + _HYPER_CONNECTIONS[part]] = tensor
            else:
                new[prefix + _BLOCK_TENSORS.get(rest, rest)] = tensor
        else:
            new[name] = tensor
    return new, quant_map, tied_map


def draft_shared_weights(state_dict, quant_map=None, tied_map=None):
    """The drafter reads the target's token table and head (a postprocess_sd of MMGP's loader)."""
    for source, target in (("token_embd.weight", "mtp.embed_tokens.weight"), ("output.head.weight", "mtp.lm_head.weight")):
        state_dict[target] = state_dict[source]
        if quant_map is not None and source.rsplit(".", 1)[0] in quant_map:
            quant_map[target.rsplit(".", 1)[0]] = dict(quant_map[source.rsplit(".", 1)[0]])
    return state_dict, quant_map, tied_map


def open_ngram_table(table_path, metadata_path, config):
    """The n-gram table of the second shard: its place in the file, the hash from the first shard's metadata."""
    from shared.qtypes import gguf
    from .gguf_metadata import read_metadata
    from ..layers.ngram_table import NgramTable
    info = next(tensor for tensor in gguf._gguf_get_index(table_path).tensor_infos if tensor.name == "per_layer_token_embd.weight")
    values, rows = info.raw_shape
    block, size = gguf._quantization_sizes(info.tensor_type)
    if block != 32 or size != 18:
        raise NotImplementedError(f"The n-gram table reader expects IQ4_NL rows, not {info.tensor_type}")
    metadata = read_metadata(metadata_path, ("qwen4exp.ple.layer_multipliers", "qwen4exp.ple.head_offsets", "qwen4exp.ple.head_vocab_sizes"))
    return NgramTable(table_path, info.data_offset, rows, values // block * size, values, int(config.ngram_size), int(config.heads_per_ngram),
                      metadata["qwen4exp.ple.layer_multipliers"], metadata["qwen4exp.ple.head_offsets"], metadata["qwen4exp.ple.head_vocab_sizes"])
