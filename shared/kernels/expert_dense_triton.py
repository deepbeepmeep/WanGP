# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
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
# The fused expert kernel is MAGI-2's flash_mh_moe head kernel, adapted for WanGP: any group of experts per launch (through tables of
# their row ranges), expert outputs stored by assignment slot and summed in a fixed order (no atomic adds), SwiGLU or SwiGLU7.
"""Routed experts of passes of many rows per expert (the MoE layers of a diffusion transformer: tens of thousands of tokens per call),
computed on BF16 weights: the experts of a pass, as they become available (GPU copies, batches streamed through MMGP's ring), are
dequantized EXPERT_CHUNK at a time into BF16 scratch by their format (its dequantize_experts(bank, pointers, experts)), then one fused
launch computes the routed rows of the chunk: gate and up products, the activation and the down product in registers per tile of rows,
each (token, slot) output written at its slot; finish() sums the slots of each token in order. The weights are read once per tile of
rows instead of once per (token, slot) pair, and no activation of all pairs is kept (the gate / up outputs stay in registers)."""
from functools import cache

import numpy as np
import torch
import triton
import triton.language as tl

EXPERT_CHUNK = 64  # experts dequantized to BF16 at a time (MAGI-2: 126 MB of scratch instead of 503 for a bank of 256)
ACTIVATIONS = {"swiglu": 0, "swiglu7": 1}  # swiglu7: GPT-OSS / MAGI-2, gate clamped at 7, up at +-7, gate * sigmoid(1.702 gate) * (up + 1)
_LOG2_CHUNK = EXPERT_CHUNK.bit_length()


@cache
def supported(device):
    """BF16 tensor cores: NVIDIA GPUs from compute capability 8.0."""
    return device.type == "cuda" and torch.version.hip is None and torch.cuda.get_device_capability(device) >= (8, 0)


def _block_config(device, hidden):
    shared = torch.cuda.get_device_properties(device).shared_memory_per_block_optin  # upstream's config needs 120 KB (MAGI-2's dims), 84 KB the small one
    if hidden >= 512:
        # A program accumulates all output columns. At 512 the 64 x 32 tile with two stages needs 164 KiB.
        return (32, 64, 16, 1, 4)
    return (128, 64, 32, 2, 8) if shared >= 122880 else (64, 64, 32, 2, 4)  # (BLOCK_T, BLOCK_DH, BLOCK_DE, stages, warps): sm_86 / 89 / 120 have ~99 KB


@triton.jit
def _activate(gate, up, out_dtype: tl.constexpr, ACT: tl.constexpr):
    if ACT == 1:
        gate = tl.minimum(gate, 7.0)
        up = tl.maximum(tl.minimum(up, 7.0), -7.0)
        return (gate * tl.sigmoid(1.702 * gate) * (up + 1.0)).to(out_dtype)
    return (gate * tl.sigmoid(gate) * up).to(out_dtype)


@triton.jit
def _expert_of_tile(cu_tiles_ptr, tile_id, count, LOG2: tl.constexpr):
    lo = 0
    hi = count
    for _ in tl.static_range(0, LOG2 + 1):
        mid = (lo + hi + 1) // 2
        below = tl.load(cu_tiles_ptr + mid) <= tile_id
        lo = tl.where(below, mid, lo)
        hi = tl.where(below, hi, mid - 1)
    return lo


@triton.jit(do_not_specialize=("count", "stride_x"), do_not_specialize_on_alignment=("experts_ptr",))
def _experts_kernel(x_ptr, wg_ptr, wu_ptr, wd_ptr, y_ptr, rows_ptr, slots_ptr, probs_ptr, offsets_ptr, experts_ptr, cu_tiles_ptr, count, stride_x,
                    D_HEAD: tl.constexpr, D_EXPERT: tl.constexpr, LOG2: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_DH: tl.constexpr,
                    BLOCK_DE: tl.constexpr, ACT: tl.constexpr):
    # tiles of BLOCK_T routed rows of the count experts of a chunk (their bank ids in experts_ptr, weights in chunk order); the grid
    # covers every pair of the pass, the programs past the chunk's tiles return at once (no host round trip for their number)
    tile_id = tl.program_id(0)
    if tile_id >= tl.load(cu_tiles_ptr + count):
        return
    expert = _expert_of_tile(cu_tiles_ptr, tile_id, count, LOG2)
    expert64 = expert.to(tl.int64)
    bank_expert = tl.load(experts_ptr + expert)
    start = tl.load(offsets_ptr + bank_expert) + (tile_id - tl.load(cu_tiles_ptr + expert)) * BLOCK_T
    n = tl.minimum(start + BLOCK_T, tl.load(offsets_ptr + bank_expert + 1)) - start
    t_offs = tl.arange(0, BLOCK_T)
    t_mask = t_offs < n
    rows = tl.load(rows_ptr + start + t_offs, mask=t_mask, other=0).to(tl.int64)
    probs = tl.load(probs_ptr + start + t_offs, mask=t_mask, other=0.0)
    dh_offs = tl.arange(0, BLOCK_DH)
    de_offs = tl.arange(0, BLOCK_DE)
    out_offs = tl.arange(0, D_HEAD)
    y = tl.zeros([BLOCK_T, D_HEAD], dtype=tl.float32)
    for de in tl.range(0, D_EXPERT, BLOCK_DE):
        gate = tl.zeros([BLOCK_T, BLOCK_DE], dtype=tl.float32)
        up = tl.zeros([BLOCK_T, BLOCK_DE], dtype=tl.float32)
        for dh in tl.static_range(0, D_HEAD, BLOCK_DH):
            x = tl.load(x_ptr + rows[:, None] * stride_x + (dh + dh_offs)[None, :], mask=t_mask[:, None], other=0.0)
            w_offs = expert64 * D_HEAD * D_EXPERT + (dh + dh_offs)[:, None] * D_EXPERT + (de + de_offs)[None, :]
            gate += tl.dot(x, tl.load(wg_ptr + w_offs))
            up += tl.dot(x, tl.load(wu_ptr + w_offs))
        hidden = _activate(gate, up, wd_ptr.dtype.element_ty, ACT)
        y += tl.dot(hidden, tl.load(wd_ptr + expert64 * D_EXPERT * D_HEAD + (de + de_offs)[:, None] * D_HEAD + out_offs[None, :]))
    slots = tl.load(slots_ptr + start + t_offs, mask=t_mask, other=0).to(tl.int64)
    tl.store(y_ptr + slots[:, None] * D_HEAD + out_offs[None, :], y * probs[:, None], mask=t_mask[:, None])


def captured_order(order, device):
    """Record the fixed expert order without pinning or retaining a temporary host array."""
    # MMGP supplies runs of consecutive expert IDs. Usually a whole bank is one run.
    # Recreate each run on replay so a graph never reads a released NumPy buffer.
    ids = np.asarray(order, dtype=np.int64)
    if not len(ids):
        return torch.empty(0, dtype=torch.int64, device=device)
    runs = np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1)
    parts = [torch.arange(int(run[0]), int(run[-1]) + 1, dtype=torch.int64, device=device) for run in runs]
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class RoutedPass:
    """A pass of many rows over one bank (mmgp.expert_compute.RoutedExperts with dense_pass): run(pointers, start, stop) computes the
    experts [start, stop) of order (an int array of experts) from the addresses of the pointer table (int64 [experts, tensors]: GPU
    copies or streamed batches), finish() gives the float32 [tokens, hidden] sum once every routed expert has run (the pairs of the
    experts that never run, and ids of -1, count for nothing). ids: the routing on the device (int [tokens, topk]). Everything stays on
    the device: no host round trip, so that the GPU never waits for the host between the bank calls of a layer."""

    def __init__(self, bank, x, ids, probabilities, order, *, defer_weighting=False):
        if bank.activation not in ACTIVATIONS or not bank.gated:
            raise NotImplementedError(f"The dense expert pass computes {', '.join(ACTIVATIONS)}, not {bank.activation}")
        if x.dtype != torch.bfloat16:
            raise ValueError(f"The dense expert pass takes BF16 activations, not {x.dtype}")
        self.bank, self.x, device = bank, x.contiguous(), x.device
        self.tokens, self.topk = ids.shape
        self.count = len(order)
        if torch.cuda.is_current_stream_capturing():
            self.order = captured_order(order, device)
        else:
            self.order = torch.from_numpy(np.asarray(order, dtype=np.int64)).pin_memory().to(device, non_blocking=True)  # a small transient buffer
        flat = ids.reshape(-1).long()
        # offsets[e]: the pairs of ids below e (-1 included), sorted first: expert e's rows are [offsets[e], offsets[e + 1]) of the sorted pairs
        self.offsets = torch.zeros(bank.num_experts + 1, dtype=torch.int64, device=device).scatter_add_(0, flat + 1, torch.ones_like(flat)).cumsum_(0).to(torch.int32)
        order_of_pairs = flat.argsort(stable=True)
        self.rows, self.slots = (order_of_pairs // self.topk).to(torch.int32), order_of_pairs.to(torch.int32)
        # A pass whose down projection already rounds to BF16 can weight the
        # slots in its final FP32 reduction. Keep probabilities in token order.
        probs = probabilities.reshape(-1).float()
        self.probs = (probs if defer_weighting else probs[order_of_pairs]).contiguous()
        del order_of_pairs, flat
        dtype = torch.bfloat16 if defer_weighting else torch.float32
        self.y = torch.zeros(self.tokens * self.topk, bank.hidden, dtype=dtype, device=device)

    def _reduce(self):
        return self.y.view(self.tokens, self.topk, self.bank.hidden).sum(1)

    def finish(self):
        output = self._reduce()
        self.y = self.rows = self.slots = self.probs = self.x = self.offsets = self.order = None
        return output


def pass_factory(bank):
    return getattr(bank, "_native_dense_pass", None) or getattr(bank.format, "dense_pass", None)


def pair_workspace(bank, topk):
    """Fixed unpack scratch and result bytes per token in a dense pass.

    RoutedPass retains every selected slot for a deterministic reduction. A
    format that reduces into a token accumulator can skip this allowance.
    """
    from mmgp.expert_plan import workspace
    sizes = workspace(bank, topk)
    return sizes.unpack, sizes.slots


class DequantizedPass(RoutedPass):
    def __new__(cls, bank, x, ids, probabilities, order):
        # A bank or its storage format may supply the same streamed run/finish contract.
        factory = pass_factory(bank)
        if factory is not None:
            job = factory(bank, x, ids, probabilities, order)
            if job is not None:
                return job
        return super().__new__(cls)

    def __init__(self, bank, x, ids, probabilities, order):
        super().__init__(bank, x, ids, probabilities, order)
        self.config = _block_config(x.device, bank.hidden)

    def run(self, pointers, start=0, stop=None):
        stop = self.count if stop is None else stop
        block_t, block_dh, block_de, stages, warps = self.config
        bank, grid = self.bank, (triton.cdiv(self.tokens * self.topk, block_t) + EXPERT_CHUNK,)
        for first in range(start, stop, EXPERT_CHUNK):
            experts = self.order[first:min(first + EXPERT_CHUNK, stop)]
            n = experts.numel()
            gate, up, down = bank.format.dequantize_experts(bank, pointers, experts)
            cu_tiles = torch.zeros(n + 1, dtype=torch.int32, device=experts.device)
            torch.cumsum((self.offsets[experts + 1] - self.offsets[experts] + block_t - 1) // block_t, 0, out=cu_tiles[1:])
            _experts_kernel[grid](self.x, gate, up, down, self.y, self.rows, self.slots, self.probs, self.offsets, experts, cu_tiles, n,
                                  self.x.stride(0), D_HEAD=bank.hidden, D_EXPERT=bank.intermediate, LOG2=_LOG2_CHUNK, BLOCK_T=block_t,
                                  BLOCK_DH=block_dh, BLOCK_DE=block_de, ACT=ACTIVATIONS[bank.activation], num_stages=stages, num_warps=warps)
            del gate, up, down, cu_tiles


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
