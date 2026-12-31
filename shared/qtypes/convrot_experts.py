# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Shared routing for expert banks in the regular ConvRot256 basis.

MMGP supplies one batch of addresses at a time. Formats own decoding, their
activation precision and their projection kernels. The tile plan, SwiGLU7
rotation and deterministic slot reduction are independent of storage.
"""
import weakref

import torch
from mmgp.expert_compute import ExpertFormat
from .int8_convrot import _rotate_activation

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

TRITON_AVAILABLE = triton is not None
EXPERT_CHUNK = 32
_MATRICES = ("W_gate_up", "W_down")


def bind_codebooks(model, state_dict, tables, shape):
    """MMGP places the two shared tables with the router. Resolve them again after every block transfer."""
    for key in state_dict:
        if not key.endswith("." + tables[0]):
            continue
        prefix = key.rsplit(".", 1)[0]
        layer = model.get_submodule(prefix)
        for field in tables:
            table = state_dict.get(prefix + "." + field)
            if table is None or table.shape != shape or table.dtype != torch.float32 or not table.is_contiguous():
                raise ValueError(f"Expected a contiguous {shape} FP32 codebook for {prefix}.{field}")
            layer.register_buffer(field, torch.empty_like(table, device="meta"))
        for bank in layer.banks:
            bank.codebook_layer = weakref.ref(layer)


class RotatedExperts(ExpertFormat):
    """ConvRot256 with per-group E4M3 and per-channel FP32 scales."""

    def tensors(self, experts, hidden, intermediate, gated=True, blocks=None):
        if not gated or hidden % 256 or intermediate % 256:
            return None
        fields = {}
        for name, rows, cols in (("W_gate_up", 2 * intermediate, hidden), ("W_down", hidden, intermediate)):
            groups = cols // self.group_size
            fields[name] = ((experts, rows, groups * self.group_bytes), self.packed_dtype)
            fields[name + "_s_rel"] = ((experts, rows, groups), torch.float8_e4m3fn)
            fields[name + "_s_channel"] = ((experts, rows), torch.float32)
        return fields

    def matches(self, tensors):
        for name in _MATRICES:
            codes, scales, channels = (tensors[name + suffix] for suffix in ("", "_s_rel", "_s_channel"))
            if (codes.dtype != self.packed_dtype or scales.dtype != torch.float8_e4m3fn or channels.dtype != torch.float32
                    or codes.ndim != 3 or scales.ndim != 3 or codes.shape[:2] != scales.shape[:2] or channels.shape != codes.shape[:2]
                    or codes.size(-1) != scales.size(-1) * self.group_bytes
                    or not all(t.is_contiguous() for t in (codes, scales, channels))):
                return False
        return True

    def blocks(self, hidden, intermediate, tensors):
        return self.group_size, self.group_size

    def tables(self, bank):
        layer = bank.codebook_layer()
        return tuple(getattr(layer, field) for field in self.table_names)


if TRITON_AVAILABLE:
    from shared.kernels.convrot_int8_triton import _hadamard_step
    from shared.kernels.expert_dense_triton import RoutedPass, _activate

    @triton.jit(do_not_specialize=("count", "capacity", "stride"))
    def _plan(Offsets, Order, Plan, count, capacity, stride, M: tl.constexpr, E: tl.constexpr):
        # One program per expert and row window. The header maps transfer boundaries to tile ranges.
        # Each tile then gives both projections its expert, first routed pair and exclusive row limit.
        i, window = tl.program_id(0), tl.program_id(1)
        first = window * capacity
        last = first + capacity
        prior = tl.arange(0, E)
        ids = tl.load(Order + prior, prior < i, 0)
        a = tl.maximum(first, tl.load(Offsets + ids))
        b = tl.minimum(last, tl.load(Offsets + ids + 1))
        start = tl.sum(tl.where(prior < i, tl.maximum(b - a + M - 1, 0) // M, 0), 0)
        expert = tl.load(Order + i)
        lo = tl.maximum(first, tl.load(Offsets + expert))
        hi = tl.minimum(last, tl.load(Offsets + expert + 1))
        n = tl.maximum(hi - lo + M - 1, 0) // M
        ptr = Plan + window * stride
        tl.store(ptr + i, start)
        if i == count - 1:
            tl.store(ptr + count, start + n)
        for k in range(0, n, 32):
            tile = k + tl.arange(0, 32)
            pos = ptr + count + 1 + (start + tile) * 3
            tl.store(pos, i, tile < n)
            tl.store(pos + 1, lo + tile * M, tile < n)
            tl.store(pos + 2, hi, tile < n)


    @triton.jit
    def _tile(Plan, count, tile, first_expert, M: tl.constexpr, B: tl.constexpr):
        record = Plan + count + 1 + tile * 3
        local = tl.load(record) - first_expert
        pairs = tl.load(record + 1) + tl.arange(0, M)
        mask = pairs < tl.load(record + 2)
        cols = tl.program_id(0) * B + tl.arange(0, B)
        return local, pairs, mask, cols


    @triton.jit
    def _rotated_mid(gate, acc, M: tl.constexpr, B: tl.constexpr):
        # Round both projections before SwiGLU7, then rotate each 256-wide group.
        gate = gate.to(tl.bfloat16).to(tl.float32)
        up = acc.to(tl.bfloat16).to(tl.float32)
        mid = _activate(gate, up, tl.bfloat16, 1).to(tl.float32)
        mid = _hadamard_step(mid, M, B, 1)
        mid = _hadamard_step(mid, M, B, 4)
        mid = _hadamard_step(mid, M, B, 16)
        mid = _hadamard_step(mid, M, B, 64)
        return (mid * 0.0625).to(tl.bfloat16)


    @triton.jit
    def _store(Y, Slots, pairs, mask, cols, base, gate, acc, GATED: tl.constexpr, N: tl.constexpr, M: tl.constexpr, B: tl.constexpr):
        if GATED:
            value = _rotated_mid(gate, acc, M, B).to(Y.dtype.element_ty)
            dest = pairs - base
        else:
            value = acc.to(tl.bfloat16)
            dest = tl.load(Slots + pairs, mask, 0)
        tl.store(Y + dest[:, None] * N + cols[None, :], value, mask[:, None])


    @triton.jit(do_not_specialize=("count", "first_expert", "stop", "base"))
    def _project(X, W, Y, Rows, Slots, Plan, count, first_expert, stop, base,
                      K: tl.constexpr, N: tl.constexpr, GATED: tl.constexpr, M: tl.constexpr, B: tl.constexpr):
        tile = tl.load(Plan + first_expert) + tl.program_id(1)
        if tile >= tl.load(Plan + stop):
            return
        local, pairs, mask, cols = _tile(Plan, count, tile, first_expert, M, B)
        if GATED:
            rows = tl.load(Rows + pairs, mask, 0)
            gate = tl.zeros((M, B), tl.float32)
        else:
            gate = None
            rows = pairs - base
        acc = tl.zeros((M, B), tl.float32)
        first = local * (2 * N if GATED else N) + cols
        for k in range(0, K, 32):
            inner = k + tl.arange(0, 32)
            a = tl.load(X + rows[:, None] * K + inner[None, :], mask[:, None], 0.)
            w = W + first[None, :] * K + inner[:, None]
            if GATED:
                gate = tl.dot(a, tl.load(w), gate)
                w += N * K
            acc = tl.dot(a, tl.load(w), acc)
        _store(Y, Slots, pairs, mask, cols, base, gate, acc, GATED, N, M, B)


    @triton.jit
    def _reduce_slots(Y, Probs, Out, H: tl.constexpr, TOPK: tl.constexpr, B: tl.constexpr):
        # Match the FP32 sum over contiguous slots, four partial sums folded left.
        # An explicit FMA with zero rounds each product before the first addition.
        token = tl.program_id(0) // (H // B)
        cols = tl.program_id(0) % (H // B) * B + tl.arange(0, B)
        zero = tl.zeros((B,), tl.float32)
        total = zero
        for i in tl.static_range(4):
            part = zero
            for j in tl.static_range(i, TOPK, 4):
                pair = token * TOPK + j
                value = tl.load(Y + pair.to(tl.int64) * H + cols).to(tl.float32)
                p = tl.load(Probs + pair)
                part += tl.fma(value, tl.full((B,), p, tl.float32), zero)
            total += part
        tl.store(Out + token * H + cols, total)


    class RotatedPass(RoutedPass):
        expert_chunk = EXPERT_CHUNK
        tile_rows = None

        def __init__(self, bank, x, ids, probabilities, order, tables=(None, None)):
            if bank.activation != "swiglu7":
                raise ValueError("ConvRot256 routed experts require SwiGLU7")
            super().__init__(bank, x, ids, probabilities, order, defer_weighting=True)
            self.tables = tables
            # Turing tensor cores take FP16 operands. Keep FP32 accumulation and BF16 rounding.
            self.turing = torch.cuda.get_device_capability(x.device) < (8, 0)
            self.x = self._prepare_input(x)
            limit = getattr(bank, "max_prefill_rows", self.tokens) or self.tokens
            self.capacity = min(limit, self.tokens) * self.topk
            self.mid = self._allocate_mid(self.capacity, bank.intermediate)
            self.m = self.tile_rows or (16 if self.turing or self.tokens < 1024 else 64)
            self.plan = None
            if self.count and self.capacity:
                # At most one partially filled tile per expert. Keep even the last window on the device.
                max_tiles = triton.cdiv(self.capacity, self.m) + self.count
                stride = self.count + 1 + 3 * max_tiles
                windows = triton.cdiv(len(self.rows), self.capacity)
                self.plan = torch.empty((windows, stride), dtype=torch.int32, device=x.device)
                _plan[(self.count, windows)](self.offsets, self.order, self.plan, self.count, self.capacity, stride,
                                                  self.m, triton.next_power_of_2(self.count), num_warps=1)

        def _prepare_input(self, x):
            return _rotate_activation(x.half() if self.turing else x, 256)

        def _allocate_mid(self, rows, cols):
            return self.x.new_empty((rows, cols))

        def _weights(self, pointers, experts, index, rows, cols):
            raise NotImplementedError

        def _gate(self, weights, args, grid, h, d, stages):
            _project[(d // 256, grid)](self.x, weights, self.mid, *args, h, d, True, self.m, 256,
                                      num_warps=8, num_stages=stages)

        def _down(self, weights, args, grid, h, d, stages):
            _project[(h // 128, grid)](self.mid, weights, self.y, *args, d, h, False, self.m, 128,
                                      num_warps=4, num_stages=stages)

        def run(self, pointers, start=0, stop=None):
            stop = self.count if stop is None else stop
            if self.plan is None:
                return
            h, d, m = self.bank.hidden, self.bank.intermediate, self.m
            # Turing has 64 KiB of shared memory. The three-stage gate/up tile needs at least 72 KiB.
            gate_stages, down_stages = (1, 2) if m == 16 else (3, 4)
            for first in range(start, stop, self.expert_chunk):
                end = min(first + self.expert_chunk, stop)
                experts = self.order[first:end]
                gu = self._weights(pointers, experts, 0, 2 * d, h)
                for w in range(len(self.plan)):
                    base = w * self.capacity
                    grid = triton.cdiv(min(self.capacity, len(self.rows) - base), m) + len(experts)
                    args = self.rows, self.slots, self.plan[w], self.count, first, end, base
                    self._gate(gu, args, grid, h, d, gate_stages)
                    if w == 0:
                        # Keep both matrices only when another window needs them (192 MiB vs 128 MiB).
                        if len(self.plan) == 1:
                            gu = None
                        down = self._weights(pointers, experts, 1, h, d)
                    self._down(down, args, grid, h, d, down_stages)
                del gu, down

        def _reduce(self):
            h = self.bank.hidden
            out = self.y.new_empty((self.tokens, h), dtype=torch.float32)
            if self.tokens:
                _reduce_slots[(self.tokens * (h // 256),)](self.y, self.probs, out, h, self.topk, 256,
                                                           num_warps=4, enable_fp_fusion=False)
            return out

        def finish(self):
            self.plan = self.mid = self.tables = None
            return super().finish()
