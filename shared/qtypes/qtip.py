# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""LatentFlow QTIP trellis-coded experts paired with asymmetric W4A8 projections.

Layout and rotation conventions from Alissonerdx/MAGI-2-ComfyUI and
https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/backend/w4a8_ops.py.
The checkpoint carries the codebooks. Keep them on the layer, outside the per-expert ring.
"""
import torch

from shared.kernels import kernel_policy
from . import convrot_experts

try:
    from wgpkernels import qtip as _native
except (ImportError, OSError):
    _native = None

_TABLES = ("W_gate_up_codebook_qtip", "W_down_codebook_qtip")


def checkpoint_label(name):
    if "qtip" in name:
        from shared.utils.checkpoint_quantization import LABELS, format_of
        kind = format_of(name)
        if kind in ("qtip2", "qtip15"):
            return LABELS[kind]
    return ""


def bind_codebooks(model, state_dict):
    convrot_experts.bind_codebooks(model, state_dict, _TABLES, (1024, 2))


def _native_path(bank, x):
    if (_native is None or (bank.hidden, bank.intermediate) != (512, 2048)
            or kernel_policy.first({"wgpkernels": True, "triton": True}) != "wgpkernels"
            or not _native.available(x.device)):
        return None
    if kernel_policy.allow_approximate() and x.data_ptr() % 16 == 0:
        return QtipInt8Pass
    if torch.cuda.get_device_capability(x.device) >= (8, 0):
        return QtipBf16Pass


class QtipExperts(convrot_experts.RotatedExperts):
    """Each symbol selects a pair of weights from a 10-bit sliding window, reset at each output row."""
    group_size = 64
    packed_dtype = torch.uint8
    table_names = _TABLES

    def __init__(self, symbol_bits):
        self.symbol_bits = symbol_bits
        self.group_bytes = 4 * symbol_bits
        self.name = "qtip_tcq_2bit" if symbol_bits == 4 else "qtip_tcq_15bit"

    def dense_pass(self, bank, x, ids, probabilities, order):
        factory = _native_path(bank, x) or QtipPass
        return factory(bank, x, ids, probabilities, order, self.tables(bank), self.symbol_bits)

    dense_pass.expert_chunk = convrot_experts.EXPERT_CHUNK
    dense_pass.slot_bytes = 2  # unweighted BF16 down projections
    dense_pass.buffered_pairs = True
    dense_pass.packed_bytes = 2  # rotated activation retained beside the original input


EXPERT_FORMATS = (QtipExperts(4), QtipExperts(3))


if convrot_experts.TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    from shared.kernels.fp8_block_triton import _e4m3_bits_to_f32

    @triton.jit(do_not_specialize_on_alignment=("Experts",))
    def _qtip_unpack(Ptrs, Experts, Table, Out, FIELD: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BITS: tl.constexpr):
        # Each tile reads its own history. State resets at the start of a row, never at scale boundaries.
        e = tl.program_id(1)
        ptr = Ptrs + tl.load(Experts + e) * 6 + FIELD
        data = tl.load(ptr).to(tl.pointer_type(tl.uint8))
        rel = tl.load(ptr + 1).to(tl.pointer_type(tl.uint8))
        channel = tl.load(ptr + 2).to(tl.pointer_type(tl.float32))
        tile = tl.program_id(0)
        row = (tile // (K // 128)) * 16 + tl.arange(0, 16)
        # Read the E4M3 scales as bytes even on GPUs without native FP8 loads.
        if BITS == 4:
            # Decode both symbols of a byte together. They use the same history and scale.
            byte = (tile % (K // 128)) * 32 + tl.arange(0, 32)
            p = data + row[:, None] * (K // 4) + byte[None, :]
            cur = tl.load(p).to(tl.int32)
            prev = tl.load(p - 1, byte[None, :] > 0, 0).to(tl.int32)
            even = ((prev & 3) << 8) | (prev & 240) | (cur & 15)
            odd = ((prev & 48) << 4) | ((cur & 15) << 4) | (cur >> 4)
            group = tl.load(rel + row[:, None] * (K // 64) + byte[None, :] // 16)
            scale = _e4m3_bits_to_f32(group) * tl.load(channel + row)[:, None]
            index = tl.join(even, odd).reshape(16, 64)
            vectors = tl.load(Table + index[:, :, None] * 2 + tl.arange(0, 2)[None, None, :])
            vals = vectors.reshape(16, 32, 4) * scale[:, :, None]
        else:
            # MSB-first three-bit stream. Locate the last bit, including symbols crossing bytes.
            pair = (tile % (K // 128)) * 64 + tl.arange(0, 64)
            end = pair * 3 + 2
            byte = end // 8
            p = data + row[:, None] * (K * 3 // 16) + byte[None, :]
            window = (tl.load(p - 2, byte[None, :] >= 2, 0).to(tl.int32) << 16)
            window |= tl.load(p - 1, byte[None, :] >= 1, 0).to(tl.int32) << 8
            window |= tl.load(p).to(tl.int32)
            index = (window >> (7 - end[None, :] % 8)) & 1023
            group = tl.load(rel + row[:, None] * (K // 64) + pair[None, :] // 32)
            scale = _e4m3_bits_to_f32(group) * tl.load(channel + row)[:, None]
            vals = tl.join(tl.load(Table + index * 2) * scale, tl.load(Table + index * 2 + 1) * scale)
        cols = (tile % (K // 128)) * 128 + tl.arange(0, 128)
        vals = vals.reshape(16, 128).to(tl.bfloat16)
        tl.store(Out + (e * N + row[:, None]) * K + cols[None, :], vals.to(Out.dtype.element_ty))


    def unpack(pointers, experts, table, field, rows, cols, bits, dtype):
        weights = torch.empty((len(experts), rows, cols), device=pointers.device, dtype=dtype)
        _qtip_unpack[(rows * cols // 2048, len(experts))](pointers, experts, table, weights, field, rows, cols, bits)
        return weights


    class QtipPass(convrot_experts.RotatedPass):
        def __init__(self, bank, x, ids, probabilities, order, tables, bits):
            super().__init__(bank, x, ids, probabilities, order, tables)
            self.bits = bits

        def _weights(self, pointers, experts, index, rows, cols):
            return unpack(pointers, experts, self.tables[index], index * 3, rows, cols, self.bits, self.x.dtype)


    class QtipBf16Pass(QtipPass):
        def _weights(self, pointers, experts, index, rows, cols):
            return _native.expand(pointers, experts, self.tables[index], index * 3, rows, cols, self.bits)


    class QtipInt8Pass(QtipPass):
        """One channel scale per decoded row. Each rotated intermediate group has its own activation scale."""
        tile_rows = 64

        def _prepare_input(self, x):
            packed, self.scales = _native.prepare(x)
            return packed

        def _allocate_mid(self, rows, cols):
            self.mid_scales = self.x.new_empty((rows, cols // 256), dtype=torch.float32)
            return self.x.new_empty((rows, cols))

        def _weights(self, pointers, experts, index, rows, cols):
            return _native.expand(pointers, experts, self.tables[index], index * 3, rows, cols, self.bits, int8=True)

        def _gate(self, weights, args, grid, h, d, stages):
            _native.project(self.x, self.scales, weights, self.mid, self.mid_scales, grid, *args)

        def _down(self, weights, args, grid, h, d, stages):
            _native.project(self.mid, self.mid_scales, weights, self.y, None, grid, *args)

        def finish(self):
            self.scales = self.mid_scales = None
            return super().finish()
