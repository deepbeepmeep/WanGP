# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read-only row-packed experts for small, fully resident routed projections. Decode reads the selected nibbles
directly. A longer W4A8 prefill groups rows on device. No permanent dequantized weights or CPU reads of IDs."""
import os

import torch
from torch import nn
from mmgp.safetensors2 import load_metadata_state_dict
from shared.kernels import dispatch, kernel_policy, ops
from . import asym_w4a8_int8, nvfp4
from .asym_w4a8_int8 import _quantize_activation, _TRITON_AVAILABLE, tl, tl_libdevice, triton
from .int8_convrot import _rotate_activation
from .nvfp4 import _get_fp4_lut
from .routed_layout import check_order, live_order as _live_order

_DISABLED = frozenset(os.getenv("WGP_ZONOS_DISABLE", "").split(","))
_FUSE_A8 = "a8" not in _DISABLED


if _TRITON_AVAILABLE:
    from shared.kernels import routed_projections
    from shared.kernels.bf16_bits import bits_view, reads_bits, round_bf16, to_float, convert, fp64_to_bf16_bits

    _FP4_CONVERSION = tuple(map(int, triton.__version__.split(".")[:2])) >= (3, 5)

    @triton.jit
    def _unpack_fp4(data):
        # Four packed bytes per register. Keep the low and high nibbles in the original reduction order.
        pair = tl.inline_asm_elementwise(
            """{
                .reg .b8 a, b, c, d;
                mov.b32 {a, b, c, d}, $4;
                cvt.rn.f16x2.e2m1x2 $0, a;
                cvt.rn.f16x2.e2m1x2 $1, b;
                cvt.rn.f16x2.e2m1x2 $2, c;
                cvt.rn.f16x2.e2m1x2 $3, d;
            }""", constraints="=r,=r,=r,=r,r", args=[data], dtype=tl.uint32, is_pure=True, pack=4)
        lo = pair.to(tl.uint16).to(tl.float16, bitcast=True)
        hi = (pair >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        return lo.to(tl.float32), hi.to(tl.float32)

    @triton.jit
    def _quantize_rows(X, Q, Scale, K: tl.constexpr, BLOCK: tl.constexpr):
        # _quantize_activation after the rotation. Preserve both BF16 rounding points, including
        # the quotient before round-to-even. Each selected expert has its own FP32 scale.
        row = tl.program_id(0)
        col = tl.arange(0, BLOCK)
        x = to_float(tl.load(X + row * K + col, col < K, 0.))
        scale = tl.maximum(tl.max(tl.abs(x), 0) * (1. / 127.), 1.e-30)
        tl.store(Scale + row, scale)
        bits: tl.constexpr = X.dtype.element_ty == tl.int16
        v = round_bf16(tl.div_rn(x, round_bf16(scale, bits)), bits)
        quant = tl.minimum(127., tl.maximum(-128., tl_libdevice.rint(v))).to(tl.int8)
        tl.store(Q + row * K + col, quant, col < K)

    @triton.jit
    def _partial(X, XScale, W, S, Factor, Levels, source, logical, byte, mask, token, expert, K: tl.constexpr, A8: tl.constexpr, PRECISE: tl.constexpr):
        data = tl.load(W + source[:, None] * (K // 2) + byte[None, :], mask[None, :], 0)
        # Nonnegative E4M3 scales. Align the mantissa to binary16 and compensate for the bias
        # difference in FP32. This includes subnormals and needs no native FP8 instructions.
        raw = tl.load(S + source[:, None] * (K // 16) + byte[None, :] // 8, mask[None, :], 0).to(tl.int32)
        scale = (raw << 7).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.
        if Levels is None:
            low, high = _unpack_fp4(data)
        else:
            bits = data.to(tl.int32)
            low = tl.load(Levels + (bits & 15))
            high = tl.load(Levels + (bits >> 4))
        low *= scale
        high *= scale
        x0 = to_float(tl.load(X + token * K + 2 * byte, mask, 0))
        x1 = to_float(tl.load(X + token * K + 2 * byte + 1, mask, 0))
        if A8:
            low = tl.maximum(-127., tl.minimum(127., tl_libdevice.rint(low)))
            high = tl.maximum(-127., tl.minimum(127., tl_libdevice.rint(high)))
            gain = tl.load(Factor + logical) * tl.load(XScale + token)
        else:
            gain = tl.load(Factor + expert)
        if PRECISE:
            # NVFP4 has no rounded activation. Its E2M1 * E4M3 * BF16 products
            # fit FP32 exactly. Sum them and scale each bank before the one
            # BF16 rounding, including when opposite-sign banks nearly cancel.
            left = (x0[None, :] * low).to(tl.float64)
            right = (x1[None, :] * high).to(tl.float64)
            return tl.sum(left + right, 1) * gain.to(tl.float64)
        else:
            dot = tl.sum(x0[None, :] * low + x1[None, :] * high, 1)
            return dot * gain

    @triton.jit
    def _project(X, XScale, IDs, W, S, Factor, Levels, Extra, Gains, Factors, Index, Live, Offsets, Y, N: tl.constexpr, K: tl.constexpr,
                 A8: tl.constexpr, ROWS: tl.constexpr, HALF: tl.constexpr, SKIP: tl.constexpr, PRECISE: tl.constexpr):
        token = tl.program_id(1)
        expert = tl.load(IDs + token).to(tl.int32)
        slot = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        row = slot
        if Live is not None:
            row, skip = routed_projections.ordered_rows(Live, expert, row, N)
            if SKIP and skip:
                # The W4A8 codebook starts negative. Its zero-scaled row can produce -0 for a nonnegative input.
                # Preserve the sign with one reduction per tile, without reading either weight bank.
                x = to_float(tl.load(X + token * K + tl.arange(0, K)))
                zero = tl.load(Levels) * 0. if A8 else 0.
                tl.store(Y + token * N + row, convert(tl.sum(x * zero, 0), Y))
                return
        logical = expert * N + row
        source = routed_projections.source_rows(Index, Offsets, expert, slot, logical, N)
        byte = tl.arange(0, HALF)
        mask = byte < K // 2
        value = _partial(X, XScale, W, S, Factor, Levels, source, logical, byte, mask, token, expert, K, A8, PRECISE)
        if Extra is not None:
            correction = _partial(X, XScale, Extra, Gains, Factors, Levels, source, logical, byte, mask, token, expert, K, A8, PRECISE)
            value = value + correction if PRECISE else routed_projections.add_banks(value, correction)
        if PRECISE:
            tl.store(Y + token * N + row, fp64_to_bf16_bits(value))
        else:
            tl.store(Y + token * N + row, convert(value, Y))


def _row_activation(x):
    rows, k = x.shape
    if not (_FUSE_A8 and _TRITON_AVAILABLE and x.is_cuda and not torch.version.hip and x.is_contiguous()
            and x.dtype == torch.bfloat16 and rows and k <= 2048 and dispatch.device_supported(x.device, x.dtype, capability_floor=(7, 5))):
        return _quantize_activation(x)
    scale = x.new_empty(rows, dtype=torch.float32)
    q = x.new_empty(x.shape, dtype=torch.int8)
    _quantize_rows[(rows,)](bits_view(x, reads_bits(x.device)), q, scale, k, triton.next_power_of_2(k))
    return q, scale


# Row-packed files have their own format names. Resolve the qtype once at construction,
# never in a graph replay. The handler takes ownership of rows only, not the IDs or weights.
_ROW_HANDLERS = {}


def register_routed_linear(name, handler):
    """Bind a row-packed checkpoint format to its qtype handler, without retaining any weights."""
    if not callable(getattr(handler, "routed_linear", None)) or not isinstance(getattr(handler, "ROUTED_INT8_INPUT", None), bool):
        raise TypeError("A routed handler needs routed_linear(module, ids, x_list) and ROUTED_INT8_INPUT")
    if _ROW_HANDLERS.setdefault(name, handler) is not handler:
        raise ValueError(f"Routed format {name!r} is already registered")


register_routed_linear("w4a8", asym_w4a8_int8)
register_routed_linear("nvfp4", nvfp4)


def routed_linear(module, ids, x_list):
    """Project one row per expert ID. A disposable list is consumed, a tensor is borrowed."""
    if not isinstance(x_list, list):
        x_list = [x_list]
    if (len(x_list) != 1 or ids.ndim != 1 or x_list[0].shape != (len(ids), module.k)
            or ids.device != x_list[0].device or ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected one activation row per routed expert ID")
    if not len(ids):
        return x_list.pop().new_empty((0, module.n))
    return module._routed_linear(module, ids, x_list)


class RoutedRows(nn.Module):
    _lock_dtype = torch.float32

    def __init__(self, shape, fmt, correction, stored_rows=None, *, pruned=False):
        super().__init__()
        e, n, k = shape
        handler = _ROW_HANDLERS.get(fmt)
        if k % 256 or n % 16 or handler is None:
            raise ValueError(f"Unsupported expert projection {shape} ({fmt})")
        self._routed_linear = handler.routed_linear
        self.a8, self.n, self.k = handler.ROUTED_INT8_INPUT, n, k
        def weight(shape, dtype):
            return nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False)
        if pruned:
            self.live = weight((e, n // 2), torch.int16)
        else:
            self.register_buffer("live", None, persistent=False)
        self.row_offsets = weight((e + 1,), torch.int32) if pruned else None
        self.row_index = weight((e, n), torch.int32) if stored_rows is not None and not pruned else None
        rows = (e, n) if stored_rows is None else (stored_rows,)
        self.packed = weight((*rows, k // 2), torch.uint8)
        self.scales = weight((*rows, k // 16), torch.float8_e4m3fn)
        self.factor = weight((e, n) if self.a8 else (e,), torch.float32)
        if correction:
            self.extra = weight(self.packed.shape, self.packed.dtype)
            self.gains = weight(self.scales.shape, self.scales.dtype)
            self.factors = weight(self.factor.shape, self.factor.dtype)
        if self.a8:
            self.table = weight((16,), torch.float32)

    def forward(self, ids, x):
        return routed_linear(self, ids, x)

    def can_fuse(self, x):
        return (hasattr(self, "extra") and _TRITON_AVAILABLE and "correction" not in _DISABLED
                and dispatch.cuda_inference(x, capability_floor=(7, 5)) and dispatch.choose(owned_triton=True))

    def project_rows(self, ids, xq, scale, table, out, fuse):
        corrected = hasattr(self, "extra")
        args = ids.contiguous(), xq.contiguous(), scale, table
        if corrected and not fuse:
            # The correction shares the input rotation and quantization. Round only once, after accumulation.
            acc = out.new_empty(out.shape, dtype=torch.float32)
            extra = torch.empty_like(acc)
            self._run(*args, self.packed, self.scales, self.factor, acc)
            self._run(*args, self.extra, self.gains, self.factors, extra)
            return out.copy_(acc.add_(extra))
        return self._run(*args, self.packed, self.scales, self.factor, out, corrected=corrected)

    def _run(self, ids, xq, scale, table, packed, scales, factor, out, corrected=False):
        if _TRITON_AVAILABLE and dispatch.device_supported(xq.device, out.dtype, capability_floor=(7, 5)):
            bits = reads_bits(xq.device)
            precise = bits and not self.a8 and out.dtype == torch.bfloat16 and not kernel_policy.allow_approximate()
            rows = 16 if self.k <= 256 else 4
            extra = (self.extra, self.gains.view(torch.uint8), self.factors) if corrected else (None, None, None)
            order = self.live if corrected or self.row_offsets is not None else None
            _project[(self.n // rows, len(ids))](bits_view(xq, bits), scale, ids, packed, scales.view(torch.uint8), factor, table, *extra,
                                                 self.row_index, order, self.row_offsets, bits_view(out, bits), self.n, self.k, self.a8, rows,
                                                 triton.next_power_of_2(self.k // 2), "prune" not in _DISABLED and self.k == 256, precise)
            return out
        # Older devices and installations without Triton. Bound the scratch even for long prompts.
        for start in range(0, len(ids), 2):
            picked = ids[start:start + 2]
            if self.row_offsets is not None:
                # Only expand the selected experts. Never retain a full logical directory.
                order = self.live[picked]
                base = self.row_offsets[picked, None]
                width = (self.row_offsets[picked + 1, None] - base) // 2
                ranks = torch.arange(self.n // 2, device=xq.device) + base
                logical = (order & 32767).long()
                source = torch.cat([torch.zeros_like(ranks).scatter_(1, logical, side.masked_fill(order < 0, 0))
                                    for side in (ranks, ranks + width)], 1)
            else:
                source = picked if self.row_index is None else self.row_index[picked]
            w = packed[source]
            codes = torch.stack((w & 15, w >> 4), -1).reshape(len(picked), self.n, -1, 16)
            s = scales.view(torch.uint8)[source].view(torch.float8_e4m3fn).float()
            values = table[codes.long()] * s.unsqueeze(-1)
            if self.a8:
                values.round_().clamp_(-127, 127)
            dot = torch.bmm(values.flatten(-2), xq[start:start + 2].float().unsqueeze(2)).squeeze(2)
            gain = factor[picked] * scale[start:start + 2, None] if self.a8 else factor[picked, None]
            out[start:start + 2] = dot * gain
        return out


class RoutedGatedMLP(nn.Module):
    def __init__(self, source, fmt, correction, stored_rows=None, *, pruned=False):
        super().__init__()
        self.gate_up_proj = RoutedRows(source.gate_up_proj.shape, fmt, correction, stored_rows, pruned=pruned)
        self.down_proj = RoutedRows(source.down_proj.shape, fmt, correction)

    def forward(self, ids, rows):
        # A fresh SiLU result is contiguous for the down projection. Multiply into it so
        # there is no fourth plane and no strided gate view retaining the packed rows.
        inputs = [ops.swiglu([self.gate_up_proj(ids, rows)], in_place=False)]
        return self.down_proj(ids, inputs)


def configure_experts(path, layers):
    """Select packed banks before MMGP assigns weights. An ordinary file leaves every module unchanged."""
    tensors, meta = load_metadata_state_dict(str(path))
    if "expert_layout" not in meta:
        return
    indexed = meta["expert_layout"] == "gate_up_indexed_v1"
    pruned = meta["expert_layout"] == "gate_up_pruned_v1"
    if not (indexed or pruned) and meta["expert_layout"] != "gate_up_rows_v1":
        raise ValueError("Unknown packed expert layout")
    indices = list(map(int, meta["expert_layers"].split(",")))
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(layers) for i in indices) or meta.get("expert_correction", "0") not in ("0", "1"):
        raise ValueError("Invalid packed expert metadata")
    counts, live = {}, {}
    if indexed or pruned:
        # Validate all file offsets before any kernel can dereference them. Check the shared zero row before skipping it.
        from mmgp.safetensors2 import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as source:
            for index in indices:
                prefix = f"layers.{index}.feed_forward.experts.gate_up_proj."
                shape = layers[index].feed_forward.experts.gate_up_proj.shape[:2]
                count = tensors[prefix + "packed"].shape[0]
                if pruned:
                    check_order(source.get_tensor(prefix + "live"), source.get_tensor(prefix + "row_offsets"), shape, count)
                    if (meta.get("expert_correction") != "1" or
                            any(source.get_tensor(prefix + k)[0].view(torch.uint8).numpy().any() for k in ("packed", "scales", "extra", "gains"))):
                        raise ValueError(f"{path} has an invalid pruned expert zero row at layer {index}")
                    counts[index] = count
                    continue
                directory = source.get_tensor(prefix + "row_index")
                if (directory.shape != shape or directory.dtype != torch.int32 or not 1 <= count <= shape.numel() + 1
                        or directory.numpy().min() < 0 or directory.numpy().max() >= count):
                    raise ValueError(f"{path} has an invalid expert row index at layer {index}")
                counts[index] = count
                if ("prune" not in _DISABLED and shape == (64, 3072) and layers[index].feed_forward.experts.gate_up_proj.shape[-1] == 256
                        and meta.get("expert_correction") == "1"
                        and all(not source.get_tensor(prefix + k)[0].view(torch.uint8).numpy().any() for k in ("packed", "scales", "extra", "gains"))):
                    live[index] = _live_order(directory)
    for index in indices:
        layer = layers[index].feed_forward
        bank = RoutedGatedMLP(layer.experts, meta["expert_format"], meta.get("expert_correction") == "1", counts.get(index), pruned=pruned)
        if not pruned:
            bank.gate_up_proj.live = live.get(index)
        for key, parameter in bank.named_parameters():
            name = f"layers.{index}.feed_forward.experts.{key}"
            data = tensors.get(name)
            if data is None or tuple(data.shape) != parameter.shape or data.dtype != parameter.dtype:
                raise ValueError(f"Missing or incompatible expert tensor {name}")
        layer.experts = bank
