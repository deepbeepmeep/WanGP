# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read-only row-packed experts for small, fully resident routed projections. A row is selected by its token's expert ID.
The decode kernel consumes the selected nibbles directly. No permanent dequantized weights or CPU reads of the IDs."""
import torch
from torch import nn
from mmgp.safetensors2 import load_metadata_state_dict
from .asym_w4a8_int8 import _quantize_activation, _TRITON_AVAILABLE, tl, tl_libdevice, triton
from .int8_convrot import _rotate_activation
from .nvfp4 import _get_fp4_lut


if _TRITON_AVAILABLE:
    @triton.jit
    def _project(X, XScale, IDs, W, S, Factor, Levels, Y, N: tl.constexpr, K: tl.constexpr, A8: tl.constexpr,
                 ROWS: tl.constexpr, HALF: tl.constexpr):
        token = tl.program_id(1)
        expert = tl.load(IDs + token).to(tl.int32)
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        source = expert * N + row
        byte = tl.arange(0, HALF)
        mask = byte < K // 2
        data = tl.load(W + source[:, None] * (K // 2) + byte[None, :], mask[None, :], 0).to(tl.int32)
        # Nonnegative E4M3 scales. Align the mantissa to binary16 and compensate for the bias
        # difference in FP32. This includes subnormals and needs no native FP8 instructions.
        raw = tl.load(S + source[:, None] * (K // 16) + byte[None, :] // 8, mask[None, :], 0).to(tl.int32)
        scale = (raw << 7).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.
        low = tl.load(Levels + (data & 15)) * scale
        high = tl.load(Levels + (data >> 4)) * scale
        x0 = tl.load(X + token * K + 2 * byte, mask, 0).to(tl.float32)
        x1 = tl.load(X + token * K + 2 * byte + 1, mask, 0).to(tl.float32)
        if A8:
            low = tl.maximum(-127., tl.minimum(127., tl_libdevice.rint(low)))
            high = tl.maximum(-127., tl.minimum(127., tl_libdevice.rint(high)))
            gain = tl.load(Factor + source) * tl.load(XScale + token)
        else:
            gain = tl.load(Factor + expert)
        dot = tl.sum(x0[None, :] * low + x1[None, :] * high, 1)
        tl.store(Y + token * N + row, dot * gain)


class RoutedRows(nn.Module):
    _lock_dtype = torch.float32

    def __init__(self, shape, fmt, correction):
        super().__init__()
        e, n, k = shape
        if k % 256 or n % 16 or fmt not in ("nvfp4", "w4a8"):
            raise ValueError(f"Unsupported expert projection {shape} ({fmt})")
        self.a8, self.n, self.k = fmt == "w4a8", n, k
        def weight(shape, dtype):
            return nn.Parameter(torch.empty(shape, dtype=dtype, device="meta"), requires_grad=False)
        self.packed = weight((e, n, k // 2), torch.uint8)
        self.scales = weight((e, n, k // 16), torch.float8_e4m3fn)
        self.factor = weight((e, n) if self.a8 else (e,), torch.float32)
        if correction:
            self.extra = weight(self.packed.shape, self.packed.dtype)
            self.gains = weight(self.scales.shape, self.scales.dtype)
            self.factors = weight(self.factor.shape, self.factor.dtype)
        if self.a8:
            self.table = weight((16,), torch.float32)

    def forward(self, ids, x):
        if self.a8:
            xq, scale = _quantize_activation(_rotate_activation(x, 256))
            table = self.table
        else:
            xq, scale = x.contiguous(), None
            table = _get_fp4_lut(x.device, torch.float32)
        args = ids.contiguous(), xq.contiguous(), scale, table
        out = x.new_empty(len(ids), self.n)
        if hasattr(self, "extra"):
            # The correction shares the input rotation and quantization. Round only once, after accumulation.
            acc = out.new_empty(out.shape, dtype=torch.float32)
            extra = torch.empty_like(acc)
            self._run(*args, self.packed, self.scales, self.factor, acc)
            self._run(*args, self.extra, self.gains, self.factors, extra)
            return out.copy_(acc.add_(extra))
        return self._run(*args, self.packed, self.scales, self.factor, out)

    def _run(self, ids, xq, scale, table, packed, scales, factor, out):
        if _TRITON_AVAILABLE and xq.is_cuda and torch.cuda.get_device_capability(xq.device) >= (8, 0):
            rows = 16 if self.k <= 256 else 4
            _project[(self.n // rows, len(ids))](xq, scale, ids, packed, scales.view(torch.uint8), factor, table, out,
                                                 self.n, self.k, self.a8, rows, triton.next_power_of_2(self.k // 2))
            return out
        # Older devices and installations without Triton. Bound the scratch even for long prompts.
        for start in range(0, len(ids), 2):
            picked = ids[start:start + 2]
            w = packed[picked]
            codes = torch.stack((w & 15, w >> 4), -1).reshape(len(picked), self.n, -1, 16)
            s = scales.view(torch.uint8)[picked].view(torch.float8_e4m3fn).float()
            values = table[codes.long()] * s.unsqueeze(-1)
            if self.a8:
                values.round_().clamp_(-127, 127)
            dot = torch.bmm(values.flatten(-2), xq[start:start + 2].float().unsqueeze(2)).squeeze(2)
            gain = factor[picked] * scale[start:start + 2, None] if self.a8 else factor[picked, None]
            out[start:start + 2] = dot * gain
        return out


class RoutedGatedMLP(nn.Module):
    def __init__(self, source, fmt, correction):
        super().__init__()
        self.gate_up_proj = RoutedRows(source.gate_up_proj.shape, fmt, correction)
        self.down_proj = RoutedRows(source.down_proj.shape, fmt, correction)

    def forward(self, ids, rows):
        gate, up = self.gate_up_proj(ids, rows).chunk(2, dim=-1)
        return self.down_proj(ids, torch.nn.functional.silu(gate) * up)


def configure_experts(path, layers):
    """Select packed banks before MMGP assigns weights. An ordinary file leaves every module unchanged."""
    tensors, meta = load_metadata_state_dict(str(path))
    if "expert_layout" not in meta:
        return
    if meta["expert_layout"] != "gate_up_rows_v1":
        raise ValueError("Unknown packed expert layout")
    indices = list(map(int, meta["expert_layers"].split(",")))
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(layers) for i in indices) or meta.get("expert_correction", "0") not in ("0", "1"):
        raise ValueError("Invalid packed expert metadata")
    for index in indices:
        layer = layers[index].feed_forward
        bank = RoutedGatedMLP(layer.experts, meta["expert_format"], meta.get("expert_correction") == "1")
        for key, parameter in bank.named_parameters():
            name = f"layers.{index}.feed_forward.experts.{key}"
            data = tensors.get(name)
            if data is None or tuple(data.shape) != parameter.shape or data.dtype != parameter.dtype:
                raise ValueError(f"Missing or incompatible expert tensor {name}")
        layer.experts = bank
