# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fitted signed H64 W4A4 and Comfy's INT4 with regular H256.

The H256 layout follows the publisher's reference at
https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/blob/main/backend/weights.py.
An optional weight_s4_scale replaces the H256 row scale with one FP16
scale per 64 input columns. The packed bytes and rotation stay unchanged.
RTX 50 uses signed A8 with a compatible WGPKernels library. Other GPUs
default to one fitted A4 term for H64 and two for H256.
WGP_W4A4_TERMS=1 or 2 forces A4 for both rotations at startup.
WGP_INT4_CONVROT_TERMS overrides that choice for H256 only.
"""
from functools import lru_cache
import json
import os

import torch
from optimum.quanto import QModuleMixin
from optimum.quanto.tensor.qtensor import QTensor
from optimum.quanto.tensor.qtype import qtype, qtypes
from torch.utils import _pytree as pytree
from tqdm import tqdm

from mmgp import offload
from mmgp.expert_compute import ExpertFormat
from shared.utils.checkpoint_quantization import format_of, gpu_arch, shard_format
from .int8_convrot import _decode_json_tensor, _rotate_activation
from . import convrot_experts

HANDLER_NAME = "w4a4_convrot"
HANDLER_PRIORITY = 3
_W4 = qtypes.setdefault(HANDLER_NAME, qtype(HANDLER_NAME, is_floating_point=False, bits=4, dtype=torch.int8, qmin=-8, qmax=7))
_SUFFIX = ".weight_s4_scale"
_CLIP = .90
# Fixed at startup. The row layout, expert workspace and captured graphs must agree.
_TERMS = os.environ.get("WGP_W4A4_TERMS")
_H64_TERMS = 2 if _TERMS == "2" else 1
_CHANNEL_TERMS = 1 if os.environ.get("WGP_INT4_CONVROT_TERMS", _TERMS) == "1" else 2
_CHANNEL_OVERRIDE = os.environ.get("WGP_INT4_CONVROT_TERMS", _TERMS)


@lru_cache(None)
def _a8_requested(device, channel):
    if (_CHANNEL_OVERRIDE if channel else _TERMS) in ("1", "2"):
        return False
    if device.type != "cuda" or not convrot_experts.TRITON_AVAILABLE or gpu_arch(device) != (12, 0):
        return False
    return "RTX 50" in torch.cuda.get_device_name(device).upper()


@lru_cache(None)
def _use_a8(device, channel):
    if not _a8_requested(device, channel):
        return False
    kernel, _ = _backend(device)
    return bool(getattr(kernel, "supports_a8", False))


def _terms(device, channel, module):
    if not channel:
        return _H64_TERMS
    terms = _channel_terms(device)
    if terms and getattr(module, "_single_term_activations", False):
        return 1
    return terms


def _layout(device, channel, k, module=None):
    # Number of rows per input, columns per packed row and storage dtype.
    if _use_a8(device, channel):
        return 1, k, torch.int8
    terms = _terms(device, channel, module)
    return terms, k // 2, torch.uint8


@lru_cache(None)
def _channel_terms(device):
    if device.type == "cuda" and not torch.version.hip and convrot_experts.TRITON_AVAILABLE:
        arch = gpu_arch(device)
        if arch and arch >= (7, 5):
            return _CHANNEL_TERMS
    return 0


def _channel_workspace(bank, topk):
    from mmgp.expert_plan import Workspace
    h, d = bank.hidden, bank.intermediate
    terms, width, _ = _layout(torch.device("cuda"), True, h, bank)
    if not terms:
        return None  # The 16-bit fallback uses MMGP's ordinary unpack estimate.
    # The rotated input and its packed replacement briefly coexist. The
    # gate/up kernel writes the intermediate directly in the packed layout.
    return Workspace(inputs=2*h, routing=24*topk, output=4*h, slots=2*h*topk,
                     packed=2*h + terms*(width + h//32), scratch=topk*terms*(d * width // h + d//32))


class Int4ChannelExperts(ExpertFormat):
    name = "int4_convrot"
    supports_activation_terms = True

    def tensors(self, experts, hidden, intermediate, gated=True, blocks=None):
        if not gated or hidden % 256 or intermediate % 256:
            return None
        fields = {}
        for name, rows, cols in (("W_gate_up", 2 * intermediate, hidden), ("W_down", hidden, intermediate)):
            fields[name] = ((experts, rows, cols // 2), torch.int8)
            fields[name + "_scale"] = ((experts, rows), torch.float32)
        return fields

    def matches(self, tensors):
        for name in ("W_gate_up", "W_down"):
            codes, scales = tensors[name], tensors[name + "_scale"]
            if (codes.dtype != torch.int8 or codes.ndim != 3 or scales.dtype != torch.float32
                    or scales.shape != codes.shape[:2] or not codes.is_contiguous() or not scales.is_contiguous()):
                return False
        return True

    def blocks(self, hidden, intermediate, tensors):
        return hidden, intermediate

    def dense_pass(self, bank, x, ids, probabilities, order):
        terms = _terms(x.device, True, bank)
        if terms:
            return ChannelPass(bank, x, ids, probabilities, order, terms)
        return Int4Pass(bank, x, ids, probabilities, order)

    dense_pass.workspace = _channel_workspace
    dense_pass.expert_chunk = convrot_experts.EXPERT_CHUNK
    dense_pass.slot_bytes = dense_pass.packed_bytes = 2
    dense_pass.buffered_pairs = True


EXPERT_FORMATS = (Int4ChannelExperts(),)


def _channel_bases(state_dict):
    # A packed signed matrix and an INT8 matrix can have identical scale keys.
    # Require the explicit per-layer declaration before interpreting nibbles.
    for key, hint in state_dict.items():
        if not key.endswith(".comfy_quant"):
            continue
        base = key.removesuffix(".comfy_quant")
        scale = state_dict.get(base + ".weight_scale")
        groups = state_dict.get(base + _SUFFIX)
        if groups is None and (scale is None or scale.ndim != 1):
            continue
        if not torch.is_tensor(hint) or hint.dtype != torch.uint8 or hint.numel() > 1024:
            continue
        spec = _decode_json_tensor(hint)
        if not isinstance(spec, dict) or spec.get("format") != "convrot_w4a4":
            continue
        data = state_dict.get(base + ".weight")
        if (not spec.get("convrot") or spec.get("convrot_groupsize") != 256 or data is None or data.dtype != torch.int8
                or data.ndim != 2 or data.size(1) % 128 or not data.is_contiguous()
                or (scale is not None and (scale.dtype != torch.float32 or scale.shape != data.shape[:1] or not scale.is_contiguous()))):
            raise ValueError(f"Invalid per-channel INT4 ConvRot tensors for {base}")
        if groups is not None and (groups.dtype != torch.float16 or not groups.is_contiguous()
                                   or groups.shape != (len(data), data.size(1) // 32)):
            raise ValueError(f"Invalid H256 INT4 ConvRot group scales for {base}")
        yield base


def _layouts(state_dict):
    # Keep one entry per projection even when both sets of scales are present.
    layouts = {key[:-len(_SUFFIX)]: False for key in state_dict if key.endswith(_SUFFIX)}
    layouts.update((base, True) for base in _channel_bases(state_dict))
    return layouts


def detect(state_dict, verboseLevel=1, metadata=None):
    names = list(_layouts(state_dict))
    return dict(matched=bool(names), kind=HANDLER_NAME if names else "none", details=dict(count=len(names), names=names[:8]))


def convert_to_quanto(state_dict, default_dtype, verboseLevel=1, detection=None, metadata=None):
    raw = (metadata or {}).get("_quantization_metadata", {})
    description = json.loads(raw) if isinstance(raw, str) else raw
    layers = description.get("layers", {}) if isinstance(description, dict) else {}
    quant = {}
    for base, channel in _layouts(state_dict).items():
        key = base + _SUFFIX
        # A caller may have renamed or split keys before dispatch.
        spec = layers.get(base)
        if not channel and spec is not None and (spec.get("format") != HANDLER_NAME or spec.get("rotation") != "signed_h64_v1"
                                 or spec.get("group_size") != 64 or spec.get("fitted") is not True):
            raise ValueError(f"W4A4 ConvRot requires fitted signed H64 weights for {base}")
        name = base + ".weight"
        data = state_dict.get(name)
        if channel:
            state_dict.pop(base + ".comfy_quant")
            if key in state_dict:
                state_dict.pop(base + ".weight_scale", None)
            else:
                key = base + ".weight_scale"
        elif (data is None or data.dtype != torch.uint8 or data.ndim != 2 or data.shape[1] % 32
                or state_dict[key].dtype != torch.float16 or state_dict[key].shape != (data.shape[0], data.shape[1] // 32)):
            raise ValueError(f"Invalid signed W4A4 ConvRot tensors for {base}")
        state_dict[name + "._data"] = state_dict.pop(name)
        state_dict[name + "._scales"] = state_dict.pop(key)
        state_dict[base + ".qweight"] = torch.empty(0, dtype=torch.uint8, device=data.device)
        for field in ("input_scale", "output_scale"):
            state_dict[base + "." + field] = torch.ones((), dtype=torch.float32, device=data.device)
        quant[base] = quant[name] = dict(weights=HANDLER_NAME, activations="none")
    return dict(state_dict=state_dict, quant_map=quant)


def split_fused_weights(state_dict, fused_split_map, quantization_map=None, allowed_bases=None, default_dtype=None, verboseLevel=1):
    state_dict, split = offload.sd_split_linear(state_dict, fused_split_map,
        split_fields={"weight._data": 0, "weight._scales": 0, "bias": 0},
        share_fields=("input_scale", "output_scale"), verboseLevel=verboseLevel,
        allowed_bases=allowed_bases, return_split_bases=True)
    for base in split:
        state_dict.pop(base + ".qweight", None)
    return state_dict, split


def apply_pre_quantization(model, state_dict, quantization_map, default_dtype=None, verboseLevel=1):
    for key in list(state_dict):
        if key.endswith(".qweight") and key[:-8] + ".weight._scales" in state_dict and state_dict[key].numel() == 0:
            state_dict.pop(key)
    return quantization_map or {}, []


def detect_quantization_label_from_filename(filename, verboseLevel=0):
    name = os.path.basename(str(filename).split("?", 1)[0]).lower()
    kind = shard_format(filename) or format_of(name)
    if kind == "int4_convrot":
        return "INT4 ConvRot"
    if kind != "w4a4":
        return ""
    return "W4A4 ConvRot" if "convrot" in name else "W4A4"


@lru_cache(None)
def _backend(device):
    if device.type == "cuda" and not torch.version.hip:
        arch = gpu_arch(device)
        if arch and arch >= (7, 5):
            try:
                from wgpkernels.int4 import ScaledInt4, Packed
                kernel = ScaledInt4()
            except (ImportError, OSError, AttributeError):
                pass
            else:
                path = "register-expanded S8" if arch[0] >= 9 else "native S4"
                if getattr(kernel, "supports_a8", False) and _a8_requested(device, False) and _a8_requested(device, True):
                    path = "W4A8"
                tqdm.write(f"W4A4 ConvRot - WGPKernels ({path})")
                return kernel, Packed
    tqdm.write("W4A4 ConvRot - Portable PyTorch Fallback")
    return None, None


def _rotation(x, inverse=False):
    v = x.float().reshape(-1, 64)
    sign = torch.arange(64, device=x.device, dtype=torch.int64)
    sign = (1 - 2 * ((-0x3E647D872589A4BD >> sign) & 1)).float() * .125
    if not inverse:
        v = v * sign
    for step in (1, 2, 4, 8, 16, 32):
        a, b = v.reshape(-1, 2, step).unbind(1)
        v = torch.stack((a+b, a-b), 1).reshape(-1, 64)
    return (v * sign if inverse else v).reshape_as(x)


def _unpack(data):
    q = torch.stack((data & 15, data >> 4), -1).reshape(len(data), -1, 64).float()
    return torch.where(q >= 8, q - 16, q)


def _pack_h64_fallback(rows, terms):
    v = _rotation(rows).view(len(rows), -1, 64)
    data, scales = [], []
    for i in range(terms):
        peak = (v.abs().amax(-1) * (_CLIP / 7) if terms == 1 else
                torch.maximum(v.amax(-1) / 7, -v.amin(-1) / 8))
        s = peak.clamp(2**-24, 65504).half()
        step = s.float().unsqueeze(-1)
        codes = (v / step).round().clamp_(-8, 7)
        if i + 1 < terms:
            v = v - codes * step
        q = codes.to(torch.uint8).view(len(rows), -1)
        data.append((q[:, ::2] & 15) | (q[:, 1::2] << 4))
        scales.append(s)
    if terms == 1:
        return data[0], scales[0]
    return torch.cat(data, 1), torch.cat(scales, 1)


def _pack_activation(rows, channel, terms):
    kernel, _ = _backend(rows.device)
    if kernel is not None and rows.numel() and rows.dtype == torch.bfloat16:
        rows = rows.contiguous()
        if rows.data_ptr() % 16:
            rows = rows.clone()
        if getattr(kernel, "supports_activation", False) and rows.numel() < 2**31:
            return kernel.pack_activation(rows, rotation=256 if channel else 64, terms=terms)
        if not channel and terms == 1:
            a = kernel.pack(rows, rotate=True, clip=_CLIP)
            return a.data, a.scales
    if channel:
        if torch.cuda.get_device_capability(rows.device) < (8, 0):
            rows = rows.half()
        return _pack_channel(_rotate_activation(rows, 256), terms)
    return _pack_h64_fallback(rows, terms)


def _pack_a8(rows, channel):
    kernel, _ = _backend(rows.device)
    m, k = rows.shape
    if 0 < rows.numel() < 2**31:
        rows = rows.contiguous()
        if rows.data_ptr() % 16:
            rows = rows.clone()
        return kernel.pack_a8(rows, rotation=256 if channel else 64)
    # Keep offsets within the CUDA packer's signed 32-bit indexing range.
    data = rows.new_empty((m, k), dtype=torch.int8)
    scales = rows.new_empty((m, k // 64), dtype=torch.float16)
    step = max(1, (32 << 20) // k)
    for start in range(0, m, step):
        part, s = _pack_a8(rows[start:start+step], channel)
        data[start:start+step].copy_(part)
        scales[start:start+step].copy_(s)
        del part, s
    return data, scales


def _prepare(x, channel=False, module=None):
    rows = x.reshape(-1, x.shape[-1]).bfloat16()
    if _use_a8(x.device, channel):
        return (*_pack_a8(rows, channel), x.dtype)
    terms = _terms(x.device, channel, module)
    if not terms:
        if rows.is_cuda and torch.cuda.get_device_capability(rows.device) < (8, 0):
            rows = rows.half()
        return _rotate_activation(rows, 256), None, x.dtype
    return (*_pack_activation(rows, channel, terms), x.dtype)


def _packed_mm(kernel, Packed, data, scales, weight, bias, dtype, out):
    m = len(data)
    n, half_k = weight.data.shape
    terms = data.shape[1] // half_k
    if out is None:
        out = data.new_empty((m, n), dtype=dtype)
    # Bound temporary projection memory. A pair of terms shares one
    # multiply, followed by a single FP32 sum and bias addition.
    step = min(16384, max(1, (32 << 20) // (terms * n)), (2**30 - 1) // (terms * half_k))
    for start in range(0, m, step):
        q = data[start:start+step].view(-1, half_k)
        a = scales[start:start+step].view(-1, half_k // 32)
        target = out[start:start+step]
        # Signed H64's single-term bias belongs to the GEMM epilogue,
        # before its BF16 rounding, including when writing to a row view.
        if terms == 1 and weight.rotate:
            target.copy_(kernel.mm(Packed(q, a, True), weight, bias))
            continue
        y = kernel.mm(Packed(q, a, weight.rotate), weight)
        if convrot_experts.TRITON_AVAILABLE and out.stride(1) == 1:
            count = y.numel() // terms
            _merge_terms[(triton.cdiv(count, 1024),)](y, bias, target, count, out.stride(0), n, terms)
        else:
            result = y.view(len(target), terms, n).sum(1, dtype=torch.float32)
            target.copy_(result if bias is None else result + bias)
        del y
    torch.autograd.graph.increment_version(out)
    return out


def _a8_rows(data, scales, w, s, bias, dtype, out):
    kernel, Packed = _backend(data.device)
    m, k = data.shape
    n = len(w)
    if not m or not n:
        return data.new_empty((m, n), dtype=dtype) if out is None else out
    if n % 8 or w.data_ptr() % 4 or w.numel() >= 2**30:
        # A partial projection can end between tensor-core tiles.
        if out is None:
            out = data.new_empty((m, n), dtype=dtype)
        if out.stride(1) != 1:
            return out.copy_(_a8_rows(data, scales, w, s, bias, dtype, None))
        _channel_linear[(triton.cdiv(n, 64), triton.cdiv(m, 32))](
            data, scales, w.view(torch.int8), s, bias, out, m, n, out.stride(0), k, 1, False)
        torch.autograd.graph.increment_version(out)
        return out
    if s.ndim == 1:
        s = s.half()[:, None].expand(n, k // 64).contiguous()
    signed_h64 = w.dtype == torch.uint8
    weight = Packed(w.view(torch.uint8), s, signed_h64)
    bias = None if bias is None else bias.bfloat16().contiguous()
    if out is None and m * n < 2**31 and data.numel() < 2**31 and m <= 65535 * 64:
        return kernel.mm(Packed(data, scales, signed_h64), weight, bias).to(dtype)
    if out is None:
        out = data.new_empty((m, n), dtype=dtype)
    step = max(1, min(16384, (32 << 20) // n, (2**31 - 1) // k))
    for first in range(0, m, step):
        x = Packed(data[first:first+step], scales[first:first+step], signed_h64)
        out[first:first+step].copy_(kernel.mm(x, weight, bias))
    return out


def _rows(prepared, weight, bias, start, stop, out=None):
    data, scales, dtype = prepared
    w, s = weight._data[start:stop], weight._scales[start:stop]
    if data.dtype == torch.int8:
        return _a8_rows(data, scales, w, s, None if bias is None else bias[start:stop], dtype, out)
    if scales is not None and w.dtype == torch.int8:
        return _channel_rows(data, scales, w, s, None if bias is None else bias[start:stop], dtype, out)
    if scales is None:
        if out is None:
            out = data.new_empty((len(data), len(w)), dtype=dtype)
        for i in range(0, len(w), 2048):
            part, scale = w[i:i+2048], s[i:i+2048]
            if scale.ndim == 1 and data.is_cuda and not torch.version.hip and convrot_experts.TRITON_AVAILABLE:
                matrix = signed_matrix(part, scale, data.dtype)
            else:
                matrix = _scaled_values(part, scale).to(data.dtype)
            b = None if bias is None else bias[start+i:start+i+len(part)].to(data.dtype)
            target = out[:, i:i+len(part)]
            if target.dtype == data.dtype and not torch.is_grad_enabled():
                if b is None:
                    torch.mm(data, matrix.T, out=target)
                else:
                    torch.addmm(b, data, matrix.T, out=target)
            else:
                target.copy_(torch.nn.functional.linear(data, matrix, b))
            del matrix
        return out
    b = None if bias is None else bias[start:stop].to(torch.bfloat16).contiguous()
    kernel, Packed = _backend(data.device)
    terms = data.shape[1] // w.shape[1]
    if kernel is not None and len(w) and (stop-start) % 8 == 0 and not (w.data_ptr() % 4) and w.numel() < 2**30:
        if terms == 1 and data.numel() < 2**30 and out is None:
            return kernel.mm(Packed(data, scales, True), Packed(w, s, True), b).to(dtype)
        return _packed_mm(kernel, Packed, data, scales, Packed(w, s, True), b, dtype, out)
    # Bound temporary storage and preserve signed, per-group activation quantization.
    if out is None:
        out = torch.empty((len(data), len(w)), device=w.device, dtype=dtype)
    for i in range(0, len(w), 512):
        weight_tile = _unpack(w[i:i+512]) * s[i:i+512].float().unsqueeze(-1)
        for j in range(0, len(data), 512):
            a = _unpack(data[j:j+512]) * scales[j:j+512].float().unsqueeze(-1)
            y = a.reshape(len(a) * terms, -1) @ weight_tile.flatten(1).T
            if terms == 2:
                y = y.bfloat16().view(len(a), terms, -1).sum(1, dtype=torch.float32)
            if b is not None:
                y += b[i:i+512]
            out[j:j+512, i:i+512] = y.bfloat16()
    return out


def _scaled_values(data, scales):
    values = _unpack(data.view(torch.uint8))
    return (values * scales.float().view(len(data), -1, 1)).flatten(1)


def _linear(x, weight, bias=None, module=None):
    if not x.numel():
        return x.new_empty((*x.shape[:-1], weight.size(0)))
    return _rows(_prepare(x, weight.h256, module), weight, bias, 0, weight.size(0)).view(*x.shape[:-1], weight.size(0))


class W4A4Weight(QTensor):
    @property
    def h256(self):
        # Comfy stores signed bytes, signed-H64 checkpoints store unsigned
        # bytes. Both layouts can carry a two-dimensional array of scales.
        return self._data.dtype == torch.int8

    def prepared_input_bytes(self, module, rows, dtype):
        if dtype not in (torch.float16, torch.bfloat16) or offload.lora_active(module):
            return None
        k = self.shape[1]
        if dtype == torch.bfloat16:
            terms, width, _ = _layout(self.device, self.h256, k, module)
            return _Rows.key(module), rows * (terms * (width + k // 32) if terms else k * 2)
        return None

    @staticmethod
    def __new__(cls, data, scales, dtype):
        return torch.Tensor._make_wrapper_subclass(cls, (len(data), data.size(1)*2),
                                                   dtype=dtype, device=data.device, requires_grad=False)

    def __init__(self, data, scales, dtype):
        super().__init__(_W4, 0)
        self._data, self._scales = data, scales

    def get_quantized_subtensors(self):
        return [("data", self._data), ("scales", self._scales)]

    def set_quantized_subtensors(self, tensors):
        fields = dict(tensors)
        self._data, self._scales = fields["data"], fields["scales"]

    def __tensor_flatten__(self):
        return ["_data", "_scales"], {"dtype": str(self.dtype)}

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        return W4A4Weight(inner_tensors["_data"], inner_tensors["_scales"], getattr(torch, metadata["dtype"].removeprefix("torch.")))

    def dequantize(self, dtype=None, device=None):
        d = device or self.device
        rotated = _scaled_values(self._data.to(d), self._scales.to(d))
        if self.h256:
            return _rotate_activation(rotated, 256).to(dtype or self.dtype)
        return _rotation(rotated, inverse=True).view(self.shape).to(dtype or self.dtype)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.nn.functional.linear and len(args) >= 2 and isinstance(args[1], cls):
            return _linear(*args, **(kwargs or {}))
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **(kwargs or {}))

    @classmethod
    def __torch_dispatch__(cls, op, types, args=(), kwargs=None):
        packet = op.overloadpacket
        kwargs = dict(kwargs or {})
        if packet in (torch.ops.aten.detach, torch.ops.aten.clone, torch.ops.aten._to_copy, torch.ops.aten.to):
            w = args[0]
            dtype = kwargs.pop("dtype", w.dtype)
            if w.device.type == "cuda" and torch.device(kwargs.get("device", w.device)).type == "cpu":
                kwargs["non_blocking"] = False
            return cls(packet(w._data, **kwargs), packet(w._scales, **kwargs), dtype)
        a, kw = pytree.tree_map_only(cls, lambda x: x.dequantize(), (args, kwargs))
        return packet(*a, **kw)


class QLinearW4A4(QModuleMixin, torch.nn.Linear):
    @classmethod
    def qcreate(cls, module, weights, activations=None, optimizer=None, device=None):
        return cls(module.in_features, module.out_features, module.bias is not None, device=device, dtype=module.weight.dtype,
                   weights=weights, activations=activations, optimizer=optimizer, quantize_input=True)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._w4a4_dtype = self.weight.dtype
        self._mm_requires_native_linear_forward = True

    def set_default_dtype(self, dtype):
        self._w4a4_dtype = dtype

    @property
    def qweight(self):
        return self.weight

    def forward(self, input):
        return _linear(input, self.weight, self.bias, self)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        data = state_dict.pop(prefix+"weight._data")
        scales = state_dict.pop(prefix+"weight._scales")
        if tuple(data.shape) != (self.out_features, self.in_features // 2):
            raise ValueError(f"Invalid W4A4 shape for {prefix}weight")
        dtype = self._w4a4_dtype or self.weight.dtype
        self.weight = torch.nn.Parameter(W4A4Weight(data, scales, dtype), requires_grad=False)
        # MMGP copies instance attributes to its routed linear when loading.
        self.supports_activation_terms = self.weight.h256
        if self.bias is not None:
            self.bias = torch.nn.Parameter(state_dict.pop(prefix+"bias").to(dtype), requires_grad=False)
        self.input_scale = state_dict.pop(prefix+"input_scale")
        self.output_scale = state_dict.pop(prefix+"output_scale")


class _Rows:
    rows_into = True

    @staticmethod
    def supports(module, x):
        # A custom prefill can call a projection before the block's normal forward hook.
        # Let its managed forward load the block before preparing shared inputs.
        weight = getattr(module, "weight", None)
        return isinstance(weight, W4A4Weight) and weight.device == x.device and x.numel() > 0

    @staticmethod
    def key(module):
        if module.weight.h256 and getattr(module, "_single_term_activations", False):
            return "int4_convrot_single"
        return "int4_convrot" if module.weight.h256 else HANDLER_NAME

    @staticmethod
    def prepare(module, x):
        return _prepare(x, module.weight.h256, module)

    @staticmethod
    def prepare_in_place(module, x):
        # Two A4 terms or one A8 term occupy half of a 16-bit input. Read each chunk
        # before reusing its storage, leaving the suffix for the output projection.
        if x.element_size() != 2 or not x.is_contiguous() or not len(x):
            return None
        step = max(128, (16 << 20) // x.shape[1] // 128 * 128)
        channel = module.weight.h256
        m, k = x.shape
        terms, width, packed_dtype = _layout(x.device, channel, k, module)
        if terms:
            storage = x.view(torch.uint8).flatten()
            used = m * terms * width
            data = storage[:used].view(packed_dtype).view(m, -1)
            scales = x.new_empty((m, terms * (k // 64)), dtype=torch.float16)
        else:
            scales = None
        for start in range(0, len(x), step):
            part, s, _ = _prepare(x[start:start+step], channel, module)
            if terms:
                scales[start:start+step].copy_(s)
            elif start == 0:
                data = x.view(part.dtype)
            data[start:start+step].copy_(part)
            del part, s
        return (data, scales, x.dtype), storage[used:] if terms else None

    @staticmethod
    def rows(module, prepared, start, stop, out=None):
        return _rows(prepared, module.weight, module.bias, start, stop, out)

    @staticmethod
    def prepare_into(module, prepared, x, start, rows):
        data, scales, dtype = _Rows.prepare(module, x)
        if prepared is None:
            prepared = (data.new_empty((rows, data.shape[1])),
                        scales.new_empty((rows, scales.shape[1])) if scales is not None else None, dtype)
        prepared[0][start:start+len(x)].copy_(data)
        if scales is not None:
            prepared[1][start:start+len(x)].copy_(scales)
        return prepared

    @staticmethod
    def prepare_into_at(module, prepared, x, counter, first, step):
        data, scales, _ = _Rows.prepare(module, x)
        offload.store_rows_at(prepared[0], data, counter, first, step)
        if scales is not None:
            offload.store_rows_at(prepared[1], scales, counter, first, step)

    @staticmethod
    def head_loop_unit(module):
        weight = module.weight
        if not weight._data.is_contiguous() or not weight._scales.is_contiguous():
            return 0
        return 128 if module.out_features % 128 == 0 else 0

    @staticmethod
    def loop_projection(module):
        from types import SimpleNamespace
        from shared.kernels.row_loop_triton import copy_rows_at
        unit = _Rows.head_loop_unit(module)
        if not unit:
            return None
        weight, key = module.weight, _Rows.key(module)

        def stage(counter, width):
            data = copy_rows_at(weight._data, counter, 0, width, width)
            s = weight._scales
            scales = copy_rows_at(s.view(len(s), -1), counter, 0, width, width).view(width, *s.shape[1:])
            part = SimpleNamespace(_data=data, _scales=scales)
            bias = None if module.bias is None else copy_rows_at(module.bias.view(-1, 1), counter, 0, width, width).view(-1)

            def project(prepared, start, stop, out=None):
                return _rows(prepared.prepared[key], part, bias, start, stop, out)

            project.rows_into = True
            return project
        stage.unit = unit
        return stage

    @staticmethod
    def slice_input(prepared, start, stop):
        return prepared[0][start:stop], None if prepared[1] is None else prepared[1][start:stop], prepared[2]


def column_input(module, rows, dtype, device, segments=None, residual=None, lora_rows=None):
    weight = getattr(module, "weight", None)
    if (not isinstance(weight, W4A4Weight) or not weight.is_cuda or device.type != "cuda" or not rows
            or torch.compiler.is_compiling() or dtype not in (torch.bfloat16, torch.float16)):
        return None
    from shared.kernels import int8_backend
    from .columns import PackedColumns
    if not int8_backend.COLUMN_INPUT:
        return None
    loras = int8_backend.column_loras(module, lora_rows)
    if loras is False:
        return None
    channel, k = weight.h256, module.in_features
    terms, width, packed_dtype = _layout(device, channel, k, module)
    if not terms:
        compute = torch.float16 if torch.cuda.get_device_capability(device) < (8, 0) else torch.bfloat16
        layout = [(rows, k, compute)]
    else:
        # Interleave terms as rows so every head range has the same column
        # offset in both terms and one GEMM can consume the whole tile.
        layout = [(rows * terms, width, packed_dtype), (rows * terms, k // 64, torch.float16)]

    def pack(x):
        data, scales, _ = _prepare(x, channel, module)
        if not terms:
            return (data,)
        return data.view(rows * terms, -1), scales.view(rows * terms, -1)

    def project(buffers, first, last, out):
        if terms:
            data, scales = (buf[first*terms:last*terms].view(last-first, -1) for buf in buffers)
            prepared = data, scales, dtype
        else:
            prepared = buffers[0][first:last], None, dtype
        return _rows(prepared, weight, module.bias, 0, module.out_features, out)

    return PackedColumns(module, rows, dtype, loras, 256 if channel else 64, layout, pack, project)


offload.register_row_projection(_Rows())


if convrot_experts.TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as tl_libdevice
    from .convrot_experts import _tile, _rotated_mid, _store

    @triton.jit
    def _single_term_scale(v):
        # A signed scale puts the larger extreme on the -8 side of [-8, 7].
        # Estimate rounding noise as s^2/12 per interior value. Balance it
        # against clipping (large - 8s)^2 and, if needed, (small - 7s)^2.
        # Both estimates reuse the two reductions needed for range packing.
        pos = tl.max(v, 1)
        neg = -tl.min(v, 1)
        large = tl.maximum(pos, neg)
        small = tl.minimum(pos, neg)
        one = large * (8. / (64. + 63. / 12.))
        both = large * (8. / (113. + 62. / 12.)) + small * (7. / (113. + 62. / 12.))
        scale = tl.clamp(tl.maximum(one, both), 5.960464477539063e-8, 65504.)
        return tl.where(pos > neg, -scale, scale).to(tl.float16)


    @triton.jit
    def _single_term_codes(v, scale):
        # Reuse one reciprocal per group. Correct its rounding error
        # before rint so exact half-integers still round to even.
        step = scale[:, None].to(tl.float32)
        inv = 1. / step
        ratio = v * inv
        ratio = tl.fma(tl.fma(-ratio, step, v), inv, ratio)
        return tl.clamp(tl_libdevice.rint(ratio), -8., 7.)


    @triton.jit
    def _fit_single_term(v, initial):
        # Try a tighter and a wider range around the estimate. For fixed
        # codes the least-squares scale is (v.q)/(q.q), and the reduction
        # in squared error is that scale times (v.q). Only the winning
        # scale and one set of nibbles leave the standalone packer.
        seed = initial.to(tl.float32)
        for i in tl.static_range(3):
            factor = 0.92 if i == 0 else (1.0 if i == 1 else 1.09)
            codes = _single_term_codes(v, tl.clamp(seed * factor, -65504., 65504.))
            cross = tl.sum(v * codes, 1)
            power = tl.maximum(1., tl.sum(codes * codes, 1))
            fit = cross / power
            gain = fit * cross
            if i == 0:
                best, score = fit, gain
            else:
                best = tl.where(gain > score, fit, best)
                score = tl.maximum(score, gain)
        magnitude = tl.clamp(tl.abs(best), 5.960464477539063e-8, 65504.)
        return tl.where(seed < 0, -magnitude, magnitude).to(tl.float16)


    @triton.jit
    def _pack_terms(x, Q, S, rows, valid, first, K: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
                    TERMS: tl.constexpr, FIT: tl.constexpr = False):
        v = x.to(tl.float32).reshape(M * (B // 64), 64)
        for i in tl.static_range(TERMS):
            if TERMS == 1:
                scale = _single_term_scale(v)
                if FIT:
                    scale = _fit_single_term(v, scale)
                q = _single_term_codes(v, scale)
            else:
                # The residual path covers both extrema at each stored scale.
                peak = tl.maximum(tl.max(v, 1) * (1. / 7.), -tl.min(v, 1) * .125)
                scale = tl.clamp(peak, 5.960464477539063e-8, 65504.).to(tl.float16)
                q = tl.clamp(tl_libdevice.rint(v / scale[:, None].to(tl.float32)), -8., 7.)
            if i + 1 < TERMS:
                v -= q * scale[:, None].to(tl.float32)
            lo, hi = tl.split(q.to(tl.int32).reshape(M, B // 2, 2))
            offset = (rows * TERMS + i) * (K // 2)
            tl.store(Q + offset[:, None] + first // 2 + tl.arange(0, B // 2)[None, :],
                     ((lo & 15) | (hi << 4)).to(tl.uint8), valid[:, None])
            group = (rows * TERMS + i) * (K // 64)
            tl.store(S + group[:, None] + first // 64 + tl.arange(0, B // 64)[None, :],
                     scale.reshape(M, B // 64), valid[:, None])


    @triton.jit(do_not_specialize=("count",))
    def _pack_channel_kernel(X, Q, S, count, K: tl.constexpr, TERMS: tl.constexpr, M: tl.constexpr, B: tl.constexpr):
        rows = tl.program_id(0) // (K // B) * M + tl.arange(0, M)
        first = tl.program_id(0) % (K // B) * B
        v = tl.load(X + rows[:, None] * K + first + tl.arange(0, B)[None, :], rows[:, None] < count, 0.)
        # Fit dense and routed inputs here. The fused SwiGLU expert kernel
        # keeps the analytic scale to avoid extra reductions per routed pair.
        _pack_terms(v, Q, S, rows, rows < count, first, K, M, B, TERMS, FIT=True)


    def _pack_channel(x, terms):
        m, k = x.shape
        data = x.new_empty((m, terms * (k // 2)), dtype=torch.uint8)
        scales = x.new_empty((m, terms * (k // 64)), dtype=torch.float16)
        if m:
            _pack_channel_kernel[(triton.cdiv(m, 8) * (k // 256),)](x.contiguous(), data, scales, m, k, terms, 8, 256)
        return data, scales


    @triton.jit
    def _read_s4(p, row, valid, k, K: tl.constexpr, M: tl.constexpr):
        idx = row[:, None] * (K // 2) + k // 2 + tl.arange(0, 32)[None, :]
        byte = tl.load(p + idx, valid[:, None], 0).to(tl.int8, bitcast=True)
        lo = (((byte & 15) ^ 8) - 8).to(tl.int8)
        return tl.join(lo, (byte >> 4).to(tl.int8)).reshape(M, 64)


    @triton.jit
    def _s4_dot(a, w, TURING: tl.constexpr):
        # Turing's Triton backend lacks an INT8 dot. A 64-wide S4 dot
        # remains exact with half operands and a float accumulator.
        if TURING:
            return tl.dot(a.to(tl.float16), tl.trans(w.to(tl.float16)), out_dtype=tl.float32)
        else:
            return tl.dot(a, tl.trans(w), out_dtype=tl.int32).to(tl.float32)


    @triton.jit
    def _channel_product(X, S, W, C, rows, mask, cols, valid, K: tl.constexpr, N: tl.constexpr,
                         GATED: tl.constexpr, M: tl.constexpr, B: tl.constexpr, TERMS: tl.constexpr, TURING: tl.constexpr,
                         GROUPED: tl.constexpr = False):
        # Dense H256 can use K64 scales. Expert banks retain one scale per output.
        acc = tl.zeros((M, B), tl.float32)
        if GATED:
            gate = tl.zeros((M, B), tl.float32)
        else:
            gate = None
        for k in range(0, K, 64):
            if GATED:
                g = _read_s4(W, cols, valid, k, K, B)
            w = _read_s4(W, cols + (N if GATED else 0), valid, k, K, B)
            if GROUPED:
                ws = tl.load(C + cols * (K // 64) + k // 64, valid, 0.).to(tl.float32)
            for term in tl.static_range(TERMS):
                row = rows * TERMS + term
                if X.dtype.element_ty == tl.int8:
                    # The CUDA packer writes odd columns first, then even.
                    offset = row[:, None] * K + k + tl.arange(0, 32)[None, :]
                    odd = tl.load(X + offset, mask[:, None], 0)
                    even = tl.load(X + offset + 32, mask[:, None], 0)
                    a = tl.join(even, odd).reshape(M, 64)
                else:
                    a = _read_s4(X, row, mask, k, K, M)
                s = tl.load(S + row * (K // 64) + k // 64, mask, 0.).to(tl.float32)
                if GATED:
                    gate += _s4_dot(a, g, TURING) * s[:, None]
                if GROUPED:
                    acc += _s4_dot(a, w, TURING) * (s[:, None] * ws[None, :])
                else:
                    acc += _s4_dot(a, w, TURING) * s[:, None]
        if GATED:
            gate *= tl.load(C + cols)[None, :]
        if not GROUPED:
            acc *= tl.load(C + cols + (N if GATED else 0), valid, 0.)[None, :]
        if GATED:
            return gate, acc
        else:
            return acc, acc


    @triton.jit(do_not_specialize=("count", "n", "stride"))
    def _channel_linear(X, S, W, C, Bias, Out, count, n, stride, K: tl.constexpr, TERMS: tl.constexpr, TURING: tl.constexpr):
        rows = tl.program_id(1) * 32 + tl.arange(0, 32)
        cols = tl.program_id(0) * 64 + tl.arange(0, 64)
        _, y = _channel_product(X, S, W, C, rows, rows < count, cols, cols < n, K, 0, False, 32, 64, TERMS, TURING,
                                GROUPED=C.dtype.element_ty == tl.float16)
        if Bias is not None:
            y += tl.load(Bias + cols, cols < n, 0.).to(tl.float32)[None, :]
        tl.store(Out + rows[:, None] * stride + cols[None, :], y, (rows[:, None] < count) & (cols[None, :] < n))


    @triton.jit(do_not_specialize=("count", "stride"))
    def _merge_terms(Y, Bias, Out, count, stride, N: tl.constexpr, TERMS: tl.constexpr):
        index = tl.program_id(0) * 1024 + tl.arange(0, 1024)
        row, col = index // N, index % N
        mask = index < count
        v = tl.load(Y + row * (N * TERMS) + col, mask, 0.).to(tl.float32)
        if TERMS == 2:
            v += tl.load(Y + row * (N * TERMS) + N + col, mask, 0.).to(tl.float32)
        if Bias is not None:
            v += tl.load(Bias + col).to(tl.float32)
        tl.store(Out + row * stride + col, v, mask)


    def _channel_rows(data, scales, w, s, bias, dtype, out):
        m, n, k = len(data), len(w), w.shape[1] * 2
        terms = data.shape[1] // (k // 2)
        if out is None:
            out = data.new_empty((m, n), dtype=dtype)
        if not m or not n:
            return out
        if out.stride(1) != 1:
            return out.copy_(_channel_rows(data, scales, w, s, bias, dtype, None))
        kernel, Packed = _backend(data.device)
        if kernel is not None and n % 8 == 0 and not (w.data_ptr() % 4) and w.numel() < 2**30:
            # H256 was already applied. Calibrated scales have the GEMM layout.
            if s.ndim == 1:
                s = s.half()[:, None].expand(n, k // 64).contiguous()
            weight = Packed(w.view(torch.uint8), s, False)
            return _packed_mm(kernel, Packed, data, scales, weight, bias, dtype, out)
        else:
            _channel_linear[(triton.cdiv(n, 64), triton.cdiv(m, 32))](
                data, scales, w, s, bias, out, m, n, out.stride(0), k, terms, torch.cuda.get_device_capability(data.device) < (8, 0))
        torch.autograd.graph.increment_version(out)
        return out

    @triton.jit
    def _signed_values(codes, scale):
        lo = ((codes & 15) ^ 8) - 8
        values = tl.join(lo, codes >> 4).reshape(16, 128)
        return (values.to(tl.float32) * scale[:, None]).to(tl.bfloat16)


    @triton.jit(do_not_specialize=("rows",))
    def _signed_matrix(Data, Scale, Out, rows, K: tl.constexpr):
        row = tl.program_id(0) // (K // 128) * 16 + tl.arange(0, 16)
        col = tl.program_id(0) % (K // 128) * 64 + tl.arange(0, 64)
        scale = tl.load(Scale + row, row < rows, 0.)
        codes = tl.load(Data + row[:, None] * (K // 2) + col[None, :], row[:, None] < rows, 0).to(tl.int32)
        values = _signed_values(codes, scale)
        k = tl.program_id(0) % (K // 128) * 128 + tl.arange(0, 128)
        tl.store(Out + row[:, None] * K + k[None, :], values.to(Out.dtype.element_ty), row[:, None] < rows)


    def signed_matrix(data, scales, dtype):
        rows, k = len(data), data.size(1) * 2
        out = data.new_empty((rows, k), dtype=dtype)
        _signed_matrix[(triton.cdiv(rows, 16) * (k // 128),)](data, scales, out, rows, k)
        return out


    @triton.jit(do_not_specialize_on_alignment=("Experts",))
    def _unpack_experts(Ptrs, Experts, Out, FIELD: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        tile, e = tl.program_id(0), tl.program_id(1)
        row = tile // (K // 128) * 16 + tl.arange(0, 16)
        col = tile % (K // 128) * 64 + tl.arange(0, 64)
        expert = tl.load(Experts + e)
        p = Ptrs + expert * 4 + FIELD
        data = tl.load(p).to(tl.pointer_type(tl.int8))
        scale = tl.load(tl.load(p + 1).to(tl.pointer_type(tl.float32)) + row)
        codes = tl.load(data + row[:, None] * (K // 2) + col[None, :]).to(tl.int32)
        values = _signed_values(codes, scale).to(Out.dtype.element_ty)
        k = tile % (K // 128) * 128 + tl.arange(0, 128)
        tl.store(Out + (e * N + row[:, None]) * K + k[None, :], values)


    def unpack_experts(pointers, experts, field, rows, cols, dtype):
        weights = torch.empty((len(experts), rows, cols), device=pointers.device, dtype=dtype)
        _unpack_experts[(rows * cols // 2048, len(experts))](pointers, experts, weights, field, rows, cols)
        return weights


    class Int4Pass(convrot_experts.RotatedPass):
        def _weights(self, pointers, experts, index, rows, cols):
            return unpack_experts(pointers, experts, index * 2, rows, cols, self.x.dtype)


    @triton.jit
    def _pack_a8_mid(mid, Y, S, rows, mask, first, N: tl.constexpr, M: tl.constexpr, B: tl.constexpr):
        # Quantize the rotated SwiGLU result before writing the expert slots.
        v = mid.to(tl.float32).reshape(M * (B // 64), 64)
        scale = tl.minimum(65504., tl.maximum(2.**-24, tl.max(tl.abs(v), 1) / 127.)).to(tl.float16)
        codes = tl.clamp(tl_libdevice.rint(v / scale[:, None].to(tl.float32)), -127., 127.).to(tl.int8)
        even, odd = tl.split(codes.reshape(M * (B // 64), 32, 2))
        j = tl.arange(0, B // 2)
        dst = rows[:, None] * N + first + ((j // 32) * 64 + j % 32)[None, :]
        tl.store(Y + dst, odd.reshape(M, B // 2), mask[:, None])
        tl.store(Y + dst + 32, even.reshape(M, B // 2), mask[:, None])
        tl.store(S + rows[:, None] * (N // 64) + first // 64 + tl.arange(0, B // 64)[None, :],
                 scale.reshape(M, B // 64), mask[:, None])


    @triton.jit(do_not_specialize=("count", "first_expert", "stop", "base"), do_not_specialize_on_alignment=("Experts",))
    def _channel_experts(X, S, Ptrs, Experts, Y, MidScales, Rows, Slots, Plan, count, first_expert, stop, base,
                         K: tl.constexpr, N: tl.constexpr, GATED: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
                         TERMS: tl.constexpr, TURING: tl.constexpr):
        tile = tl.load(Plan + first_expert) + tl.program_id(1)
        if tile >= tl.load(Plan + stop):
            return
        local, pairs, mask, cols = _tile(Plan, count, tile, first_expert, M, B)
        expert = tl.load(Experts + local)
        p = Ptrs + expert * 4 + (0 if GATED else 2)
        w = tl.load(p).to(tl.pointer_type(tl.int8))
        c = tl.load(p + 1).to(tl.pointer_type(tl.float32))
        if GATED:
            rows = tl.load(Rows + pairs, mask, 0)
        else:
            rows = pairs - base
        gate, acc = _channel_product(X, S, w, c, rows, mask, cols, cols < N, K, N, GATED, M, B, TERMS, TURING)
        if GATED:
            mid = _rotated_mid(gate, acc, M, B)
            if X.dtype.element_ty == tl.int8:
                _pack_a8_mid(mid, Y, MidScales, pairs - base, mask, tl.program_id(0) * B, N, M, B)
            else:
                _pack_terms(mid, Y, MidScales, pairs - base, mask, tl.program_id(0) * B, N, M, B, TERMS)
        else:
            _store(Y, Slots, pairs, mask, cols, base, gate, acc, False, N, M, B)


    class ChannelPass(convrot_experts.RotatedPass):
        """Read MMGP's resident or streamed packed experts directly, including partial windows."""
        def __init__(self, bank, x, ids, probabilities, order, terms):
            self.a8 = _use_a8(x.device, True)
            self.terms = 1 if self.a8 else terms
            # There is no unpack buffer limiting the group size. Keep each
            # MMGP transfer boundary, including the resident prefix, intact.
            self.expert_chunk = bank.num_experts
            super().__init__(bank, x, ids, probabilities, order)

        def _prepare_input(self, x):
            data, self.scales, _ = _prepare(x, True, self.bank)
            return data

        def _allocate_mid(self, rows, cols):
            self.mid_scales = self.x.new_empty((rows, self.terms * (cols // 64)), dtype=torch.float16)
            if self.a8:
                return self.x.new_empty((rows, cols), dtype=torch.int8)
            return self.x.new_empty((rows, self.terms * (cols // 2)), dtype=torch.uint8)

        def _weights(self, pointers, experts, index, rows, cols):
            return pointers, experts

        def _gate(self, weights, args, grid, h, d, stages):
            _channel_experts[(d // 256, grid)](self.x, self.scales, *weights, self.mid, self.mid_scales, *args,
                                               h, d, True, self.m, 256, self.terms, self.turing,
                                               num_warps=8, num_stages=1 if self.m == 16 else 2)

        def _down(self, weights, args, grid, h, d, stages):
            _channel_experts[(h // 128, grid)](self.mid, self.mid_scales, *weights, self.y, None, *args,
                                               d, h, False, self.m, 128, self.terms, self.turing, num_warps=4, num_stages=1)

        def finish(self):
            self.scales = self.mid_scales = None
            return super().finish()
