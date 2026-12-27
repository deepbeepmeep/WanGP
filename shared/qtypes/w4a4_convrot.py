# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Signed W4A4 ConvRot. The on-disk scale field identifies fitted, signed H64 weights."""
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
from shared.utils.checkpoint_quantization import format_of, gpu_arch

HANDLER_NAME = "w4a4_convrot"
HANDLER_PRIORITY = 3
_W4 = qtypes.setdefault(HANDLER_NAME, qtype(HANDLER_NAME, is_floating_point=False, bits=4, dtype=torch.int8, qmin=-8, qmax=7))
_SUFFIX = ".weight_s4_scale"
_CLIP = .90


def detect(state_dict, verboseLevel=1, metadata=None):
    names = [name[:-len(_SUFFIX)] for name in state_dict if name.endswith(_SUFFIX)]
    return dict(matched=bool(names), kind=HANDLER_NAME if names else "none", details=dict(count=len(names), names=names[:8]))


def convert_to_quanto(state_dict, default_dtype, verboseLevel=1, detection=None, metadata=None):
    raw = (metadata or {}).get("_quantization_metadata", {})
    description = json.loads(raw) if isinstance(raw, str) else raw
    layers = description.get("layers", {}) if isinstance(description, dict) else {}
    quant = {}
    for key in list(state_dict):
        if not key.endswith(_SUFFIX):
            continue
        base = key[:-len(_SUFFIX)]
        # A caller may have renamed or split keys before dispatch. The suffix is unique
        # to this layout. If a layer declaration is present, reject incompatible packing.
        spec = layers.get(base)
        if spec is not None and (spec.get("format") != HANDLER_NAME or spec.get("rotation") != "signed_h64_v1"
                                 or spec.get("group_size") != 64 or spec.get("fitted") is not True):
            raise ValueError(f"W4A4 ConvRot requires fitted signed H64 weights for {base}")
        name = base + ".weight"
        data, scales = state_dict.get(name), state_dict[key]
        if (data is None or data.dtype != torch.uint8 or data.ndim != 2 or data.shape[1] % 32
                or scales.dtype != torch.float16 or tuple(scales.shape) != (data.shape[0], data.shape[1] // 32)):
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
    if format_of(name) != "w4a4":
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


def _prepare(x):
    kernel, _ = _backend(x.device)
    rows = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
    if kernel is not None:
        if rows.data_ptr() % 16:
            rows = rows.clone()
        a = kernel.pack(rows, rotate=True, clip=_CLIP)
        return a.data, a.scales, x.dtype
    v = _rotation(rows).view(len(rows), -1, 64)
    s = (v.abs().amax(-1) * (_CLIP / 7)).clamp(2**-24, 65504).half()
    q = (v * s.float().reciprocal()[..., None]).round().clamp_(-8, 7).to(torch.uint8).view(len(rows), -1)
    return (q[:, ::2] & 15) | (q[:, 1::2] << 4), s, x.dtype


def _rows(prepared, weight, bias, start, stop):
    data, scales, dtype = prepared
    w, s = weight._data[start:stop], weight._scales[start:stop]
    b = None if bias is None else bias[start:stop].to(torch.bfloat16).contiguous()
    kernel, Packed = _backend(data.device)
    if kernel is not None and (stop-start) % 8 == 0 and not (w.data_ptr() % 4):
        return kernel.mm(Packed(data, scales, True), Packed(w, s, True), b).to(dtype)
    # Bound temporary storage and preserve signed, per-group activation quantization.
    out = torch.empty((len(data), len(w)), device=w.device, dtype=dtype)
    for i in range(0, len(w), 512):
        weight_tile = _unpack(w[i:i+512]) * s[i:i+512].float().unsqueeze(-1)
        for j in range(0, len(data), 512):
            a = _unpack(data[j:j+512]) * scales[j:j+512].float().unsqueeze(-1)
            y = a.flatten(1) @ weight_tile.flatten(1).T
            if b is not None:
                y += b[i:i+512]
            out[j:j+512, i:i+512] = y.bfloat16()
    return out


def _linear(x, weight, bias=None):
    if not x.numel():
        return x.new_empty((*x.shape[:-1], weight.size(0)))
    return _rows(_prepare(x), weight, bias, 0, weight.size(0)).view(*x.shape[:-1], weight.size(0))


class W4A4Weight(QTensor):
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
        rotated = _unpack(self._data.to(d)) * self._scales.to(d).float().unsqueeze(-1)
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
        return _linear(input, self.weight, self.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        data = state_dict.pop(prefix+"weight._data")
        scales = state_dict.pop(prefix+"weight._scales")
        if tuple(data.shape) != (self.out_features, self.in_features // 2):
            raise ValueError(f"Invalid W4A4 shape for {prefix}weight")
        dtype = self._w4a4_dtype or self.weight.dtype
        self.weight = torch.nn.Parameter(W4A4Weight(data, scales, dtype), requires_grad=False)
        if self.bias is not None:
            self.bias = torch.nn.Parameter(state_dict.pop(prefix+"bias").to(dtype), requires_grad=False)
        self.input_scale = state_dict.pop(prefix+"input_scale")
        self.output_scale = state_dict.pop(prefix+"output_scale")


class _Rows:
    @staticmethod
    def supports(module, x):
        # A custom prefill can call a projection before the block's normal forward hook.
        # Let its managed forward load the block before preparing shared inputs.
        weight = getattr(module, "weight", None)
        return isinstance(weight, W4A4Weight) and weight.device == x.device and x.numel() > 0

    @staticmethod
    def key(module):
        return HANDLER_NAME

    @staticmethod
    def prepare(module, x):
        return _prepare(x)

    @staticmethod
    def rows(module, prepared, start, stop):
        return _rows(prepared, module.weight, module.bias, start, stop)

    @staticmethod
    def slice_input(prepared, start, stop):
        return prepared[0][start:stop], prepared[1][start:stop], prepared[2]


offload.register_row_projection(_Rows())
