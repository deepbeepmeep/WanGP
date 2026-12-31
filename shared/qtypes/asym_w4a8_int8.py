# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import ast
import json
import os

import torch
from optimum.quanto import QModuleMixin
from tqdm import tqdm
from optimum.quanto.tensor.qtensor import QTensor
from optimum.quanto.tensor.qtype import qtype as _quanto_qtype, qtypes as _quanto_qtypes
from torch.utils import _pytree as pytree
from shared.utils.checkpoint_quantization import format_of

from .int8_convrot import _rotate_activation
from . import convrot_experts, qtip


def _expert_workspace(bank, topk):
    from mmgp.expert_plan import Workspace
    h, d = bank.hidden, bank.intermediate
    chunk = min(convrot_experts.EXPERT_CHUNK, bank.num_experts)
    # INT8 weights plus FP32 channel scales. Keep rotated BF16 and quantized
    # INT8 intermediates only for the row window currently being evaluated.
    return Workspace(inputs=2*h, routing=24*topk, output=4*h, packed=h+4, slots=2*h*topk,
                     unpack=chunk*(3*h*d + 4*(2*d+h)), scratch=topk*(3*d+4))


class W4A8Experts(convrot_experts.RotatedExperts):
    """Two low-first codebook indices per byte. Share each table across the entire bank."""
    name = "w4a8_convrot"
    group_size = 16
    group_bytes = 8
    packed_dtype = torch.int8
    table_names = ("W_gate_up_codebook", "W_down_codebook")

    def dense_pass(self, bank, x, ids, probabilities, order):
        return W4A8Pass(bank, x, ids, probabilities, order, self.tables(bank))

    dense_pass.workspace = _expert_workspace
    dense_pass.expert_chunk = convrot_experts.EXPERT_CHUNK
    dense_pass.slot_bytes = 2


EXPERT_FORMATS = (*qtip.EXPERT_FORMATS, W4A8Experts())


HANDLER_NAME = "asym_w4a8_int8"
HANDLER_PRIORITY = 4

_QTYPE_NAME = "asym_w4a8_int8"
if _QTYPE_NAME not in _quanto_qtypes:
    _quanto_qtypes[_QTYPE_NAME] = _quanto_qtype(_QTYPE_NAME, is_floating_point=False, bits=4, dtype=torch.int8, qmin=0, qmax=15)
_W4A8_QTYPE = _quanto_qtypes[_QTYPE_NAME]

_FORMATS = {"asym_w4a8_int8", "w4a8_int8"}
_FUSED_SPLIT_MARKER_SUFFIX = ".qweight"
_KERNEL_LOGGED = False
_FALLBACK_LOGGED = False

try:
    from torch._subclasses.fake_tensor import is_fake as _torch_is_fake_tensor
except Exception:  # pragma: no cover
    _torch_is_fake_tensor = None

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as tl_libdevice

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    tl_libdevice = None
    _TRITON_AVAILABLE = False


def _is_fake_tensor(tensor):
    return bool(torch.is_tensor(tensor) and _torch_is_fake_tensor is not None and _torch_is_fake_tensor(tensor))


def _decode_metadata(metadata):
    if not isinstance(metadata, dict):
        return {}
    value = metadata.get("_quantization_metadata", {})
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value.get("layers", {}) if isinstance(value, dict) else {}


def _find_layer_config(layers, base):
    config = layers.get(base)
    if config is not None:
        return config
    return next((value for name, value in layers.items() if base.endswith(name) or name.endswith(base)), {})


def _is_tensor_like(value):
    return value is not None and hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "ndim")


def _collect_specs(state_dict, metadata=None):
    layers = _decode_metadata(metadata)
    specs = []
    for key, s_rel in state_dict.items():
        if not key.endswith(".weight_s_rel") or not _is_tensor_like(s_rel) or s_rel.ndim != 2:
            continue
        base = key.removesuffix(".weight_s_rel")
        weight = state_dict.get(base + ".weight")
        s_channel = state_dict.get(base + ".weight_s_channel")
        codebook = state_dict.get(base + ".weight_codebook")
        correction = state_dict.get(base + ".weight_correction")
        if not _is_tensor_like(weight) or weight.dtype != torch.int8 or weight.ndim != 2:
            continue
        if not _is_tensor_like(s_channel) or s_channel.numel() != weight.shape[0]:
            continue
        if codebook is not None and (not _is_tensor_like(codebook) or codebook.numel() != 16):
            continue
        logical_k = weight.shape[1] * 2
        if s_rel.shape[0] != weight.shape[0] or s_rel.shape[1] == 0 or logical_k % s_rel.shape[1] != 0:
            continue
        inferred_group_size = logical_k // s_rel.shape[1]
        config = _find_layer_config(layers, base)
        quant_format = config.get("format", HANDLER_NAME) if isinstance(config, dict) else HANDLER_NAME
        if quant_format not in _FORMATS:
            continue
        group_size = int(config.get("group_size", inferred_group_size))
        convrot_group_size = int(config.get("convrot_groupsize", 256))
        if group_size != inferred_group_size:
            raise ValueError(f"W4A8 group size mismatch for '{base}': metadata={group_size}, tensors={inferred_group_size}")
        if logical_k % group_size != 0 or logical_k % convrot_group_size != 0:  # K counts two 4-bit weights per byte
            raise ValueError(f"Unsupported quantized checkpoint: '{base}' is not in WanGP's asymmetric W4A8 layout (read as 4-bit weights: K={logical_k}, "
                             f"group={group_size}, ConvRot={convrot_group_size}). Other formats, such as W6A8, are not supported.")
        if correction is not None and tuple(correction.shape) != (logical_k // group_size, weight.shape[0]):
            raise ValueError(f"Invalid W4A8 correction shape for '{base}': {tuple(correction.shape)}")
        specs.append({"name": base, "weight": weight, "s_rel": s_rel, "s_channel": s_channel, "codebook": codebook,
                      "correction": correction, "group_size": group_size, "convrot_group_size": convrot_group_size})
    return specs


def detect(state_dict, verboseLevel=1, metadata=None):
    specs = _collect_specs(state_dict, metadata)
    return {"matched": bool(specs), "kind": HANDLER_NAME if specs else "none",
            "details": {"count": len(specs), "names": [spec["name"] for spec in specs[:8]]}}


def _apply_calibrated_scales(state_dict, spec):
    """Replace both scale levels before fused projections are split. Keep the original packed codes and codebook."""
    weight = spec["name"] + ".weight"
    rel_key, channel_key = weight + "_w4a8_s_rel", weight + "_w4a8_s_channel"
    if rel_key not in state_dict and channel_key not in state_dict:
        return
    rel, channel = state_dict.get(rel_key), state_dict.get(channel_key)
    if (not _is_tensor_like(rel) or not _is_tensor_like(channel)
            or rel.dtype != torch.float8_e4m3fn or rel.shape != spec["s_rel"].shape or not rel.is_contiguous()
            or channel.dtype != torch.float32 or channel.shape != spec["s_channel"].shape or not channel.is_contiguous()):
        raise ValueError(f"Invalid calibrated W4A8 scales for {spec['name']}")
    state_dict[weight + "_s_rel"] = state_dict.pop(rel_key)
    state_dict[weight + "_s_channel"] = state_dict.pop(channel_key)


def convert_to_quanto(state_dict, default_dtype, verboseLevel=1, detection=None, metadata=None):
    if detection is not None and not detection.get("matched", False):
        return {"state_dict": state_dict, "quant_map": {}}
    specs = _collect_specs(state_dict, metadata)
    quant_map = {}
    for spec in specs:
        base = spec["name"]
        _apply_calibrated_scales(state_dict, spec)
        state_dict.pop(base + ".comfy_quant", None)
        state_dict[base + ".weight._data"] = state_dict.pop(base + ".weight")
        s_rel = state_dict.pop(base + ".weight_s_rel")  # relative group scales are E4M3: some exporters store their bytes as U8, which a numeric cast reads as 0-255
        state_dict[base + ".weight._s_rel"] = s_rel.view(torch.float8_e4m3fn) if s_rel.dtype == torch.uint8 else s_rel
        state_dict[base + ".weight._s_channel"] = state_dict.pop(base + ".weight_s_channel")
        if spec["codebook"] is not None:
            state_dict[base + ".weight._codebook"] = state_dict.pop(base + ".weight_codebook")
        if spec["correction"] is not None:
            state_dict[base + ".weight._correction"] = state_dict.pop(base + ".weight_correction")
        device = spec["weight"].device
        state_dict[base + ".weight._group_size"] = torch.tensor(spec["group_size"], dtype=torch.int32, device=device)
        state_dict[base + ".weight._convrot_group_size"] = torch.tensor(spec["convrot_group_size"], dtype=torch.int32, device=device)
        state_dict[base + _FUSED_SPLIT_MARKER_SUFFIX] = torch.empty(0, dtype=torch.uint8, device=device)
        state_dict[base + ".input_scale"] = torch.ones((), dtype=torch.float32, device=device)
        state_dict[base + ".output_scale"] = torch.ones((), dtype=torch.float32, device=device)
        qconfig = {"weights": _QTYPE_NAME, "activations": "none"}
        quant_map[base] = qconfig
        quant_map[base + ".weight"] = qconfig
    return {"state_dict": state_dict, "quant_map": quant_map}


def split_fused_weights(state_dict, fused_split_map, quantization_map=None, allowed_bases=None, default_dtype=None, verboseLevel=1):
    from mmgp import offload

    state_dict, split_bases = offload.sd_split_linear(
        state_dict,
        fused_split_map,
        split_fields={"weight._data": 0, "weight._s_rel": 0, "weight._s_channel": 0, "weight._correction": 1, "bias": 0},
        share_fields=("weight._codebook", "weight._group_size", "weight._convrot_group_size", "input_scale", "output_scale"),
        verboseLevel=verboseLevel,
        allowed_bases=allowed_bases,
        return_split_bases=True,
    )
    for base in split_bases:
        state_dict.pop(base + _FUSED_SPLIT_MARKER_SUFFIX, None)
    return state_dict, split_bases


def apply_pre_quantization(model, state_dict, quantization_map, default_dtype=None, verboseLevel=1):
    qtip.bind_codebooks(model, state_dict)
    convrot_experts.bind_codebooks(model, state_dict, W4A8Experts.table_names, (16,))
    for key in [key for key, value in state_dict.items() if key.endswith(_FUSED_SPLIT_MARKER_SUFFIX) and torch.is_tensor(value) and value.numel() == 0]:
        state_dict.pop(key)
    return quantization_map or {}, []


def detect_quantization_label_from_filename(filename, verboseLevel=0):
    name = os.path.basename(str(filename)).lower() if filename else ""
    return qtip.checkpoint_label(name) or ("W4A8 INT8 ConvRot" if format_of(str(filename)) == "w4a8" else "")


if _TRITON_AVAILABLE:

    from shared.kernels.bf16_bits import bits_view, reads_bits, round_bf16, to_float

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
    def _decode_w4a8_kernel(qdata, s_rel, codebook, output, rows, k_half, group_size: tl.constexpr,
                            stride_qn, stride_qk, stride_sn, stride_sg, stride_on, stride_ok,
                            has_codebook: tl.constexpr, block_n: tl.constexpr, block_kh: tl.constexpr):
        row_offsets = tl.program_id(0) * block_n + tl.arange(0, block_n)
        byte_offsets = tl.program_id(1) * block_kh + tl.arange(0, block_kh)
        mask = (row_offsets[:, None] < rows) & (byte_offsets[None, :] < k_half)
        packed = tl.load(qdata + row_offsets[:, None] * stride_qn + byte_offsets[None, :] * stride_qk, mask=mask, other=0).to(tl.int32) & 0xFF
        low = packed & 0xF
        high = (packed >> 4) & 0xF
        groups = (2 * byte_offsets) // group_size
        scale = tl.load(s_rel + row_offsets[:, None] * stride_sn + groups[None, :] * stride_sg, mask=mask, other=0.0).to(tl.float32)
        if has_codebook:
            low_value = tl.load(codebook + low).to(tl.float32)
            high_value = tl.load(codebook + high).to(tl.float32)
        else:
            low_value = (low - 8).to(tl.float32)
            high_value = (high - 8).to(tl.float32)
        low_value = tl.maximum(tl.minimum(tl_libdevice.rint(low_value * scale), 127.0), -127.0).to(tl.int8)
        high_value = tl.maximum(tl.minimum(tl_libdevice.rint(high_value * scale), 127.0), -127.0).to(tl.int8)
        tl.store(output + row_offsets[:, None] * stride_on + (2 * byte_offsets)[None, :] * stride_ok, low_value, mask=mask)
        tl.store(output + row_offsets[:, None] * stride_on + (2 * byte_offsets + 1)[None, :] * stride_ok, high_value, mask=mask)


def _decode_w4a8_triton(qdata, s_rel, codebook, group_size, output):
    rows, k_half = qdata.shape
    grid = (triton.cdiv(rows, 16), triton.cdiv(k_half, 128))
    # Older Triton versions cannot load E4M3 FP8 tensors on Ampere GPUs.
    s_rel = s_rel.float()
    codebook_arg = codebook.float() if codebook is not None else torch.empty(1, dtype=torch.float32, device=qdata.device)
    _decode_w4a8_kernel[grid](qdata, s_rel, codebook_arg, output, rows, k_half, group_size,
                              qdata.stride(0), qdata.stride(1), s_rel.stride(0), s_rel.stride(1), output.stride(0), output.stride(1),
                              has_codebook=codebook is not None, block_n=16, block_kh=128, num_warps=4)
    return output


def _decode_w4a8_torch(qdata, s_rel, codebook, group_size, output=None):
    rows, k_half = qdata.shape
    output = torch.empty((rows, k_half * 2), dtype=torch.int8, device=qdata.device) if output is None else output
    row_block = max(1, 2 * 1024 * 1024 // (k_half * 2))
    for start in range(0, rows, row_block):
        end = min(start + row_block, rows)
        packed = qdata[start:end].to(torch.uint8)
        indices = torch.empty((end - start, k_half * 2), dtype=torch.uint8, device=qdata.device)
        indices[:, 0::2] = packed & 0xF
        indices[:, 1::2] = packed >> 4
        if codebook is None:
            values = indices.to(torch.float32).sub_(8)
        else:
            values = codebook.to(device=qdata.device, dtype=torch.float32)[indices.to(torch.long)]
        values = values.view(end - start, -1, group_size)
        values.mul_(s_rel[start:end].to(torch.float32).unsqueeze(-1)).round_().clamp_(-127, 127)
        output[start:end].copy_(values.view(end - start, -1))
    return output


def _quantize_activation(input_2d):
    scale = input_2d.abs().amax(dim=-1, keepdim=True).float().div_(127).clamp_(min=1e-30)
    quantized = input_2d.div(scale.to(input_2d.dtype)).round_().clamp_(-128, 127).to(torch.int8)
    return quantized, scale.reshape(-1)


def _row_activation(x, fuse=True):
    from shared.kernels import dispatch
    rows, k = x.shape
    if not (fuse and _TRITON_AVAILABLE and x.is_cuda and not torch.version.hip and x.is_contiguous()
            and x.dtype == torch.bfloat16 and rows and k <= 8192 and dispatch.device_supported(x.device, x.dtype, capability_floor=(7, 5))):
        return _quantize_activation(x)
    scale = x.new_empty(rows, dtype=torch.float32)
    q = x.new_empty(x.shape, dtype=torch.int8)
    _quantize_rows[(rows,)](bits_view(x, reads_bits(x.device)), q, scale, k, triton.next_power_of_2(k))
    return q, scale


ROUTED_INT8_INPUT = True


def routed_linear(module, ids, x_list):
    """Row-packed experts. Share a single rotation and INT8 activation across both banks."""
    from . import routed_rows as rr
    x = x_list.pop()
    fuse = module.can_fuse(x)
    out = x.new_empty(len(ids), module.n)
    rotated = _rotate_activation(x, 256)
    del x
    xq, scale = _row_activation(rotated, "a8" not in rr._DISABLED)
    del rotated
    if (fuse and "grouped" not in rr._DISABLED and 16 <= len(ids) <= 8192
            and (module.n, module.k) in ((3072, 256), (256, 1536)) and module.factor.shape[0] == 64):
        return rr.routed_projections.int8_project(
            ids.contiguous(), xq, scale, module.packed, module.scales, module.factor, module.extra, module.gains,
            module.factors, module.table, module.row_index, out, module.live, module.row_offsets, "prune" not in rr._DISABLED)
    return module.project_rows(ids, xq, scale, module.table, out, fuse)


def _workspace_rows(k, n):
    workspace_mb = max(1, int(os.environ.get("WAN2GP_W4A8_WORKSPACE_MB", "64")))
    max_rows = max(256, int(os.environ.get("WAN2GP_W4A8_WORKSPACE_ROWS", "2048")))
    rows = max(256, workspace_mb * 1024 * 1024 // k)
    rows = max(256, rows // 256 * 256)
    return min(n, rows, max_rows)


def _kernel_backend(device):
    if not _TRITON_AVAILABLE or device.type != "cuda" or torch.version.cuda is None:
        return None
    from shared.kernels import quanto_int8_triton

    with torch.cuda.device(device):
        return quanto_int8_triton if quanto_int8_triton.is_available(device) else None


def _note_kernel(chunk_rows):
    global _KERNEL_LOGGED
    if not _KERNEL_LOGGED:
        tqdm.write(f"W4A8 INT8: using chunked Triton decode + INT8 GEMM (workspace rows: {chunk_rows}).")
        _KERNEL_LOGGED = True


def _note_fallback(device):
    global _FALLBACK_LOGGED
    if not _FALLBACK_LOGGED:
        tqdm.write(f"W4A8 INT8: Triton INT8 kernels are incompatible with {device}; using the portable chunked fallback.")
        _FALLBACK_LOGGED = True


def _portable_int_mm(a_int8, b_int8):
    # cuBLASLt INT8 GEMMs need more than 16 rows, rows of both operands aligned to 16 bytes and the weight read column-major
    rows, k = a_int8.shape
    if a_int8.device.type == "cpu" or (a_int8.device.type == "cuda" and rows > 16 and k % 16 == 0 and b_int8.shape[0] % 16 == 0):
        return torch._int_mm(a_int8, b_int8.t())
    return torch.nn.functional.linear(a_int8.to(torch.float32), b_int8.to(torch.float32))


def _prepare_w4a8_input(input, weight):
    """Rotate and quantize bounded token tiles; retain only the prepared INT8 input shared by projections."""
    input = input.reshape(-1, input.shape[-1])
    rows, k = input.shape
    activation = torch.empty((rows, k), dtype=torch.int8, device=input.device)
    activation_scale = torch.empty(rows, dtype=torch.float32, device=input.device)
    correction_input = input.new_empty((rows, k // weight._group_size)) if weight._correction is not None else None
    tile_rows = max(1, (1 << 24) // k)
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        rotated = _rotate_activation(input[start:end], weight._convrot_group_size)
        quantized, scale = _quantize_activation(rotated)
        activation[start:end].copy_(quantized)
        activation_scale[start:end].copy_(scale)
        if correction_input is not None:
            correction = quantized.view(end - start, -1, weight._group_size).sum(-1, dtype=torch.int32).to(input.dtype)
            correction.mul_(scale.to(input.dtype).unsqueeze(1))
            correction_input[start:end].copy_(correction)
            del correction
        del rotated, quantized, scale
    return activation, activation_scale, correction_input, input.dtype


def _w4a8_rows(prepared, weight, bias, first, last, out=None):
    activation, activation_scale, correction_input, dtype = prepared
    rows, k = activation.shape
    chunk_rows = _workspace_rows(k, last - first)
    output = torch.empty((rows, last - first), dtype=dtype, device=activation.device) if out is None else out
    backend = _kernel_backend(activation.device)
    if backend is not None:
        _note_kernel(chunk_rows)
        workspace = torch.empty((chunk_rows, k), dtype=torch.int8, device=activation.device)
    else:
        _note_fallback(activation.device)
        workspace = None

    for start in range(first, last, chunk_rows):
        end = min(start + chunk_rows, last)
        tile = output[:, start - first:end - first]
        qdata = weight._data[start:end]
        s_rel = weight._s_rel[start:end]
        if backend is not None:
            decoded = _decode_w4a8_triton(qdata, s_rel, weight._codebook, weight._group_size, workspace[:end - start])
            backend.scaled_int8_mm(activation, decoded, activation_scale, weight._s_channel[start:end], out_dtype=dtype, out=tile)
        else:
            decoded = _decode_w4a8_torch(qdata, s_rel, weight._codebook, weight._group_size)
            accum = _portable_int_mm(activation, decoded)
            tile.copy_((accum.float() * activation_scale.float().unsqueeze(1) * weight._s_channel[start:end].float().unsqueeze(0)).to(dtype))
        if correction_input is not None:
            tile.addmm_(correction_input, weight._correction[:, start:end].to(dtype))
        if bias is not None:
            tile.add_(bias[start:end].to(device=activation.device, dtype=dtype))
    return output


def w4_kernels():
    """Whether the configured WGPKernels backend accepts packed codebook weights."""
    from shared.kernels import int8_backend
    return int8_backend._backend == "wgpkernels" and getattr(int8_backend._wgp, "w4_supported", lambda: False)()


def _wgp_layout(weight):
    return (w4_kernels() and weight._group_size == 16 and weight._correction is None and not weight.shape[1] % 64
            and weight._convrot_group_size in (16, 64, 256) and weight._s_channel.dtype == torch.float32)


def _wgp_w4(weight, x):
    """The WGPKernels form of a W4A8 weight for input x (WGPKernels decodes exact INT8 values, with the
    activations of WanGP's INT8 ConvRot layers: rotated, INT8 by blocks of 128), or None: another INT8 backend, a library without W4
    weights, groups other than 16, offsets (correction), a K or a rotation its kernels do not take, or an input they do not take."""
    from shared.kernels import int8_backend
    if not _wgp_layout(weight) or not int8_backend._wgp_supports(x, weight):
        return None
    return int8_backend._wgp.W4Weight(weight._data, weight._s_rel, weight._codebook)


def _column_operands(weight):
    from shared.kernels import int8_backend
    return int8_backend._wgp.W4Weight(weight._data, weight._s_rel, weight._codebook), weight._s_channel


def column_input(module, rows, dtype, device, segments=None, residual=None, lora_rows=None):
    """Keep the WGPKernels block activation once, including across irregular head boundaries."""
    weight = getattr(module, "weight", None)
    if not isinstance(weight, AsymW4A8Int8WeightTensor):
        return None
    from shared.kernels import int8_backend
    if (not int8_backend.COLUMN_INPUT or torch.compiler.is_compiling() or not weight._data.is_cuda
            or device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16)
            or weight._correction is not None or getattr(module, "activation_qtype", None) is not None):
        return None
    group = weight._convrot_group_size
    if not rows or module.in_features % max(128, group) or not weight._data.is_contiguous():
        return None
    loras = int8_backend.column_loras(module, lora_rows)
    if loras is False:
        return None
    if _wgp_layout(weight):
        if rows > int8_backend._wgp.DECIDE_MAX_ROWS:
            return int8_backend.ColumnInput(module, rows, dtype, segments, loras, False, group=group,
                                            operands=_column_operands, separate_parts=True)
        return None
    # The portable path takes a scale over the WHOLE row. Rotate arriving
    # columns once, then quantize complete rows in bounded projection chunks.
    from .columns import PackedColumns

    def pack(x):
        return (_rotate_activation(x, group),)

    def project(buffers, first, last, out):
        q, scales = _row_activation(buffers[0][first:last])
        return _w4a8_rows((q, scales, None, dtype), weight, module.bias, 0, module.out_features, out)

    columns = PackedColumns(module, rows, dtype, loras, group, [(rows, module.in_features, dtype)], pack, project)
    # Keep the transient INT8 rows below 32 MiB while projecting into the
    # output. Reusing the QKV spare keeps its backing allocation alive.
    columns.projection_rows = min(columns.projection_rows, max(128, (32 << 20) // module.in_features // 128 * 128))
    return columns


def _w4a8_linear(input, weight, bias=None):
    if _is_fake_tensor(input):
        return input.new_empty((*input.shape[:-1], weight.shape[0]))
    w4 = _wgp_w4(weight, input)
    if w4 is not None:
        from shared.kernels import int8_backend
        x = input.reshape(-1, input.shape[-1])
        bias = None if bias is None else bias.to(x.dtype)
        return int8_backend._wgp_linear(x, w4, weight._s_channel, bias, weight._convrot_group_size, False).reshape(*input.shape[:-1], weight.shape[0])
    prepared = _prepare_w4a8_input(input, weight)
    return _w4a8_rows(prepared, weight, bias, 0, weight.shape[0]).reshape(*input.shape[:-1], weight.shape[0])


def _qfallback(callable, *args, **kwargs):
    args, kwargs = pytree.tree_map_only(AsymW4A8Int8WeightTensor, lambda tensor: tensor.dequantize(), (args, kwargs or {}))
    return callable(*args, **kwargs)


class AsymW4A8Int8WeightTensor(QTensor):
    def prepared_input_bytes(self, module, rows, dtype):
        from shared.kernels import int8_backend
        if (not _wgp_layout(self) or rows <= int8_backend._wgp.DECIDE_MAX_ROWS or self.shape[1] % 128
                or dtype not in (torch.float16, torch.bfloat16) or offload.lora_active(module)):
            return None
        return _W4A8BlockRowProjection.key(module), rows * (self.shape[1] + self.shape[1] // 128 * 4)

    @staticmethod
    def create(weight_packed, s_rel, s_channel, size, stride, dtype, group_size, convrot_group_size,
               codebook=None, correction=None, device=None, requires_grad=False, qtype=_W4A8_QTYPE, axis=0):
        device = weight_packed.device if device is None else torch.device(device)
        tensors = [weight_packed, s_rel, s_channel, codebook, correction]
        tensors = [tensor.to(device) if torch.is_tensor(tensor) and tensor.device != device else tensor for tensor in tensors]
        return AsymW4A8Int8WeightTensor(qtype, axis, size, stride, *tensors, dtype, group_size, convrot_group_size, requires_grad)

    @staticmethod
    def __new__(cls, qtype, axis, size, stride, weight_packed, s_rel, s_channel, codebook, correction, dtype,
                group_size, convrot_group_size, requires_grad=False):
        return torch.Tensor._make_wrapper_subclass(cls, size, strides=stride, dtype=dtype, device=weight_packed.device, requires_grad=requires_grad)

    def __init__(self, qtype, axis, size, stride, weight_packed, s_rel, s_channel, codebook, correction, dtype,
                 group_size, convrot_group_size, requires_grad=False):
        super().__init__(qtype, axis)
        self._data = weight_packed
        self._s_rel = s_rel
        self._s_channel = s_channel
        self._codebook = codebook
        self._correction = correction
        self._group_size = int(group_size)
        self._convrot_group_size = int(convrot_group_size)

    def __repr__(self):
        return f"AsymW4A8Int8WeightTensor(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device})"

    __str__ = __repr__

    def dequantize(self, dtype=None, device=None):
        dtype = self.dtype if dtype is None else dtype
        device = self.device if device is None else torch.device(device)
        packed = self._data if self._data.device == device else self._data.to(device)
        s_rel = self._s_rel if self._s_rel.device == device else self._s_rel.to(device)
        codebook = self._codebook if self._codebook is None or self._codebook.device == device else self._codebook.to(device)
        decoded = _decode_w4a8_torch(packed, s_rel, codebook, self._group_size).to(dtype)
        decoded.mul_(self._s_channel.to(device=device, dtype=dtype).unsqueeze(1))
        if self._correction is not None:
            decoded.view(decoded.shape[0], -1, self._group_size).add_(self._correction.to(device=device, dtype=dtype).t().unsqueeze(-1))
        return _rotate_activation(decoded, self._convrot_group_size)

    def get_quantized_subtensors(self):
        tensors = [("weight_packed", self._data), ("s_rel", self._s_rel), ("s_channel", self._s_channel)]
        if self._codebook is not None:
            tensors.append(("codebook", self._codebook))
        if self._correction is not None:
            tensors.append(("correction", self._correction))
        return tensors

    def set_quantized_subtensors(self, sub_tensors):
        values = dict(sub_tensors)
        self._data = values.get("weight_packed", self._data)
        self._s_rel = values.get("s_rel", self._s_rel)
        self._s_channel = values.get("s_channel", self._s_channel)
        self._codebook = values.get("codebook", self._codebook)
        self._correction = values.get("correction", self._correction)

    def __tensor_flatten__(self):
        tensors = ["_data", "_s_rel", "_s_channel"]
        if self._codebook is not None:
            tensors.append("_codebook")
        if self._correction is not None:
            tensors.append("_correction")
        return tensors, {"qtype": self._qtype.name, "axis": str(self._axis), "size": str(list(self.size())), "stride": str(list(self.stride())),
                         "dtype": str(self.dtype), "group_size": str(self._group_size), "convrot_group_size": str(self._convrot_group_size)}

    @staticmethod
    def __tensor_unflatten__(inner_tensors, metadata, outer_size, outer_stride):
        dtype = getattr(torch, metadata["dtype"].removeprefix("torch."))
        return AsymW4A8Int8WeightTensor.create(inner_tensors["_data"], inner_tensors["_s_rel"], inner_tensors["_s_channel"],
                                                ast.literal_eval(metadata["size"]), ast.literal_eval(metadata["stride"]), dtype,
                                                int(metadata["group_size"]), int(metadata["convrot_group_size"]),
                                                codebook=inner_tensors.get("_codebook"), correction=inner_tensors.get("_correction"),
                                                qtype=_quanto_qtypes[metadata["qtype"]], axis=ast.literal_eval(metadata["axis"]))

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.linear:
            input, weight = args[:2]
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            if isinstance(weight, AsymW4A8Int8WeightTensor):
                return _w4a8_linear(input, weight, bias)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, op, types, args, kwargs=None):
        packet = op.overloadpacket
        kwargs = dict(kwargs or {})
        if packet is torch.ops.aten._has_compatible_shallow_copy_type:
            # Module._apply must move the entire wrapper, including both scale tensors.
            # A shallow data assignment cannot do that. Never dequantize to answer this query.
            return False
        if packet is torch.ops.aten.detach:
            tensor = args[0]
            fields, metadata = tensor.__tensor_flatten__()
            return cls.__tensor_unflatten__({name: packet(getattr(tensor, name)) for name in fields}, metadata, tensor.size(), tensor.stride())
        if packet in (torch.ops.aten._to_copy, torch.ops.aten.to):
            tensor = args[0]
            dtype = kwargs.pop("dtype", tensor.dtype)
            device = torch.device(kwargs.pop("device", tensor.device))
            if dtype != tensor.dtype:
                raise ValueError("The dtype of a W4A8 weight tensor cannot be changed")
            if tensor.device.type == "cuda" and device.type == "cpu":
                kwargs["non_blocking"] = False
            fields, metadata = tensor.__tensor_flatten__()
            moved = {name: packet(getattr(tensor, name), device=device, **kwargs) for name in fields}
            return cls.__tensor_unflatten__(moved, metadata, tensor.size(), tensor.stride())
        return _qfallback(packet, *args, **kwargs)


class QLinearAsymW4A8Int8(QModuleMixin, torch.nn.Linear):
    @classmethod
    def qcreate(cls, module, weights, activations=None, optimizer=None, device=None):
        dtype = module.weight.dtype if torch.is_tensor(module.weight) and module.weight.dtype.is_floating_point else torch.float16
        return cls(module.in_features, module.out_features, module.bias is not None, device=device, dtype=dtype,
                   weights=weights, activations=activations, optimizer=optimizer, quantize_input=True)

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, weights=None, activations=None,
                 optimizer=None, quantize_input=True):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype, weights=weights,
                         activations=activations, optimizer=optimizer, quantize_input=quantize_input)
        self._w4a8_default_dtype = dtype
        self._mm_requires_native_linear_forward = True

    def set_default_dtype(self, dtype):
        self._w4a8_default_dtype = dtype

    @property
    def qweight(self):
        return self.weight if self.weight_qtype == _W4A8_QTYPE else super().qweight

    def forward(self, input):
        return _w4a8_linear(input, self.qweight, self.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if self.weight_qtype != _W4A8_QTYPE:
            return super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        names = ("_data", "_s_rel", "_s_channel", "_codebook", "_correction", "_group_size", "_convrot_group_size")
        values = {name: state_dict.pop(prefix + "weight." + name, None) for name in names}
        for required in ("_data", "_s_rel", "_s_channel", "_group_size", "_convrot_group_size"):
            if values[required] is None:
                missing_keys.append(prefix + "weight." + required)
        if all(values[name] is not None for name in ("_data", "_s_rel", "_s_channel", "_group_size", "_convrot_group_size")):
            dtype = self._w4a8_default_dtype or self.weight.dtype
            weight = AsymW4A8Int8WeightTensor.create(values["_data"], values["_s_rel"], values["_s_channel"], self.weight.size(),
                                                      self.weight.stride(), dtype, int(values["_group_size"].item()),
                                                      int(values["_convrot_group_size"].item()), codebook=values["_codebook"],
                                                      correction=values["_correction"], requires_grad=False)
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
        bias = state_dict.pop(prefix + "bias", None)
        if bias is not None:
            self.bias = torch.nn.Parameter(bias.to(self._w4a8_default_dtype or bias.dtype), requires_grad=False)
        device = values["_data"].device if values["_data"] is not None else self.weight.device
        self.input_scale = state_dict.pop(prefix + "input_scale", torch.ones((), dtype=torch.float32, device=device))
        self.output_scale = state_dict.pop(prefix + "output_scale", torch.ones((), dtype=torch.float32, device=device))
        return


class _MovingW4Rows:
    @staticmethod
    def head_loop_unit(module):
        weight = module.weight
        if (weight._correction is not None or not weight._data.is_contiguous() or not weight._s_rel.is_contiguous()
                or not weight._s_channel.is_contiguous() or module.out_features % 128):
            return 0
        return 128

    @classmethod
    def loop_projection(cls, module):
        from types import SimpleNamespace
        from shared.kernels.row_loop_triton import copy_rows_at
        unit = cls.head_loop_unit(module)
        if not unit:
            return None
        w = module.weight

        def stage(counter, width):
            data = copy_rows_at(w._data, counter, 0, width, width)
            rel = copy_rows_at(w._s_rel.view(torch.uint8), counter, 0, width, width).view(w._s_rel.dtype)
            scale = copy_rows_at(w._s_channel.view(-1, 1), counter, 0, width, width).view(-1)
            bias = None if module.bias is None else copy_rows_at(module.bias.view(-1, 1), counter, 0, width, width).view(-1)
            part = SimpleNamespace(_data=data, _s_channel=scale, _s_rel=rel, _codebook=w._codebook,
                                   _group_size=w._group_size, _correction=None)
            layer = SimpleNamespace(weight=part, bias=bias)

            def project(prepared, start, stop, out=None):
                # The final token range can be shorter than the block-path threshold.
                provider = prepared.providers[module]
                return provider.rows(layer, prepared.prepared[provider.key(module)], start, stop, out)

            project.rows_into = True
            return project
        stage.unit = unit
        return stage


class _W4A8RowProjection(_MovingW4Rows):
    """MMGP row ranges without slicing/dequantizing the wrapper weight; LoRAs are applied by MMGP."""
    @staticmethod
    def supports(module, x):
        weight = getattr(module, "weight", None)
        # Slicing the optional floating-point correction GEMM can change its accumulation/rounding.
        return isinstance(weight, AsymW4A8Int8WeightTensor) and weight._correction is None and not _is_fake_tensor(x)

    @staticmethod
    def key(module):
        return HANDLER_NAME, module.weight._convrot_group_size

    @staticmethod
    def prepare(module, x):
        return _prepare_w4a8_input(x, module.weight)

    rows_into = True

    @staticmethod
    def rows(module, prepared, start, stop, out=None):
        return _w4a8_rows(prepared, module.weight, module.bias, start, stop, out)

    @staticmethod
    def prepare_into(module, prepared, x, start, rows):
        q, scales, _, dtype = _prepare_w4a8_input(x, module.weight)
        if prepared is None:
            prepared = q.new_empty((rows, q.shape[1])), scales.new_empty(rows), None, dtype
        prepared[0][start:start+len(x)].copy_(q)
        prepared[1][start:start+len(x)].copy_(scales)
        return prepared

    @staticmethod
    def prepare_into_at(module, prepared, x, counter, first, step):
        q, scale, _, _ = _prepare_w4a8_input(x, module.weight)
        offload.store_rows_at(prepared[0], q, counter, first, step)
        offload.store_rows_at(prepared[1].view(-1, 1), scale.view(-1, 1), counter, first, step)

    @staticmethod
    def prepare_in_place(module, x):
        if not x.is_contiguous() or x.element_size() != 2 or not len(x):
            return None
        m, k = x.shape
        memory = x.view(torch.uint8).flatten()
        prepared = memory[:m*k].view(torch.int8).view(m, k), x.new_empty(m, dtype=torch.float32), None, x.dtype
        step = max(128, (16 << 20) // k // 128 * 128)
        for start in range(0, m, step):
            _W4A8RowProjection.prepare_into(module, prepared, x[start:start+step], start, m)
        return prepared, memory[m*k:]

    @staticmethod
    def slice_input(prepared, start, stop):  # rows of the input (offload.linear_input_rows): activations quantized per row
        activation, activation_scale, correction_input, dtype = prepared
        return activation[start:stop], activation_scale[start:stop], None if correction_input is None else correction_input[start:stop], dtype


class _W4A8WgpRowProjection(_MovingW4Rows):
    """MMGP row ranges of W4A8 layers computed with the WGPKernels W4 GEMM (_wgp_w4): the input is prepared once (rotated and quantized for
    the path chosen with the first module's weight) for the modules of the same rotation and output width; each range of output rows is the
    GEMM of a view of the packed weight rows."""
    @staticmethod
    def supports(module, x):
        weight = getattr(module, "weight", None)
        return (isinstance(weight, AsymW4A8Int8WeightTensor) and not _is_fake_tensor(x) and x.is_contiguous() and x.data_ptr() % 16 == 0
                and _wgp_w4(weight, x) is not None)

    @staticmethod
    def key(module):
        return "wgp_w4a8", module.weight._convrot_group_size, module.out_features

    @staticmethod
    def fused_form(module, rows):
        """The W4 GEMM consumes the same rotated activations as INT8. Ask for the W4 path
        explicitly, since the tuning decision for a small input can differ from INT8."""
        from shared.kernels import int8_backend
        backend = int8_backend._wgp
        if not hasattr(backend, "rms_modulate_prepare") or not hasattr(backend, "known_path"):
            return None
        weight = module.weight
        n, k = weight.shape
        group = weight._convrot_group_size
        path = backend.known_path(rows, n, k, group, device=weight._data.device, w4=True)
        return ("wgp8", group, path) if path in ("block", "exact") else None

    @staticmethod
    def block_prepared(module, q, scales, dtype):
        from shared.kernels.int8_backend import _WGP_ROW_PROJECTION
        return _WGP_ROW_PROJECTION.block_prepared(module, q, scales, dtype)

    @staticmethod
    def prepare(module, x):
        from shared.kernels import int8_backend
        weight = module.weight
        path = int8_backend._wgp.choose_path(x, _wgp_w4(weight, x), weight._s_channel, None, weight._convrot_group_size)
        return int8_backend._wgp.prepare(x, weight._convrot_group_size, path)

    @classmethod
    def prepare_into(cls, module, prepared, x, start, rows):
        from shared.kernels import int8_backend
        part = (cls.prepare(module, x) if prepared is None else
                int8_backend._wgp.prepare(x, module.weight._convrot_group_size, prepared.path))
        return int8_backend._WGP_ROW_PROJECTION.store_part(prepared, part, start, rows)

    @staticmethod
    def prepare_into_at(module, prepared, x, counter, first, step):
        from shared.kernels import int8_backend
        part = int8_backend._wgp.prepare(x, module.weight._convrot_group_size, prepared.path)
        int8_backend._WGP_ROW_PROJECTION.store_part_at(prepared, part, counter, first, step)

    rows_into = True

    @staticmethod
    def rows(module, prepared, start, stop, out=None):
        from shared.kernels import int8_backend
        weight, bias = module.weight, module.bias
        w4 = int8_backend._wgp.W4Weight(weight._data[start:stop], weight._s_rel[start:stop], weight._codebook)
        return int8_backend._wgp.linear_prepared(prepared, w4, weight._s_channel[start:stop],
                                                None if bias is None else bias[start:stop].to(prepared.dtype), out=out)

    @staticmethod
    def slice_input(prepared, start, stop):  # rows of the input (offload.linear_input_rows): activations quantized per row and block
        return prepared.rows(start, stop)


class _W4A8BlockRowProjection(_W4A8WgpRowProjection):
    """Past the small GEMM decision range the activation is independent of output width.
    In GQA the query and both smaller key/value projections can share the same bytes."""
    @staticmethod
    def supports(module, x):
        from shared.kernels import int8_backend
        return (_W4A8WgpRowProjection.supports(module, x)
                and x.numel() // x.shape[-1] > int8_backend._wgp.DECIDE_MAX_ROWS and x.shape[-1] % 128 == 0)

    @staticmethod
    def key(module):
        return "wgp_w4a8_block", module.weight._convrot_group_size

    @staticmethod
    def prepare(module, x):
        from shared.kernels import int8_backend
        return int8_backend._wgp.prepare(x, module.weight._convrot_group_size, "block")

    @staticmethod
    def prepare_in_place(module, x):
        from shared.kernels.int8_backend import _WGP_ROW_PROJECTION
        return _WGP_ROW_PROJECTION.pack_in_place(x, module.weight._convrot_group_size, "block")

    @staticmethod
    def block_form(module, rows):
        from shared.kernels import int8_backend
        if rows > int8_backend._wgp.DECIDE_MAX_ROWS:
            return module.weight._convrot_group_size, 128


from mmgp import offload

_W4A8_ROW_PROJECTION = _W4A8RowProjection()
offload.register_row_projection(_W4A8_ROW_PROJECTION)
offload.register_row_projection(_W4A8WgpRowProjection())
offload.register_row_projection(_W4A8BlockRowProjection())

__all__ = ["AsymW4A8Int8WeightTensor", "QLinearAsymW4A8Int8", "convert_to_quanto", "detect", "routed_linear"]


if _TRITON_AVAILABLE:
    from shared.kernels.fp8_block_triton import _e4m3_bits_to_f32
    from .convrot_experts import _tile, _store


    @triton.jit(do_not_specialize_on_alignment=("Experts",))
    def _unpack_experts(Ptrs, Experts, Table, Out, Channels, FIELD: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        tile, e = tl.program_id(0), tl.program_id(1)
        row = tile // (K // 128) * 16 + tl.arange(0, 16)
        col = tile % (K // 128) * 64 + tl.arange(0, 64)
        expert = tl.load(Experts + e)
        p = Ptrs + expert * 6 + FIELD
        data = tl.load(p).to(tl.pointer_type(tl.uint8))
        rel = tl.load(p + 1).to(tl.pointer_type(tl.uint8))
        codes = tl.load(data + row[:, None] * (K // 2) + col[None, :]).to(tl.int32)
        scale = _e4m3_bits_to_f32(tl.load(rel + row[:, None] * (K // 16) + col[None, :] // 8))
        lo = tl_libdevice.rint(tl.load(Table + (codes & 15)) * scale)
        hi = tl_libdevice.rint(tl.load(Table + (codes >> 4)) * scale)
        values = tl.clamp(tl.join(lo, hi).reshape(16, 128), -127., 127.).to(tl.int8)
        if tile % (K // 128) == 0:
            channel = tl.load(p + 2).to(tl.pointer_type(tl.float32))
            tl.store(Channels + e * N + row, tl.load(channel + row))
        k = tile % (K // 128) * 128 + tl.arange(0, 128)
        tl.store(Out + (e * N + row[:, None]) * K + k[None, :], values)


    def unpack_experts(pointers, experts, table, field, rows, cols):
        from shared.kernels import int8_backend
        expand = getattr(int8_backend._wgp, "expand_w4_experts", None)
        if expand is not None:
            decoded = expand(pointers, experts, table, field, rows, cols)
            if decoded is not None:
                return decoded
        weights = torch.empty((len(experts), rows, cols), device=pointers.device, dtype=torch.int8)
        channels = weights.new_empty((len(experts), rows), dtype=torch.float32)
        _unpack_experts[(rows * cols // 2048, len(experts))](pointers, experts, table, weights, channels, field, rows, cols)
        return weights, channels


    @triton.jit(do_not_specialize=("count", "first_expert", "stop", "base"))
    def _quantize_mid(X, Q, Scale, Plan, count, first_expert, stop, base, K: tl.constexpr, B: tl.constexpr):
        # Quantize only rows in this transfer. Never visit stale data from an earlier window.
        tile = tl.load(Plan + first_expert) + tl.program_id(1)
        if tile >= tl.load(Plan + stop):
            return
        record = Plan + count + 1 + tile * 3
        pair = tl.load(record + 1) + tl.program_id(0) * 4 + tl.arange(0, 4)
        mask = pair < tl.load(record + 2)
        row = pair - base
        col = tl.arange(0, B)
        offset = row[:, None] * K + col[None, :]
        valid = mask[:, None] & (col[None, :] < K)
        x = tl.load(X + offset, valid, 0.).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(x), 1) * (1. / 127.), 1.e-30)
        # Match asym_w4a8_int8._quantize_activation, including both BF16 roundings.
        v = tl.div_rn(x, scale[:, None].to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(Q + offset, tl.clamp(tl_libdevice.rint(v), -128., 127.).to(tl.int8), valid)
        tl.store(Scale + row, scale, mask)


    @triton.jit
    def _dot(a, w, acc, TURING: tl.constexpr):
        if TURING:
            # SM75 Triton has no INT8 dot lowering. A 32-term signed byte dot is
            # exactly representable in FP32, even with both operands at full scale.
            return acc + tl.dot(a.to(tl.float16), w.to(tl.float16), out_dtype=tl.float32).to(tl.int32)
        else:
            return tl.dot(a, w, acc, out_dtype=tl.int32)


    @triton.jit(do_not_specialize=("count", "first_expert", "stop", "base"))
    def _int8_project(X, W, Y, Rows, Slots, Plan, count, first_expert, stop, base,
                      K: tl.constexpr, N: tl.constexpr, GATED: tl.constexpr, M: tl.constexpr, B: tl.constexpr,
                      Scales, Channels, TURING: tl.constexpr):
        tile = tl.load(Plan + first_expert) + tl.program_id(1)
        if tile >= tl.load(Plan + stop):
            return
        local, pairs, mask, cols = _tile(Plan, count, tile, first_expert, M, B)
        if GATED:
            rows = tl.load(Rows + pairs, mask, 0)
            gate = tl.zeros((M, B), tl.int32)
        else:
            gate = None
            rows = pairs - base
        acc = tl.zeros((M, B), tl.int32)
        first = local * (2 * N if GATED else N) + cols
        # Two INT8 MMA steps per load on long prefills. Keep the 32-wide
        # Turing reduction so each FP16-input dot remains exact in FP32.
        BK: tl.constexpr = 64 if M == 64 and not TURING else 32
        for k in range(0, K, BK):
            inner = k + tl.arange(0, BK)
            a = tl.load(X + rows[:, None] * K + inner[None, :], mask[:, None], 0.)
            w = W + first[None, :] * K + inner[:, None]
            if GATED:
                gate = _dot(a, tl.load(w), gate, TURING)
                w += N * K
            acc = _dot(a, tl.load(w), acc, TURING)
        factor = tl.load(Scales + rows, mask, 0.)[:, None]
        if GATED:
            gate = gate.to(tl.float32) * factor * tl.load(Channels + first)[None, :]
        acc = acc.to(tl.float32) * factor * tl.load(Channels + first + (N if GATED else 0))[None, :]
        _store(Y, Slots, pairs, mask, cols, base, gate, acc, GATED, N, M, B)


    class W4A8Pass(convrot_experts.RotatedPass):
        def __init__(self, bank, x, ids, probabilities, order, tables):
            super().__init__(bank, x, ids, probabilities, order, tables)
            self.x, self.scales = _row_activation(self.x.bfloat16())
            self.mid8 = self.mid.new_empty(self.mid.shape, dtype=torch.int8)
            self.mid_scales = self.mid.new_empty(self.capacity, dtype=torch.float32)

        def _weights(self, pointers, experts, index, rows, cols):
            return unpack_experts(pointers, experts, self.tables[index], index * 3, rows, cols)

        def _gate(self, weights, args, grid, h, d, stages):
            gu, channels = weights
            _int8_project[(d // 256, grid)](self.x, gu, self.mid, *args, h, d, True, self.m, 256,
                                            self.scales, channels, self.turing, num_warps=8, num_stages=2 if self.m == 64 else stages)
            _quantize_mid[(self.m // 4, grid)](self.mid, self.mid8, self.mid_scales, *args[2:], d, triton.next_power_of_2(d))

        def _down(self, weights, args, grid, h, d, stages):
            down, channels = weights
            _int8_project[(h // 128, grid)](self.mid8, down, self.y, *args, d, h, False, self.m, 128,
                                            self.mid_scales, channels, self.turing, num_warps=4, num_stages=stages)

        def finish(self):
            self.scales = self.mid_scales = self.mid8 = None
            return super().finish()
