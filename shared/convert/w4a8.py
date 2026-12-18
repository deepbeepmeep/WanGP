# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Streaming W4A8 checkpoint conversion: 4-bit weights in the asymmetric W4A8 INT8 layout of ComfyUI checkpoints, read by
shared/qtypes/asym_w4a8_int8.py, multiplied by INT8 activations at run time.

Each linear weight W (N, K) of the block towers is rotated as ConvRot does (regular Hadamard over groups of inputs), then stored per output
row n and group g of inputs as w = s_channel[n] * rint(codebook[index] * s_rel[n, g]): 16 levels, an FP32 row scale and an E4M3 group scale
relative to it. The levels times the group scale stay within INT8, so the runtime decodes tiles of weights to INT8 and runs INT8 products.
Rotated weights are close to Gaussian: the levels of a Gaussian quantizer did as well as levels fitted to each tensor, and groups of 16
without offsets as well as offsets on groups of 32, which cost a 16-bit product at run time (Vidu S3 Avatar layers: relative L2 error of
the weights 0.073 against 0.087 with groups of 64 and 0.098 with evenly spaced levels)."""

import json
import math
import os
import struct
from collections import OrderedDict

import torch
from mmgp.safetensors2 import safe_open
from tqdm import tqdm

from shared.convert.convrot import _SAFETENSORS_DTYPES, _tensor_bytes, selected_weight, tower_selection
from shared.qtypes.int8_convrot import _regular_hadamard, convrot_group_size

FORMAT = "asym_w4a8_int8"
GROUP_SIZE = 16
# levels of the 16-level quantizer of a unit Gaussian (Max, 1960)
GAUSSIAN_LEVELS = (0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326)
GAIN_ROUNDS = 3
_TINY = 1e-30
_CHUNK_BYTES = 48 << 20  # comparisons with the 15 level boundaries of a chunk of rows


def _fit_groups(x, codebook):
    """Least-squares gain a per group of x (rows, groups, size), x ~ a * codebook[index]."""
    a = x.abs().amax(-1, keepdim=True).div_(codebook[-1])
    boundaries = (codebook[1:] + codebook[:-1]) * 0.5
    for _ in range(GAIN_ROUNDS):
        q = codebook[torch.bucketize(x / a.clamp(min=_TINY), boundaries)]
        a = (x * q).sum(-1, keepdim=True).div_((q * q).sum(-1, keepdim=True).clamp(min=_TINY))
    return a


def _encode(x, codebook):
    """Storage of rotated weights x (rows, groups, size): packed indices, E4M3 group scales, row scales and the squared error."""
    a = _fit_groups(x, codebook)
    s_channel = a.amax(dim=1).reshape(-1).mul_(codebook[-1] / 127).clamp_(min=_TINY)
    s_rel = (a.squeeze(-1) / s_channel[:, None]).clamp_(max=448).to(torch.float8_e4m3fn)
    levels = torch.round(codebook * s_rel.float().unsqueeze(-1)).clamp_(-127, 127).mul_(s_channel[:, None, None])  # as the runtime decodes
    index = (x.unsqueeze(-1) > ((levels[..., 1:] + levels[..., :-1]) * 0.5).unsqueeze(2)).sum(-1, dtype=torch.uint8)  # levels are sorted
    error = (x - levels.gather(-1, index.long())).square_().sum().item()
    index = index.reshape(x.shape[0], -1)
    return (index[:, 0::2] | index[:, 1::2] << 4).view(torch.int8), s_rel, s_channel, error  # even input in the low nibble


def quantize_weight(weight, group_size=GROUP_SIZE, device="cuda"):
    """W4A8 storage of a linear weight (N, K): packed (N, K / 2) INT8, s_rel (N, K / group) E4M3, s_channel (N,) FP32, codebook (16,) FP32,
    the ConvRot rotation size and the relative L2 error of the stored weight."""
    rows, columns = weight.shape
    rotation = convrot_group_size(columns)
    hadamard = _regular_hadamard(rotation, device, torch.float32)
    x = torch.matmul(weight.to(device=device, dtype=torch.float32).reshape(rows, -1, rotation), hadamard.T).reshape(rows, -1, group_size)
    half = torch.tensor(GAUSSIAN_LEVELS, dtype=torch.float32, device=device)
    codebook = torch.cat((-half.flip(0), half))
    parts, error, step = [], 0.0, max(1, _CHUNK_BYTES // (columns * 16))
    for start in range(0, rows, step):
        *tensors, part_error = _encode(x[start:start + step], codebook)
        parts.append([tensor.cpu() for tensor in tensors])
        error += part_error
    packed, s_rel, s_channel = (torch.cat([part[i] for part in parts]) for i in range(3))
    return packed, s_rel, s_channel, codebook.cpu(), rotation, math.sqrt(error / max(x.square().sum().item(), _TINY))


def save_w4a8_model(model, source_file, output_file, group_size=GROUP_SIZE, verboseLevel=1, prefixes=None):
    """Stream a W4A8 checkpoint of a model's 16-bit source file: the linear weights of its block towers (as the ConvRot exporter selects
    them) whose inputs divide into groups and rotations; every other tensor is copied. Returns the relative errors of the weights."""
    tower_prefixes, locked_modules = tower_selection(model, prefixes)
    source_file, output_file = os.path.abspath(source_file), os.path.abspath(output_file)
    temp_file = output_file + ".tmp"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with safe_open(source_file, writable_tensors=False) as reader:
        source_keys = list(reader.keys())
        metadata = dict(reader.metadata() or {})
        slices = {key: reader.get_slice(key) for key in source_keys}
        shapes = {key: tuple(tensor_slice.get_shape()) for key, tensor_slice in slices.items()}
        quantized = {key for key in source_keys if selected_weight(key, shapes[key], slices[key].get_dtype(), tower_prefixes, locked_modules)
                     and shapes[key][1] % group_size == 0 and convrot_group_size(shapes[key][1])}
        header, entries, offset, layers = OrderedDict(), [], 0, {}

        def add_entry(key, dtype, shape, source=None):
            nonlocal offset
            size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            header[key] = {"dtype": _SAFETENSORS_DTYPES[dtype], "shape": list(shape), "data_offsets": [offset, offset + size]}
            entries.append((key, source))
            offset += size

        for key in source_keys:
            if key in quantized:
                (rows, columns), base = shapes[key], key[:-len(".weight")]
                add_entry(key, torch.int8, (rows, columns // 2), source=key)
                add_entry(base + ".weight_s_rel", torch.float8_e4m3fn, (rows, columns // group_size))
                add_entry(base + ".weight_s_channel", torch.float32, (rows,))
                add_entry(base + ".weight_codebook", torch.float32, (16,))
                layers[base] = {"format": FORMAT, "group_size": group_size, "convrot_groupsize": convrot_group_size(columns)}
            else:
                dtype_name = slices[key].get_dtype()
                dtype = next((one for one, name in _SAFETENSORS_DTYPES.items() if name == dtype_name), None)
                if dtype is None:
                    raise KeyError(f"Unsupported safetensors dtype '{dtype_name}' for '{key}'")
                add_entry(key, dtype, shapes[key], source=key)
        metadata["_quantization_metadata"] = json.dumps({"format_version": "1.0", "layers": layers})
        header["__metadata__"] = metadata
        header_bytes = json.dumps(header).encode("utf-8")
        if verboseLevel >= 1:
            tqdm.write(f"W4A8 quantization of {len(quantized)} weights started on {device} (groups of {group_size})")
        errors, pending = [], {}
        try:
            with open(temp_file, "wb") as writer:
                writer.write(struct.pack("<Q", len(header_bytes)))
                writer.write(header_bytes)
                for index, (key, source) in enumerate(entries, 1):
                    if source in quantized:
                        packed, s_rel, s_channel, codebook, _, error = quantize_weight(reader.get_tensor(source), group_size, device)
                        base = source[:-len(".weight")]
                        pending.update({base + ".weight_s_rel": s_rel, base + ".weight_s_channel": s_channel, base + ".weight_codebook": codebook})
                        errors.append(error)
                        writer.write(_tensor_bytes(packed))
                    elif source is None:
                        writer.write(_tensor_bytes(pending.pop(key)))
                    else:
                        writer.write(_tensor_bytes(reader.get_tensor(source)))
                    if verboseLevel >= 1 and index % 100 == 0:
                        tqdm.write(f"W4A8 checkpoint: wrote {index}/{len(entries)} tensors")
            os.replace(temp_file, output_file)
        except BaseException:
            if os.path.isfile(temp_file):
                os.remove(temp_file)
            raise
    if verboseLevel >= 1 and errors:
        tqdm.write(f"W4A8 checkpoint saved to '{output_file}': relative weight error mean {sum(errors) / len(errors):.4f}, max {max(errors):.4f}")
    return errors
