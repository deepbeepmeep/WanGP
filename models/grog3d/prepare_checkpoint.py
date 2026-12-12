# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prepare the official Grog3D download (facebook/grog3d) for WanGP.

    python -m models.grog3d.prepare_checkpoint path/to/grog3d-download path/to/ckpts

Reads ss_flow.pt, geo_flow.pt, tex_flow.pt, vggt_omega_1b_512.pt and the licenses of the download. Writes grog3d_bf16.safetensors (the
sparse-structure, geometry and texture flows, BF16 as they run under the trainers' BF16 autocast), vggt_omega/vggt_omega_1b_512_bf16.safetensors
(the released k-masked qkv biases applied once) and the license files beside them. The cross-attention projections of the point encoder are
stored as separate q / k / v linears. WanGP's --save-quantized --convrot --test produces the INT8 flows from the BF16 file.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

SOURCE = "facebook/grog3d@f53f8f13ed967f8107f05790d98303015ecf6d39"
SHA256 = {"ss_flow.pt": "1fde39f42efa15d8fb2b54d4def238f757f06a8d0bd90e65860a4fc2154d06d9",
          "geo_flow.pt": "01be6ac2a32625fbd7603b9db81b37d79898216de8a8752849d1769b5131704c",
          "tex_flow.pt": "38e86c3cf67a05404da5dc6f54a02b47045ad6f2d3546767e608ddcd0b8a8281",
          "vggt_omega_1b_512.pt": "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"}
FLOWS = {"ss_flow": "ss_flow.pt", "geo_flow": "geo_flow.pt", "tex_flow": "tex_flow.pt"}
FLOWS_FILE = "grog3d_bf16.safetensors"
VGGT_FILE = "vggt_omega/vggt_omega_1b_512_bf16.safetensors"
LICENSES = {"LICENSE": "grog3d/LICENSE", "licenses/VGGT-Omega-LICENSE.txt": "vggt_omega/LICENSE"}
DTYPES = {torch.bfloat16: "BF16", torch.float32: "F32"}


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flow_items(state, stage):
    """(key, source key, rows, dtype, mask key) of one flow: the upstream complex RoPE buffer is dropped (WanGP computes it), the point
    encoder's fused in_proj becomes to_q / to_k / to_v and its out_proj to_out."""
    items = []
    for key, tensor in state.items():
        if key == "rope_phases":
            continue
        if key.endswith(".attn.in_proj_weight") or key.endswith(".attn.in_proj_bias"):
            base, kind = key.rsplit(".in_proj_", 1)
            width = tensor.shape[0] // 3
            items += [(f"{stage}.{base}.to_{name}.{kind}", key, slice(i * width, (i + 1) * width), torch.bfloat16, None) for i, name in enumerate("qkv")]
            continue
        items.append((f"{stage}.{key.replace('.attn.out_proj.', '.attn.to_out.')}", key, None, torch.bfloat16, None))
    return items


def vggt_items(state):
    """VGGT-Omega's camera and depth model: the k part of every LinearKMaskedBias bias is zeroed by its mask once here, the unused
    masked-image token is dropped, the RoPE periods stay FP32."""
    items = []
    for key in state:
        if key.endswith(".bias_mask") or key == "aggregator.patch_embed.mask_token":
            continue
        mask = key + "_mask" if key + "_mask" in state else None
        items.append((key, key, None, torch.float32 if key.endswith(".periods") else torch.bfloat16, mask))
    return items


def _tensor(states, item):
    _, (source, key), rows, dtype, mask = item[0], item[1], item[2], item[3], item[4]
    state = states[source]
    tensor = state[key] if rows is None else state[key][rows]
    if mask is not None:
        tensor = tensor * state[mask]
    return tensor.to(dtype).contiguous()


def write(path, states, items, metadata):
    """Streams items (key, (source, source key), rows, dtype, mask) into path, then checks every stored tensor against its conversion."""
    header, offset = {"__metadata__": metadata}, 0
    for key, (source, source_key), rows, dtype, _ in items:
        shape = list(states[source][source_key].shape)
        if rows is not None:
            shape[0] = rows.stop - rows.start
        size = torch.Size(shape).numel() * torch.tensor([], dtype=dtype).element_size()
        header[key] = {"dtype": DTYPES[dtype], "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False)
    try:
        with temporary as f:
            f.write(struct.pack("<Q", len(data)))
            f.write(data)
            for item in items:
                f.write(memoryview(_tensor(states, item).view(torch.uint8).numpy()).cast("B"))
        with safe_open(temporary.name, framework="pt", device="cpu") as reader:
            if set(reader.keys()) != {key for key, *_ in items}:
                raise ValueError(f"{path.name}: the exported tensor inventory is incomplete")
            for item in items:
                stored, expected = reader.get_tensor(item[0]), _tensor(states, item)
                if stored.dtype != expected.dtype or not torch.equal(stored, expected):
                    raise ValueError(f"{path.name}: the exported tensor differs: {item[0]}")
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return path


def prepare(source, destination, check_hashes=True):
    for name, expected in SHA256.items():
        if check_hashes and _sha256(source / name) != expected:
            raise ValueError(f"{name} is not the official Grog3D file")
    states = {name: torch.load(source / name, map_location="cpu", weights_only=True, mmap=True) for name in SHA256}
    metadata = {"source": SOURCE, "license": "FAIR Noncommercial Research License (see grog3d/LICENSE)"}
    items = [(key, (FLOWS[stage], src), rows, dtype, mask) for stage in FLOWS for key, src, rows, dtype, mask in flow_items(states[FLOWS[stage]], stage)]
    outputs = [write(destination / FLOWS_FILE, states, items, metadata)]
    items = [(key, ("vggt_omega_1b_512.pt", src), rows, dtype, mask) for key, src, rows, dtype, mask in vggt_items(states["vggt_omega_1b_512.pt"])]
    metadata = {"source": SOURCE, "license": "FAIR Noncommercial Research License (see vggt_omega/LICENSE)"}
    outputs.append(write(destination / VGGT_FILE, states, items, metadata))
    for name, target in LICENSES.items():
        (destination / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, destination / target)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    for path in prepare(args.source, args.destination):
        print(path)
