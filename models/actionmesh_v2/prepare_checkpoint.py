# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prepares the ActionMeshV2 checkpoints from the released FP32 files (facebook/ActionMeshV2: motion_diffusion_model.safetensors and
mesh_decoupler.safetensors; the TripoSG VAE, whose encoder reads the mesh):
- actionmesh_v2_bf16.safetensors: the motion model in BF16, without the identity projection of Gaussian splats (identity_maps.gaussians);
- actionmesh_v2/actionmesh_v2_mesh_decoupler_bf16.safetensors: the mesh decoupler in BF16, its fused qkv rows split in q, k and v;
- triposg/triposg_vae_encoder_fp16.safetensors: the VAE encoder in FP16, the rows of its q / k / v projections in the order of their heads
  (upstream reads the concatenated projections as heads x parts x head size), as in WanGP's TripoSG checkpoints.
Tensors are converted one group at a time and written as they come (bounded RAM), then checked against the casts of the sources.
Usage: python -m models.actionmesh_v2.prepare_checkpoint <source folder> <output folder> [--only motion decoupler encoder] [--verify]"""
import argparse
import json
import os
import shutil
import struct

import torch
from safetensors import safe_open

ENCODER_HEADS = 8
DTYPE_NAMES = {torch.bfloat16: "BF16", torch.float16: "F16"}


def _motion(key):
    if key.startswith("identity_maps.gaussians."):
        return None
    return [(key.replace("identity_maps.mesh.", "identity_map."), [key], lambda tensors: tensors[0])]


def _decoupler(key):
    if not key.endswith(".qkv.weight"):
        return [(key, [key], lambda tensors: tensors[0])]
    return [(key.replace(".qkv.", f".{name}."), [key], lambda tensors, part=part: tensors[0].chunk(3)[part]) for part, name in enumerate(("to_q", "to_k", "to_v"))]


def _head_rows(tensors, part):
    """The rows of one part of projections concatenated by rows and read as heads x parts x head size."""
    weight = torch.cat(tensors)
    return weight.reshape(ENCODER_HEADS, len(tensors), -1, weight.shape[1])[:, part].reshape(-1, weight.shape[1])


def _encoder(key):
    if not key.startswith(("encoder.", "quant.")):
        return None  # the decoder: WanGP's TripoSG checkpoint
    output = key.removeprefix("encoder.")
    for attention, names in ((".attn1.", ("to_q", "to_k", "to_v")), (".attn2.", ("to_k", "to_v"))):
        for part, name in enumerate(names):
            if key.endswith(f"{attention}{name}.weight"):
                prefix = key[:-len(f"{name}.weight")]
                return [(output, [f"{prefix}{one}.weight" for one in names], lambda tensors, part=part: _head_rows(tensors, part))]
    return [(output, [key], lambda tensors: tensors[0])]


# name: (source file, output file, dtype, conversion of a source key to [(output key, source keys, function of their tensors)] or None to drop it)
CHECKPOINTS = {
    "motion": ("motion_diffusion_model.safetensors", "actionmesh_v2_bf16.safetensors", torch.bfloat16, _motion),
    "decoupler": ("mesh_decoupler.safetensors", "actionmesh_v2/actionmesh_v2_mesh_decoupler_bf16.safetensors", torch.bfloat16, _decoupler),
    "encoder": ("triposg_vae.safetensors", "triposg/triposg_vae_encoder_fp16.safetensors", torch.float16, _encoder),
}


def _entries(reader, convert):
    return [entry for key in reader.keys() for entry in convert(key) or []]


def _fetch(reader, entry, dtype):
    tensor = entry[2]([reader.get_tensor(key) for key in entry[1]]).to(dtype).contiguous()
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{entry[0]}: non-finite values in {dtype}")
    return tensor


def write_checkpoint(source, output, dtype, convert):
    """Streams the converted tensors of source into a safetensors file at output."""
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with safe_open(source, framework="pt", device="cpu") as reader:
        shapes = {key: reader.get_slice(key).get_shape() for key in reader.keys()}
        entries = _entries(reader, convert)
        header, offset = {"__metadata__": {"format": "pt"}}, 0
        for key, sources, function in entries:
            shape = list(function([torch.empty(shapes[one], device="meta") for one in sources]).shape)
            size = torch.Size(shape).numel() * 2
            header[key] = {"dtype": DTYPE_NAMES[dtype], "shape": shape, "data_offsets": [offset, offset + size]}
            offset += size
        encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
        encoded += b" " * (-len(encoded) % 8)
        with open(output + ".tmp", "wb") as writer:
            writer.write(struct.pack("<Q", len(encoded)))
            writer.write(encoded)
            for entry in entries:
                writer.write(_fetch(reader, entry, dtype).view(torch.int16).numpy().tobytes())
    os.replace(output + ".tmp", output)
    print(f"Wrote {output} ({offset / 2 ** 30:.2f} GiB, {len(entries)} tensors)", flush=True)


def verify_checkpoint(source, output, dtype, convert):
    """Every tensor of output equals the conversion of its source, and nothing is missing or added."""
    with safe_open(source, framework="pt", device="cpu") as reader, safe_open(output, framework="pt", device="cpu") as written:
        entries = _entries(reader, convert)
        assert set(written.keys()) == {key for key, _, _ in entries}
        for entry in entries:
            tensor = written.get_tensor(entry[0])
            assert tensor.dtype == dtype and torch.equal(tensor.view(torch.int16), _fetch(reader, entry, dtype).view(torch.int16)), entry[0]
    print(f"Verified {output}: {len(entries)} tensors equal to the conversions of the source", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--only", nargs="*", choices=list(CHECKPOINTS), default=list(CHECKPOINTS))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name in args.only:
        source, output, dtype, convert = CHECKPOINTS[name]
        source, output = os.path.join(args.source, source), os.path.join(args.output, output)
        if not os.path.isfile(output):
            write_checkpoint(source, output, dtype, convert)
        if args.verify:
            verify_checkpoint(source, output, dtype, convert)
    if "decoupler" in args.only:
        shutil.copyfile(os.path.join(os.path.dirname(__file__), "LICENSE"), os.path.join(args.output, "actionmesh_v2", "LICENSE"))


if __name__ == "__main__":
    main()
