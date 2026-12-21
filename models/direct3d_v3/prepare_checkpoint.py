# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prepares the Direct3D-V3 checkpoints from the released files (wushuang98/Direct3D-V3-1.1: one FP32 file per stage, and
facebook/dinov3-vith16plus-pretrain-lvd1689m: FP32):
- direct3d_v3_bf16.safetensors: the three stages under stage512. / stage1024. / stage1536., in BF16 (upstream casts every weight to
  BF16 for inference), the decoder's modulation projection (rows (voxel, six modulations, channel)) split into adaLN_input (shift and
  scale of its first norm) and adaLN_output (gate, shift, scale, MLP gate), the halves its two passes read;
- dinov3_vith16plus/dinov3_vith16plus_lvd1689m_bf16.safetensors: the image encoder in BF16 (upstream runs it in BF16), without its
  unused mask token.
Tensors are converted one at a time and written as they come (bounded RAM), then checked against the casts of the sources.
Usage: python -m models.direct3d_v3.prepare_checkpoint <Direct3D-V3-1.1 folder> <DINOv3 ViT-H+ folder> <output folder> [--verify]"""
import argparse
import json
import os
import shutil
import struct

import torch
from safetensors import safe_open

LEVELS = (512, 1024, 1536)
VOXELS, MODULATIONS, CHANNELS = 512, 6, 4
DTYPE_NAMES = {torch.bfloat16: "BF16", torch.float32: "F32", torch.int64: "I64"}


def _decoder_modulation(key, tensor):
    """The split of a decoder block's modulation projection: [(new key, tensor)], else None for any other tensor."""
    if ".adaLN_modulation.1." not in key or not key.startswith("decoder."):
        return None
    rows = tensor.view(VOXELS, MODULATIONS, CHANNELS, *tensor.shape[1:])
    first, second = rows[:, :2].reshape(-1, *tensor.shape[1:]), rows[:, 2:].reshape(-1, *tensor.shape[1:])
    return [(key.replace(".adaLN_modulation.1.", ".adaLN_input."), first), (key.replace(".adaLN_modulation.1.", ".adaLN_output."), second)]


def _entries(sources):
    """[(output key, shape, fetch)] of sources [(path, prefix, skip keys)], fetch() returning the output tensor in BF16."""
    entries = []
    for path, prefix, skip in sources:
        with safe_open(path, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key in skip:
                    continue
                shape = tuple(reader.get_slice(key).get_shape())
                if ".adaLN_modulation.1." in key and key.startswith("decoder."):
                    parts = _decoder_modulation(key, torch.empty(shape, device="meta"))
                    for index, (new_key, part) in enumerate(parts):
                        entries.append((prefix + new_key, tuple(part.shape), (path, key, index)))
                else:
                    entries.append((prefix + key, shape, (path, key, None)))
    return entries


def _fetch(source, readers):
    path, key, part = source
    if path not in readers:
        readers.clear()
        readers[path] = safe_open(path, framework="pt", device="cpu")
    tensor = readers[path].get_tensor(key).to(torch.bfloat16)
    return tensor if part is None else _decoder_modulation(key, tensor)[part][1].contiguous()


def write_checkpoint(output, sources):
    """Streams the BF16 tensors of sources into a safetensors file at output."""
    entries = _entries(sources)
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for key, shape, _ in entries:
        size = torch.Size(shape).numel() * 2
        header[key] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    temp, readers = output + ".tmp", {}
    with open(temp, "wb") as writer:
        writer.write(struct.pack("<Q", len(encoded)))
        writer.write(encoded)
        for index, (key, shape, source) in enumerate(entries):
            tensor = _fetch(source, readers)
            assert tuple(tensor.shape) == shape, key
            writer.write(tensor.view(torch.int16).numpy().tobytes())
            if index % 100 == 0:
                print(f"{os.path.basename(output)}: {index + 1}/{len(entries)}", flush=True)
    readers.clear()
    os.replace(temp, output)
    print(f"Wrote {output} ({offset / 2 ** 30:.2f} GiB, {len(entries)} tensors)")


def verify_checkpoint(output, sources):
    """Every tensor of output equals the BF16 cast of its source (split rows included), and nothing is missing or added."""
    entries = _entries(sources)
    readers = {}
    with safe_open(output, framework="pt", device="cpu") as reader:
        keys = set(reader.keys())
        assert keys == {key for key, _, _ in entries}, sorted(keys ^ {key for key, _, _ in entries})[:10]
        for key, shape, source in entries:
            tensor = reader.get_tensor(key)
            assert tensor.dtype == torch.bfloat16 and tuple(tensor.shape) == shape, key
            assert torch.equal(tensor.view(torch.int16), _fetch(source, readers).view(torch.int16)), key
    readers.clear()
    print(f"Verified {output}: {len(entries)} tensors equal to the BF16 casts of the sources")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("direct3d")
    parser.add_argument("dinov3")
    parser.add_argument("output")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    stages = [(os.path.join(args.direct3d, f"shape_transformers_{level}", "model.safetensors"), f"stage{level}.", set()) for level in LEVELS]
    encoder = [(os.path.join(args.dinov3, "model.safetensors"), "", {"embeddings.mask_token"})]
    cascade_file = os.path.join(args.output, "direct3d_v3_bf16.safetensors")
    encoder_folder = os.path.join(args.output, "dinov3_vith16plus")
    encoder_file = os.path.join(encoder_folder, "dinov3_vith16plus_lvd1689m_bf16.safetensors")
    os.makedirs(encoder_folder, exist_ok=True)
    for output, sources in ((cascade_file, stages), (encoder_file, encoder)):
        if not os.path.isfile(output):
            write_checkpoint(output, sources)
        if args.verify:
            verify_checkpoint(output, sources)
    shutil.copyfile(os.path.join(args.dinov3, "LICENSE.md"), os.path.join(encoder_folder, "LICENSE_DINOv3.md"))


if __name__ == "__main__":
    main()
