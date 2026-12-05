# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prepare the two release-specific BF16 files of Ming Image 0.2 Design-Layer.

python -m models.ming_image.prepare_design_layer_02 SCRATCH CHECKPOINT_ROOT [--transformer-root ROOT]

Only the transformer, connector and MLP differ from the existing Ming files; the
Bailing core, vision tower, tokenizer, VAE and configs are shared. The FP32 source
shards are downloaded one at a time at the pinned revision, checked against their
SHA-256, cast to BF16 into the target, read back and compared, then deleted, so
the full FP32 source never has to fit on disk.
"""
import argparse
import hashlib
import json
import math
import struct
import urllib.request
from pathlib import Path

import torch
from safetensors import safe_open

from .split_encoder_checkpoints import read_header


REPO = "inclusionAI/Ming-Image-0.2-Design-Layer"
REVISION = "8cee63bf56703672f8a3a3b0a92fb34b9424d1ec"
CHUNK_BYTES = 16 * 1024 * 1024
SOURCE_SHA256 = {
    "transformer/diffusion_pytorch_model-00001-of-00009.safetensors": "9139db9f5ccc5f6ee91054f20879a0b4f7c09cb01a5e344372ab799454c5eacd",
    "transformer/diffusion_pytorch_model-00002-of-00009.safetensors": "60c176ddaa5c1cd41008e8e27ab3cc253bc2f54b4c7eda66e01930b7b1a786f6",
    "transformer/diffusion_pytorch_model-00003-of-00009.safetensors": "74b8fd40639a1d49efe9269690937b50acfce75d5e864b93bef202c4280550fe",
    "transformer/diffusion_pytorch_model-00004-of-00009.safetensors": "484c3a80c116b9e0ce025593c180064a558b9f9f445fc6efa43b3d26c6f54f68",
    "transformer/diffusion_pytorch_model-00005-of-00009.safetensors": "2384d224c27c92bab96cd4a12080770174696febf280979b4a6b910ae56ef706",
    "transformer/diffusion_pytorch_model-00006-of-00009.safetensors": "6a91e422aa0abb74b01a8bb2bb79cff25ce6aaf820d3393df74a7368fa60edf0",
    "transformer/diffusion_pytorch_model-00007-of-00009.safetensors": "96db15f1e82a05e4a2805e6e472bf3f3ee4d909a60f9884841e5a40f46d197f1",
    "transformer/diffusion_pytorch_model-00008-of-00009.safetensors": "89e29dd1b4b02273e8328012cdf2d83b77c0c6f1fcc2801f2f1890586ad96ece",
    "transformer/diffusion_pytorch_model-00009-of-00009.safetensors": "81b5c5135f207159121289bbeb9ff44590508cf23490013f25125756dcfca63c",
    "connector/model-00001-of-00002.safetensors": "a17ef93feb9660c1e2f1f4a9cea09a2ecd88988c99723ba421a4d45b867fd6b3",
    "connector/model-00002-of-00002.safetensors": "a3fe187808c4b0f13384eae774eb6d5a1f8a78df4a83cc42fe6846c132db1b6d",
    "mlp/model.safetensors": "48659b9fbf1436b91b615cce2d71ba1c6ab20fee65a14654e03a7498515e7f44",
}


def _url(name):
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"


def _remote_header(name):
    head = urllib.request.urlopen(urllib.request.Request(_url(name), headers={"Range": "bytes=0-7"})).read()
    size = struct.unpack("<Q", head)[0]
    data = urllib.request.urlopen(urllib.request.Request(_url(name), headers={"Range": f"bytes=8-{7 + size}"})).read()
    entries = json.loads(data)
    entries.pop("__metadata__", None)
    return entries


def _download(name, scratch):
    path = scratch / name
    path.parent.mkdir(parents=True, exist_ok=True)
    digest, size, total = hashlib.sha256(), 0, None
    with path.open("wb") as writer:
        # Resume an interrupted transfer from the received size; the hash check below covers the whole file.
        for attempt in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(_url(name), headers={"Range": f"bytes={size}-"})) as reader:
                    total = size + int(reader.headers["Content-Length"])
                    for chunk in iter(lambda: reader.read(CHUNK_BYTES), b""):
                        digest.update(chunk)
                        writer.write(chunk)
                        size += len(chunk)
            except OSError as error:
                print(f"Download of {name} interrupted at {size:,} bytes: {error}", flush=True)
            if size == total:
                break
    if digest.hexdigest() != SOURCE_SHA256[name]:
        path.unlink()
        raise ValueError(f"Source file does not match {REVISION}: {name}")
    return path


def prepare(scratch, groups, target):
    header = {"__metadata__": {"source": REPO, "source_revision": REVISION}}
    sources, offset = [], 0
    for component, prefix in groups:
        for name in SOURCE_SHA256:
            if name.split("/")[0] != component:
                continue
            entries = _remote_header(name)
            if component == "connector":
                # The Bailing core owns input tokenization. The connector consumes embeddings directly.
                entries.pop("model.embed_tokens.weight", None)
            entries = sorted(entries.items(), key=lambda item: item[1]["data_offsets"][0])
            for key, entry in entries:
                if prefix + key in header or entry["dtype"] != "F32":
                    raise ValueError(f"Unexpected key or dtype in {name}: {key}")
                end = offset + math.prod(entry["shape"]) * 2
                header[prefix + key] = {"dtype": "BF16", "shape": entry["shape"], "data_offsets": [offset, end]}
                offset = end
            sources.append((name, prefix, entries))
    if target.exists():
        actual, base = read_header(target)
        if header != actual or target.stat().st_size != base + offset:
            raise ValueError(f"Existing checkpoint differs from the expected layout: {target}")
        print(f"Already prepared: {target}", flush=True)
        return
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    candidate = target.with_name(target.name + ".partial")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    try:
        with candidate.open("w+b") as output:
            output.write(len(encoded).to_bytes(8, "little"))
            output.write(encoded)
            for name, prefix, entries in sources:
                path = _download(name, scratch)
                start_position = output.tell()
                for verify in (False, True):
                    output.seek(start_position)
                    with safe_open(path, framework="pt", device="cpu") as src:
                        for key, entry in entries:
                            tensor = src.get_slice(key)
                            rows = max(1, CHUNK_BYTES // (4 * math.prod(entry["shape"][1:])))
                            for start in range(0, entry["shape"][0], rows):
                                data = tensor[start:start + rows].to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
                                if not verify:
                                    output.write(data)
                                elif output.read(len(data)) != data:
                                    raise ValueError(f"Tensor data differs: {prefix}{key} at row {start}")
                    output.flush()
                path.unlink()
                print(f"Converted and verified {name}", flush=True)
        actual, base = read_header(candidate)
        if header != actual or candidate.stat().st_size != base + offset:
            raise ValueError(f"Checkpoint header or length differs: {candidate}")
        candidate.replace(target)
    finally:
        candidate.unlink(missing_ok=True)
    print(f"Verified {target} ({len(header) - 1} tensors, {offset:,} bytes)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--transformer-root", type=Path, help="another checkpoint root for the 12.3 GB transformer")
    args = parser.parse_args()
    prepare(args.scratch, [("connector", "connector."), ("mlp", "")], args.root / "ming_image_layer" / "conditioning_0_2_bf16.safetensors")
    prepare(args.scratch, [("transformer", "transformer.")], (args.transformer_root or args.root) / "Ming-Image-0.2-Design-Layer_bf16.safetensors")
