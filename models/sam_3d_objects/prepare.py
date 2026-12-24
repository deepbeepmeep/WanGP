# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Pack the Meta mesh path and Ruicheng/moge-vitl for offline MMGP loading."""
import argparse
from pathlib import Path
import shutil

import torch
from safetensors.torch import save_file


def split(key, tensor):
    for fused, names in (("to_qkv", ("to_q", "to_k", "to_v")), ("to_kv", ("to_k", "to_v")), ("qkv", ("q", "k", "v"))):
        marker = "." + fused + "."
        if marker in key:
            return {key.replace(marker, "." + name + "."): t for name, t in zip(names, tensor.chunk(len(names)))}
    return {key: tensor}


def stream_key(key):
    parts = key.split(".")
    if parts[0] == "blocks" and parts[2] != "adaLN_modulation":
        stream = "shape"
        for name in ("shape", "6drotation_normalized"):
            if name in parts:
                parts.remove(name)
                stream = "shape" if name == "shape" else "pose"
        parts.insert(2, stream)
    return ".".join(parts)


def generator(state, stage):
    for name, tensor in state.items():
        key = name.removeprefix("_base_models.")
        if key.startswith("generator.reverse_fn.backbone."):
            key = stream_key(key.removeprefix("generator.reverse_fn.backbone."))
            yield stage + "." + key, tensor
        elif key.startswith("condition_embedder."):
            key = key.removeprefix("condition_embedder.")
            if ".backbone." in key:
                if stage == "ss" and key.startswith("module_list.0.backbone.norm."):
                    yield "norm." + key.split(".")[-1], tensor
                continue
            if key.startswith("module_list.2."):
                yield "points." + key.removeprefix("module_list.2."), tensor
            else:
                yield stage + "_condition." + key, tensor
        elif not key.startswith("decoder.") and name != "__mixhavior__":
            raise ValueError(name)


def prepare(src, root):
    def read(name):
        return torch.load(src / name, weights_only=True, map_location="cpu", mmap=True)

    def pack(name, entries, origin="facebook/sam-3d-objects"):
        weights = {}
        for key, tensor in entries:
            if tensor.is_floating_point():
                tensor = tensor.to(torch.bfloat16)
            weights.update(split(key, tensor))
        save_file(weights, str(root / (name + "_bf16.safetensors")), metadata={"source": origin, "format": "pt"})

    folder = root / "sam_3d_objects"
    folder.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(src / "LICENSE", folder / "LICENSE")
    pack("sam_3d_objects/moge_v1_vitl14", ((k, v) for k, v in read("moge.pt")["model"].items()
                                         if k not in ("backbone.mask_token", "image_mean", "image_std")), "Ruicheng/moge-vitl")
    for decoder in ("ss_decoder", "slat_decoder_mesh"):
        pack("sam_3d_objects/" + decoder, read(decoder + ".ckpt").items())
    pack("sam_3d_objects", (item for stage in ("ss", "slat")
                           for item in generator(read(stage + "_generator.ckpt")["state_dict"], stage)))


def convrot(root):
    from shared.convert.convrot import save_convrot_model
    from .conditioning import MoGe
    from .dit import Transformer
    with torch.device("meta"):
        models = {"sam_3d_objects": Transformer(), "sam_3d_objects/moge_v1_vitl14": MoGe()}
    for name, model in models.items():
        save_convrot_model(model, root / (name + "_bf16.safetensors"), root / (name + "_int8_convrot.safetensors"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--convrot", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.output)
    if args.convrot:
        convrot(args.output)
