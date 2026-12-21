# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prepare inference files from apple/FLiTo (v1.0) and Meta's dinov2_vitl14_reg4_pretrain.pth.

Run python -m models.flito.prepare SOURCE_DIRECTORY CHECKPOINT_DIRECTORY --convrot
with all four flito_*.ckpt generators, lito_new_ft_voxel.ckpt, lito_ovoxel_head.ckpt and
the DINOv2 file together in the source directory. Omit --convrot for BF16 only.
"""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MEAN_FLOW = ("flito_1step", "flito_4step_mfinit")
GENERATORS = (*MEAN_FLOW, "flito_4step_dmdinit", "flito_teacher_fm")


def extract(state, prefix):
    return {name[len(prefix):]: tensor for name, tensor in state.items() if name.startswith(prefix)}


def vision(state):
    # Register variant of the DINOv2-L layout used by WanGP. No masks or final norm at the four intermediate taps.
    result = {}
    for key, value in state.items():
        if key in ("mask_token", "norm.weight", "norm.bias"):
            continue
        key = {"pos_embed": "embeddings.position_embeddings", "cls_token": "embeddings.cls_token"}.get(key, key)
        key = key.replace("patch_embed.proj.", "embeddings.patch_embeddings.projection.").replace("blocks.", "layer.")
        key = key.replace("attn.proj.", "attention.output.dense.").replace("ls1.gamma", "layer_scale1.lambda1").replace("ls2.gamma", "layer_scale2.lambda1")
        if "attn.qkv" in key:
            for proj, part in zip(("query", "key", "value"), value.chunk(3)):
                result[key.replace("attn.qkv", "attention.attention." + proj)] = part
        else:
            result[key] = value
    return result


def pack(root, name, state, source):
    dest = root / (name + "_bf16.safetensors")
    dest.parent.mkdir(exist_ok=True, parents=True)
    metadata = {"source": source, "changes": "Inference subset, BF16 weights, native precision for frequencies and latent statistics"}
    if source.startswith("apple/"):
        metadata["license"] = "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement."

    def cast(k, v):
        return v if k.endswith((".freq_bands", ".freqs", "_mean", "_std")) else v.bfloat16()

    if not dest.exists():
        save_file({k: cast(k, v) for k, v in state.items()}, str(dest), metadata=metadata)
    with safe_open(str(dest), framework="pt") as f:
        assert set(f.keys()) == set(state)
        for k, v in state.items():
            ref = cast(k, v)
            assert f.get_tensor(k).dtype == ref.dtype and torch.equal(f.get_tensor(k), ref), k
    print(name, len(state), dest.stat().st_size, flush=True)


def prepare(src, root):
    def checkpoint(name):
        return torch.load(src / (name + ".ckpt"), mmap=True, weights_only=True, map_location="cpu")["state_dict"]

    pack(root, "flito/dinov2_vitl14_reg", vision(torch.load(src / "dinov2_vitl14_reg4_pretrain.pth", weights_only=True, map_location="cpu")),
         "facebookresearch/dinov2 dinov2_vitl14_reg4_pretrain.pth")
    for name in GENERATORS:
        sd = checkpoint(name)
        stage = extract(sd, "velocity_estimator_ema.module.")
        stage.update({"patch_encoder." + k: v for k, v in extract(sd, "patch_encoder.").items()})
        pack(root, name, stage, "apple/FLiTo " + name)
        if name == "flito_1step":
            for key in ("voxel_decoder", "gs_decoder"):
                pack(root, "flito/lito_" + key, extract(sd, "pretrained_tokenizer." + key + "."), "apple/FLiTo " + name)
        del stage, sd
    pack(root, "flito/lito_mesh_voxel_decoder", extract(checkpoint("lito_new_ft_voxel"), "voxel_decoder."), "apple/FLiTo lito_new_ft_voxel")
    pack(root, "flito/lito_ovoxel_head", {k.removeprefix("ovoxel_decoder."): v for k, v in checkpoint("lito_ovoxel_head").items()}, "apple/FLiTo lito_ovoxel_head")


def prepare_convrot(root):
    from shared.convert.convrot import save_convrot_model
    from .transformer import Dino, Generator

    with torch.device("meta"):
        models = {"flito/dinov2_vitl14_reg": Dino(), **{name: Generator(name in MEAN_FLOW) for name in GENERATORS}}
    for name, model in models.items():
        source = root / (name + "_bf16.safetensors")
        dest = root / (name + "_int8_convrot.safetensors")
        if not dest.exists():
            save_convrot_model(model, source, dest)
        with safe_open(str(dest), framework="pt") as f:
            assert f.metadata()["quantization_format"] == "int8_convrot" and f.metadata()["convrot_format"] == "comfy_quant_v1"
            assert any(k.endswith(".comfy_quant") for k in f.keys())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--convrot", action="store_true", help="Also prepare INT8 ConvRot generators and image encoder")
    args = parser.parse_args()
    prepare(args.source, args.output)
    if args.convrot:
        prepare_convrot(args.output)
