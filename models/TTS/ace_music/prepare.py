# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""CPU repack of the official ACE-Music/ACE-Music-V1-Flash snapshot into WanGP's native layouts.

python -m models.TTS.ace_music.prepare <snapshot> <checkpoint_root> [--convrot]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
from safetensors import safe_open
from tqdm import tqdm

REVISION = "5d871e92f030e22ff9f2f8b1c61c78ffc7de6549"
LM_NAMES = {
    'embed_tokens': 'token_embd',
    'norm': 'output_norm',
    'final_norm': 'output_norm',
    'input_layernorm': 'attn_norm',
    'post_attention_layernorm': 'post_attention_norm',
    'mlp.gate_proj': 'ffn_gate',
    'mlp.up_proj': 'ffn_up',
    'mlp.down_proj': 'ffn_down',
    'linear_attn.A_log': 'ssm_a',
    'linear_attn.dt_bias': 'ssm_dt',
    'linear_attn.in_proj_a': 'ssm_alpha',
    'linear_attn.in_proj_b': 'ssm_beta',
    'linear_attn.in_proj_z': 'attn_gate',
    'linear_attn.in_proj_qkv': 'attn_qkv',
    'linear_attn.out_proj': 'ssm_out',
    'linear_attn.conv1d': 'ssm_conv1d',
    'linear_attn.norm': 'ssm_norm',
    'self_attn.q_proj': 'attn_q',
    'self_attn.k_proj': 'attn_k',
    'self_attn.v_proj': 'attn_v',
    'self_attn.o_proj': 'attn_output',
    'self_attn.q_norm': 'attn_q_norm',
    'self_attn.k_norm': 'attn_k_norm',
}


def convert(stage, name, tensor):
    if stage == "lm":
        path = name.removeprefix("model.language_model.")
        prefix = ""
        if path.startswith("layers."):
            _, layer, path = path.split(".", 2)
            prefix = f"blk.{layer}."
        module = LM_NAMES[path.removesuffix(".weight")]
        # Qwen RMSNorm stores the offset. Gated RMSNorm already stores the multiplier.
        if module in ("attn_norm", "post_attention_norm", "attn_q_norm", "attn_k_norm", "output_norm"):
            tensor = tensor + 1
        name = prefix + module + (".weight" if path.endswith(".weight") else "")
    elif stage == "loop":
        name = "injection." + name
    elif stage == "dit":
        if name.endswith(".self_attn.q_proj.weight"):
            query, gate = tensor.unflatten(0, (8, 2, 256)).unbind(1)
            yield name.replace("q_proj", "gate_proj"), gate.flatten(0, 1)
            tensor = query.flatten(0, 1)
        elif name == "model.proj_in.weight":
            tensor = tensor.squeeze(-1)
        elif name == "model.proj_out.weight":
            tensor = tensor.squeeze(-1).T
    elif stage == "decoder":
        if tensor.ndim == 2:
            tensor = tensor.reshape(*tensor.shape, 1) if name.startswith("bottleneck_block.") else tensor.reshape(*tensor.shape, 1, 1)
        elif tensor.ndim == 4:
            tensor = tensor.permute(3, 0, 1, 2) if name.endswith("transposed_conv.weight") else tensor.permute(0, 3, 1, 2)
        tensor = tensor.bfloat16()
    yield name, tensor.contiguous()


def tensors(sources):
    for stage, source in sources:
        with safe_open(str(source), framework="pt", device="cpu") as reader:
            for name in reader.keys():
                yield from convert(stage, name, reader.get_tensor(name))


def repack(target, *sources):
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(source="ACE-Music/ACE-Music-V1-Flash", revision=REVISION, license="ACE Music v1 Flash Community License Agreement",
                    modifications="WanGP native layout, folded LM norm offsets, split acoustic query gates and BF16 decoder as applicable")
    header = {"__metadata__": metadata}
    offset = 0
    for name, value in tensors(sources):
        assert name not in header
        end = offset + value.nbytes
        header[name] = dict(dtype={torch.bfloat16: "BF16", torch.float32: "F32"}[value.dtype], shape=list(value.shape), data_offsets=[offset, end])
        offset = end
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    pending = target.with_suffix(".pending")
    with pending.open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        for name, value in tensors(sources):
            stream.write(memoryview(value.reshape(-1).view(torch.uint8).numpy()))
    with safe_open(str(pending), framework="pt", device="cpu") as reader:
        assert set(reader.keys()) == set(header) - {"__metadata__"}
        for name, expected in tensors(sources):
            actual = reader.get_tensor(name)
            assert actual.dtype == expected.dtype and torch.equal(actual, expected), name
        del actual
    pending.replace(target)
    tqdm.write(f"Verified {target.name} ({len(header) - 1} tensors)")


def prepare(src, root):
    folder, lm = root / "ace_music", root / "ACE_Music_Flash_LM"
    folder.mkdir(parents=True, exist_ok=True)
    lm.mkdir(parents=True, exist_ok=True)
    for name in ("LICENSE", "LICENSE-APACHE-2.0.txt"):
        shutil.copyfile(src / name, folder / name)
    shutil.copyfile(Path(__file__).with_name("NOTICE"), folder / "NOTICE")
    shutil.copyfile(src / "lm/tokenizer.json", lm / "tokenizer.json")
    shutil.copyfile(src / "dit/tokenizer/tokenizer.json", folder / "tokenizer.json")
    repack(lm / "ACE_Music_Flash_LM_bf16.safetensors", ("lm", src / "lm/model.safetensors"), ("loop", src / "lm/loop/weights.safetensors"))
    repack(folder / "ACE_Music_Flash_Decoder_bf16.safetensors", ("decoder", src / "decoder/weights.safetensors"))
    repack(root / "ACE_Music_Flash_DiT_bf16.safetensors", ("dit", src / "dit/weights.safetensors"))


def prepare_convrot(root):
    from shared.convert.convrot import save_convrot_model
    from shared.llm_engines.lmgp.vllm_support import LMFeatures
    from .acoustic import Acoustic
    from .lm import FlashLM

    spec = json.loads(Path(__file__).with_name("ace_music_v1_flash.json").read_text())
    with torch.device("meta"):
        # Select the 24 stored LM layers, before the second visit is inserted.
        lm = FlashLM(spec, LMFeatures(False, False, False))
        acoustic = Acoustic(spec)
    for model, base in ((lm, root / "ACE_Music_Flash_LM/ACE_Music_Flash_LM"), (acoustic, root / "ACE_Music_Flash_DiT")):
        save_convrot_model(model, f"{base}_bf16.safetensors", f"{base}_int8_convrot.safetensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("--convrot", action="store_true", help="Also prepare the two INT8 ConvRot checkpoints on CPU.")
    args = parser.parse_args()
    prepare(args.snapshot, args.checkpoint_root)
    if args.convrot:
        prepare_convrot(args.checkpoint_root)
