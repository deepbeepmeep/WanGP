# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Repack the two official release directories into the WanGP checkpoint root.

python -m models.TTS.dots_tts.prepare EDIT_SNAPSHOT MF_SNAPSHOT CKPTS
Shared assets are read from Edit. Run WanGP --save-quantized --convrot --test for each acoustic model.
For the released LM ConvRot files the same exporter targeted llm.model.layers. and patch_encoder.encoder.layers.
The audio projections, EOS head, embeddings, normalization and codec remain BF16.
"""
import argparse
from pathlib import Path
import shutil

import numpy as np
import torch
from safetensors.torch import load_file, save_file, safe_open

REVISIONS = {
    "edit": ("dots-studio/dots.tts.edit", "bef1e97b4d942c62843b92c30a68961d1902b6ec"),
    "mf": ("dots-studio/dots.tts-mf", "c28105adc8228143392b4e346994ff613ee48a06"),
}


def write(path, weights, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.with_suffix(".tmp")
    save_file(weights, file, metadata={"source": "@".join(REVISIONS[source])})
    with safe_open(file, framework="pt") as saved:
        if set(saved.keys()) != set(weights):
            raise ValueError(f"Missing tensors in {file}")
        for key, tensor in weights.items():
            copy = saved.get_tensor(key)
            if copy.dtype != tensor.dtype or not torch.equal(copy, tensor):
                raise ValueError(f"Invalid tensor {key} in {file}")
        del copy
    file.replace(path)


def prepare(src, root, variant):
    stem = "dots_tts_" + variant
    tensors = load_file(src / "model.safetensors")
    # Training-only mask. The tying of llm.lm_head to embed_tokens needs no duplicate for hidden-state decoding.
    if variant == "edit":
        tensors.pop("input_mask_embedding")
    language = {k: tensors.pop(k) for k in tuple(tensors) if k.startswith(("llm.", "patch_encoder.", "eos_proj."))}
    if any(v.dtype != torch.bfloat16 for group in (language, tensors) for v in group.values()):
        raise ValueError("Unexpected core precision")
    write(root / (stem + "_bf16.safetensors"), tensors, variant)
    folder = root / "dots_tts_qwen2_5"
    write(folder / (stem + "_lm_bf16.safetensors"), language, variant)
    # The MF release serializes its latent moments as NumPy arrays.
    with torch.serialization.safe_globals([(np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
                                           np.ndarray, np.dtype, type(np.dtype("float32")), type(np.dtype("float64"))]):
        moments = torch.load(src / "latent_stats.pt", weights_only=True, map_location="cpu")
    write(root / "dots_tts" / (variant + "_stats.safetensors"),
          {key: torch.as_tensor(moments[key]).float() for key in ("mean", "var")}, variant)
    if variant == "edit":
        shutil.copyfile(src / "tokenizer.json", folder / "tokenizer.json")
    elif (folder / "tokenizer.json").read_bytes() != (src / "tokenizer.json").read_bytes():
        raise ValueError("Mismatched tokenizers")


def prepare_audio(src, root):
    speaker = load_file(src / "speaker_encoder.safetensors")
    speaker.pop("resample.kernel")  # torchaudio 48 -> 16 kHz, before the filterbank
    write(root / "dots_tts/speaker.safetensors",
          {k.removeprefix("model."): v.bfloat16() if v.is_floating_point() else v for k, v in speaker.items()}, "edit")
    state = load_file(src / "vocoder.safetensors")
    for key in list(state):
        if key.endswith(".weight_g"):
            prefix = key[:-2]
            state[prefix] = torch._weight_norm(state.pop(prefix + "_v"), state.pop(key), 0)
    write(root / "dots_tts/audio_vae.safetensors", {k: v.bfloat16() for k, v in state.items()}, "edit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("edit", "mf", "root"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for variant in REVISIONS:
        prepare(getattr(args, variant), args.root, variant)
    prepare_audio(args.edit, args.root)
