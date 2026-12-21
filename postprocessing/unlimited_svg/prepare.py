# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prepare the WanGP files of Unlimited-SVG (Baidu, MIT) from its released checkpoint (baidu/Unlimited-SVG, one BF16 safetensors file).

python -m postprocessing.unlimited_svg.prepare --source DIR --output DIR [--parts vision,lm,experts,lm_int8,assets]

- vision: DeepEncoder (SAM ViT-B, CLIP-L, projector, row and view separators), "model." dropped from the names, payloads unchanged (BF16).
- lm: the DeepSeek-V2 decoder without its routed experts (embeddings, attention, dense and shared MLPs, routers, norms, head), names and
  payloads unchanged (BF16).
- experts: the routed experts of the MoE layers as MMGP expert banks (w13 = gate then up rows, w2 = down rows, [experts, out, in]): a ConvRot
  rotation of each group of 64 input columns, then INT8 with a float32 scale per row.
- lm_int8: the decoder's tower linears in INT8 ConvRot (the shared exporter, from the prepared lm file; routers stay unquantized).
- assets: tokenizer, configuration and license, in the unlimited_svg subfolder of the output.
Payloads copied unchanged are verified against the source."""
import argparse
import json
from pathlib import Path
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import ASSET_FOLDER, EXPERTS_FILE, LM_FILE, LM_INT8_FILE, VISION_FILE

SOURCE_FILE = "model-00001-of-000001.safetensors"
ROTATION = 64
ASSETS = {"tokenizer.json": "tokenizer.json", "tokenizer_config.json": "tokenizer_config.json", "special_tokens_map.json": "special_tokens_map.json",
          "config.json": "config.json", "LICENSE": "LICENSE-UNLIMITED-SVG"}
VISION_PREFIXES = ("model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_seperator")
EXPERT_KEY = re.compile(r"(model\.layers\.\d+\.mlp\.experts\.)(\d+)\.(gate|up|down)_proj\.weight$")


def _copy(source, keys, rename, output):
    tensors = {rename(key): source.get_tensor(key) for key in keys}
    save_file(tensors, str(output), metadata={"format": "pt"})
    with safe_open(str(output), framework="pt") as written:
        for key in keys:
            if not torch.equal(written.get_tensor(rename(key)), source.get_tensor(key)):
                raise ValueError(f"Copied payload differs: {key}")
    print(f"{output.name}: {len(keys)} tensors, payloads verified", flush=True)


def _hadamard(n):
    from shared.qtypes.int8_convrot import _regular_hadamard
    return _regular_hadamard(n, torch.device("cpu"), torch.float32)


def _rotated(weight, h):
    # ConvRot: W' = W @ H by groups of input columns (H symmetric orthogonal); the bank rotates its activations by H at run time
    cols = weight.shape[-1]
    return torch.matmul(weight.float().reshape(*weight.shape[:-1], cols // h.shape[0], h.shape[0]), h).reshape(weight.shape)


def _quantize_int8(weight):
    scale = weight.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127
    return torch.round(weight / scale).clamp(-127, 127).to(torch.int8), scale


def _experts(source, output):
    h, banks, tensors, errors = _hadamard(ROTATION), {}, {}, []
    for key in source.keys():
        if (match := EXPERT_KEY.match(key)) is not None:
            banks.setdefault(match.group(1), set()).add(int(match.group(2)))
    for prefix, experts in sorted(banks.items(), key=lambda item: int(item[0].split(".")[2])):
        count = len(experts)
        for which, parts in (("w13", ("gate", "up")), ("w2", ("down",))):
            weight = torch.stack([torch.cat([source.get_tensor(f"{prefix}{index}.{part}_proj.weight") for part in parts]) for index in range(count)])
            values, scales = _quantize_int8(_rotated(weight, h))
            restored = _rotated(values.float() * scales, h)  # H @ H = I: back to the unrotated weights
            errors.append(((restored - weight.float()).norm() / weight.float().norm()).item())
            tensors[f"{prefix}{which}_weight"], tensors[f"{prefix}{which}_scales"] = values, scales
        tensors[f"{prefix}convrot_group_size"] = torch.tensor(ROTATION, dtype=torch.int64)
    save_file(tensors, str(output), metadata={"format": "unlimited_svg_experts_int8", "convrot_group_size": str(ROTATION)})
    print(f"{output.name}: {len(banks)} banks, relative error mean {sum(errors) / len(errors):.4f}, max {max(errors):.4f}", flush=True)


def _lm_int8(output):
    from shared.convert.convrot import save_convrot_model
    from shared.llm_engines.lmgp.models.deepseek_v2 import DeepseekV2ForCausalLM
    from .pipeline import lm_config
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    with torch.device("meta"):  # the exporter reads the modules' layout; the payloads come from the prepared file
        model = DeepseekV2ForCausalLM(lm_config(config))
    save_convrot_model(model, str(output / LM_FILE), str(output / LM_INT8_FILE), verboseLevel=1, prefixes=("model.layers.",))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="folder of the released checkpoint")
    parser.add_argument("--output", required=True, help="checkpoint root (files go to its unlimited_svg subfolder)")
    parser.add_argument("--parts", default="vision,lm,experts,assets,lm_int8")
    args = parser.parse_args()
    source_dir, output = Path(args.source), Path(args.output) / ASSET_FOLDER
    output.mkdir(parents=True, exist_ok=True)
    parts = set(args.parts.split(","))
    with safe_open(str(source_dir / SOURCE_FILE), framework="pt") as source:
        keys = list(source.keys())
        if "vision" in parts:
            _copy(source, [key for key in keys if key.startswith(VISION_PREFIXES)], lambda key: key[len("model."):], output / VISION_FILE)
        if "lm" in parts:
            _copy(source, [key for key in keys if not key.startswith(VISION_PREFIXES) and EXPERT_KEY.match(key) is None], lambda key: key, output / LM_FILE)
        if "experts" in parts:
            _experts(source, output / EXPERTS_FILE)
    if "assets" in parts:
        for name, target in ASSETS.items():
            shutil.copyfile(source_dir / name, output / target)
    if "lm_int8" in parts:
        _lm_int8(output)


if __name__ == "__main__":
    main()
