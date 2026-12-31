# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""DiffSynth Avatar-Mini adapters. The released QKV rows are [head, projection, channel].
WanGP splits the three streams after loading and stores Q and K in split-half rotary order.
"""
import torch
from torch import nn
from torch.nn import functional as F

from shared.utils.lora_mapping import convert_lora_keys
from .avatar_pdd import Residual, VideoDeltas
from .rotary import ROPE_ORDER


def _targets(model):
    """Released module -> live projections. Only K and V survive in the last conditioning blocks."""
    for stream, tower in (("x", "vidu_blocks"), ("a", "audio_blocks"), ("c", "caption_blocks")):
        blocks = getattr(model, tower)
        for i in range(len(blocks)):
            src = f"vidu_blocks.{i}."
            dst = f"{tower}.{i}."
            attention = dst + ("self_attention." if stream == "x" else "")
            prefix = "" if stream == "x" else stream + "_"
            last = stream != "x" and i == len(blocks) - 1
            yield src + f"self_attention.{stream}_qkv", tuple(
                None if last and p == "q" else attention + prefix + p + "_proj" for p in "qkv")
            if stream != "c" or not last:
                yield src + f"self_attention.{stream}_proj", (None if last else attention + stream + "_proj",)
                for fc in ("linear_fc1", "linear_fc2"):
                    yield src + stream + "_mlp." + fc, (None if last else dst + stream + "_mlp." + fc,)


def convert(model, state_dict):
    targets = dict(_targets(model))
    names = set(dict(model.named_modules()))
    mapped = convert_lora_keys(state_dict, names.union(targets))
    out = {}
    for key, tensor in mapped.items():
        name, _, suffix = key.removeprefix("diffusion_model.").rpartition(".")
        if suffix == "weight":
            name, _, kind = name.rpartition(".")
            suffix = kind + ".weight"
        if name not in targets or suffix not in ("lora_A.weight", "lora_B.weight", "alpha"):
            out[key] = tensor
            continue
        layers = targets[name]
        fused = len(layers) == 3 and suffix == "lora_B.weight"
        if fused:
            if tensor.ndim != 2 or tensor.shape[0] != 3 * model.hidden:
                raise ValueError(f"Invalid Avatar QKV LoRA shape for {name}")
            heads = tensor.view(model.num_heads, 3, model.head_dim, -1)
        for index, layer in enumerate(layers):
            if layer is None:
                continue
            value = tensor
            if fused:
                value = heads[:, index]
                if index != 2:
                    value = value[:, ROPE_ORDER]
                value = value.reshape(model.hidden, -1).contiguous()
            destination = f"diffusion_model.{layer}.{suffix}"
            if destination in out:
                raise ValueError(f"Duplicate Avatar LoRA target {layer}")
            out[destination] = value
    return out


class PoseDeltas(VideoDeltas):
    """Fixed at load like PDD. Keep the low-rank weights with each block, so the original
    mapped transformer stays read-only and reduced-precision weights need no second quantization."""
    def reduce_qkv(self, x):
        # Only the 64-channel product needs to survive preparation of the base input.
        return F.linear(x, self.down)

    def add_qkv(self, low, projections):
        for out, up in zip(projections, self.up):
            out.addmm_(low, up.T)


def install_pose_adapter(model, state_dict):
    data = convert(model, state_dict)
    pending = []

    def factors(path):
        prefix = "diffusion_model." + path
        layer = model.get_submodule(path)
        down = data.pop(prefix + ".lora_A.weight", None)
        up = data.pop(prefix + ".lora_B.weight", None)
        if (down is None or up is None or down.shape != (64, layer.in_features) or up.shape != (layer.out_features, 64)
                or down.dtype != torch.bfloat16 or up.dtype != torch.bfloat16):
            raise ValueError(f"Invalid Live VTuber adapter for {path}")
        return down, up

    for stream, tower in (("x", "vidu_blocks"), ("a", "audio_blocks"), ("c", "caption_blocks")):
        for i, block in enumerate(getattr(model, tower)):
            base = f"{tower}.{i}."
            owner = block.self_attention if stream == "x" else block
            prefix = base + ("self_attention." if stream == "x" else stream + "_")
            # Audio and caption attend() always project K and V first.
            order = "qkv" if stream == "x" else ("kvq" if getattr(block, stream + "_proj") is not None else "kv")
            pairs = [factors(prefix + p + "_proj") for p in order]
            if any(down is not pairs[0][0] for down, up in pairs):
                raise ValueError("Expected fused Live VTuber QKV factors")
            delta = PoseDeltas()
            delta.down = nn.Parameter(pairs[0][0], requires_grad=False)
            delta.up = nn.ParameterList(nn.Parameter(up, requires_grad=False) for down, up in pairs)
            if len(order) == 3:
                delta.output = Residual(*factors(base + ("self_attention." if stream == "x" else "") + stream + "_proj"))
                for fc in ("linear_fc1", "linear_fc2"):
                    delta.add_module(fc, Residual(*factors(base + stream + "_mlp." + fc)))
            pending.append((owner, delta))
    if data:
        raise ValueError(f"Unknown Live VTuber tensor {next(iter(data))}")
    for owner, delta in pending:
        owner.pose_delta = delta
