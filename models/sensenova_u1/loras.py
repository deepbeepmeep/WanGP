# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import torch
from torch import nn

from shared.utils.lora_mapping import compose_linear_lokr_factors, convert_lora_keys


def _conv_adapter_diff(state, name, weight_shape):
    """MMGP applies convolution adapters as full weight differences."""
    prefix = f"diffusion_model.{name}."
    a = state.pop(prefix + "lora_A.weight", None)
    b = state.pop(prefix + "lora_B.weight", None)
    w1 = state.pop(prefix + "lokr_w1", None)
    w2 = state.pop(prefix + "lokr_w2", None)
    if a is None and b is None and w1 is None and w2 is None:
        return
    alpha = state.pop(prefix + "alpha", None)
    out_channels, in_channels, kh, kw = weight_shape
    if a is not None and b is not None and w1 is None and w2 is None:
        if a.shape[1:] != (in_channels, kh, kw) or a.shape[0] == 0 or b.shape != (out_channels, a.shape[0], 1, 1):
            raise ValueError(f"Incompatible convolution LoRA factors for {name}")
        delta = b.flatten(1).float() @ a.flatten(1).float()
        if alpha is not None:
            delta.mul_(float(alpha) / a.shape[0])
    elif w1 is not None and w2 is not None and a is None and b is None:
        # A decomposed w2 comes back from the shared composer with flattened spatial axes.
        if w1.ndim != 2 or w2.ndim not in (2, 4) or (w2.ndim == 4 and w2.shape[2:] != (kh, kw)):
            raise ValueError(f"Incompatible convolution LoKr factors for {name}")
        w2 = w2.flatten(1)
        if (w2.shape[1] % (kh * kw) or w1.shape[0] * w2.shape[0] != out_channels
                or w1.shape[1] * (w2.shape[1] // (kh * kw)) != in_channels):
            raise ValueError(f"Incompatible convolution LoKr factors for {name}")
        delta = torch.kron(w1.contiguous(), w2.contiguous())
    else:
        raise ValueError(f"Incomplete or conflicting convolution adapter factors for {name}")
    if prefix + "diff" in state:
        raise ValueError(f"Convolution adapter keys collide at {name}")
    state[prefix + "diff"] = delta.reshape(weight_shape)


def convert_sensenova_lora(model, state_dict):
    # Mirror generation_key in AI Toolkit's sensenova/src/checkpoints.py.
    # Its standalone image transformer omits _mot_gen from layer names.
    # The equally shaped, unsuffixed native layers encode the prompt.
    modules = dict(model.named_modules())
    aliases = {}
    for name in modules:
        if name.startswith("language_model.model.") and "_mot_gen" in name:
            alias = name.removeprefix("language_model.model.").replace("_mot_gen", "")
        elif name.startswith("fm_modules."):
            alias = name.removeprefix("fm_modules.")
            alias = alias.replace("vision_model_mot_gen.embeddings", "patch_embed", 1)
            alias = alias.replace("fm_head", "head", 1)
        else:
            continue
        aliases[alias] = name
    mapped = convert_lora_keys(state_dict, modules, module_aliases=aliases)
    mapped = compose_linear_lokr_factors(mapped)
    for name, module in modules.items():
        if isinstance(module, nn.Conv2d):
            _conv_adapter_diff(mapped, name, module.weight.shape)
    return mapped
