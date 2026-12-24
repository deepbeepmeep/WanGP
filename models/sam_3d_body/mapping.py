# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Source checkpoint and adapter module names used by the two released backbones."""
_COMMON = (("patch_embed.proj", "embeddings.patch_embeddings"), (".layers.0.0", ".up"), (".layers.1", ".down"))
_DINO = (("mlp.w1", "mlp.gate_proj"), ("mlp.w2", "mlp.up_proj"), ("mlp.w3", "mlp.down_proj"))
_VIT = (("mlp.fc1", "mlp.up_proj"), ("mlp.fc2", "mlp.down_proj"))
_BOX = tuple((f"bbox_embed.layers.{i}", f"bbox_embed.{name}") for i, name in enumerate(("up", "hidden", "down")))


def native_name(key):
    if key.startswith("backbone."):
        key = key.replace("backbone.encoder.", "backbone.")
        for src, dst in (("storage_tokens", "embeddings.register_tokens"), ("cls_token", "embeddings.cls_token"),
                         ("rope_embed.periods", "periods"), ("last_norm", "norm"), _COMMON[0], *_DINO, *_VIT):
            key = key.replace(src, dst)
    elif key.startswith("prompt_encoder.mask_downscaling."):
        key = key.replace("mask_downscaling.", "mask_downscaling.stage")
    elif key.startswith("bbox_embed."):
        for src, dst in _BOX:
            key = key.replace(src, dst)
    else:
        for src, dst in _COMMON[1:]:
            prefix, sep, suffix = key.rpartition(src + ".")
            if sep and prefix.endswith((".proj", ".ffn", "posemb_linear", "posemb_linear_hand")):
                return prefix + dst + "." + suffix
    return key


def aliases(modules, dino):
    result = {}
    for name in modules:
        if name.startswith("backbone."):
            source = name
            for src, dst in (_COMMON[0], *(_DINO if dino else _VIT)):
                source = source.replace(dst, src)
            if dino:
                source = source.replace("backbone.", "backbone.encoder.")
            if name.endswith(".attn"):
                result[source + ".qkv"] = name + ".qkv"
        elif name.startswith("bbox_embed."):
            source = dict((dst, src) for src, dst in _BOX).get(name, name)
        elif name.startswith("prompt_encoder.mask_downscaling."):
            source = name.replace("mask_downscaling.stage", "mask_downscaling.")
        else:
            source = name
            for src, dst in _COMMON[1:]:
                if name.endswith(dst):
                    source = name[:-len(dst)] + src
        if source != name:
            result[source] = name
    return result
