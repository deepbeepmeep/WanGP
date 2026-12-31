# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Select one compatible transformer format across the stages of a model definition."""
import os
from .hf import CHECKPOINT_SHARD

Q4_KEY = "q4_preference"
Q4_FORMATS = ("w4a4", "nvfp4", "w4a8")
LABELS = {"w4a4": "W4A4 (Best for Turing with Tensor Cores, Ampere and Ada)",
          "nvfp4": "NVFP4 (Best for Blackwell)",
          "qtip2": "QTIP 2-bit", "qtip15": "QTIP-1.5-Mix",
          "int4_convrot": "INT4 ConvRot",
          "w4a8": "W4A8 (More accurate but slightly slower)",
          "int8": "Scaled Int8", "fp8": "Scaled Fp8", "bf16": "16-bit (no quantization)"}
Q4_CHOICES = [("Auto", "auto")] + [(LABELS[k], k) for k in Q4_FORMATS]


def _format_marker(name):
    # The preference names a family. Only the checkpoint handler decides the packing.
    # An explicit NVFP4 marker wins even on files also describing their bit widths.
    if "nvfp4" in name:
        return "nvfp4"
    family = name.replace("-", "").replace("_", "")
    if "qtip15mix" in family:
        return "qtip15"
    if "qtip2bit" in family:
        return "qtip2"
    if "int4convrot" in family:
        return "int4_convrot"
    if any(tag in family for tag in ("w4a4", "a4w4", "svdqint4", "nunchakuint4")):
        return "w4a4"
    if "w4a8" in name:
        return "w4a8"
    if "int8" in name or "quanto" in name:
        return "int8"
    if "fp8" in name or "float8" in name:
        return "fp8"
    if any(tag in name for tag in ("bf16", "fp16", "bfloat16", "float16")):
        return "bf16"
    return None


def shard_format(path):
    """Look up the declared format of a numbered checkpoint without reading its shards."""
    source, _, folder = str(path).partition("|")
    parent, _, name = source.partition("?")[0].replace("\\", "/").lower().rpartition("/")
    if not CHECKPOINT_SHARD.search(name):
        return None
    # A generic first shard may contain only adapters. The downloader keeps the
    # format in the |folder destination, which becomes the local parent directory.
    # A raw Hub URL may not yet have a local destination. Only inspect the
    # repository name, never a user's cache root, revision or query string.
    parts = parent.split("/")
    hub = len(parts) >= 7 and parts[2] == "huggingface.co" and parts[5] in ("resolve", "blob")
    directory = folder.replace("\\", "/").lower().rstrip("/").rpartition("/")[2] if folder else parts[-1]
    if hub and len(parts) == 7 and not folder:
        directory = parts[4]
    return _format_marker(name) or _format_marker(directory) or (_format_marker(parts[4]) if hub else None)


def format_of(url):
    shard = shard_format(url) if "-of-" in url else None
    # INT4 ConvRot occupies the W4A4 preference slot. Keep its exact packing
    # available to the qtype and the UI through shard_format.
    if shard == "int4_convrot":
        return "w4a4"
    return shard or _format_marker(os.path.basename(url.split("?", 1)[0]).lower()) or "bf16"


def gpu_arch(device=None):
    import torch
    if torch.version.hip or not torch.cuda.is_available():
        return None
    arch = torch.cuda.get_device_capability(device)
    if arch == (7, 5):
        # TU116/117 workstation and GTX devices also report SM75, without Tensor Cores.
        name = torch.cuda.get_device_name(device).upper()
        if "RTX" not in name and not {"T4", "T10"}.intersection(name.split()):
            return None
    return arch


def select_q4(config, available=Q4_FORMATS, override="", *, arch="auto"):
    """An explicit model override wins. Filter the hardware preference by the released file sets."""
    available = set(available).intersection(Q4_FORMATS)
    if not available:
        raise ValueError("No compatible Q4 checkpoint across the selected transformer stages")
    for choice in (override, (config or {}).get(Q4_KEY, "auto")):
        if choice in available:
            return choice
    if arch == "auto":
        arch = gpu_arch()
    if arch == (7, 5) or (arch and arch[0] == 8):
        order = ("w4a4", "w4a8", "nvfp4")
    elif arch and arch[0] in (10, 11, 12):
        order = ("nvfp4", "w4a4", "w4a8")
    else:
        order = ("w4a8", "w4a4", "nvfp4")
    return next(fmt for fmt in order if fmt in available)


def formats(model_def):
    """Resolve URL aliases in the caller. A single fixed non-Q4 refiner is shared by all variants."""
    primary = model_def.get("URLs")
    if not isinstance(primary, list):
        return ()
    result = list(dict.fromkeys(format_of(url) for url in primary if isinstance(url, str)))
    if result and all(x in Q4_FORMATS for x in result):
        for key, urls in model_def.items():
            if key.startswith("URLs") and key[4:].isdigit() and isinstance(urls, list):
                stage = {format_of(url) for url in urls if isinstance(url, str)}
                if stage.intersection(Q4_FORMATS):
                    result = [fmt for fmt in result if fmt in stage]
                    if not result:
                        raise ValueError("Transformer and refiner have no common Q4 precision")
    elif model_def.get("auto_quantize"):
        result = list(dict.fromkeys([*result, "int8", "fp8"]))
    return tuple(result)


def retired_types(*families):
    return {f"{family}_{fmt}": f"{family}_q4" for family in families for fmt in ("nvfp4", "w4a8")}


def migrate_settings(old_type, settings):
    from shared.utils.generation_overrides import set_override
    family, fmt = old_type.rsplit("_", 1)
    settings["overrides"] = set_override(settings.get("overrides") or "", "transformer_quantization", fmt)
    return family + "_q4"
