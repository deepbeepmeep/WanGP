# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Four-step AnyFlow 2.0 accelerator profiles and their folded output heads."""
from pathlib import Path

import torch

from .loras_mutipliers import expand_slist


def anyflow2_body_steps(selected, multipliers, family, steps):
    """Validate the four scheduled heads and find equivalent LoRA steps for the body blocks."""
    prefix = f"anyflow2_{family}_4step_"
    parts = {}
    head_indices = set()
    for index, path in enumerate(selected or ()):
        name = Path(path).stem
        if not name.startswith("anyflow2_"):
            continue
        values = expand_slist(multipliers, index, 4, 4, 4) if multipliers else 1.0
        values = values if isinstance(values, list) else [values] * 4
        if not any(values):
            continue
        if not name.startswith(prefix):
            raise ValueError(f"{name} belongs to a different AnyFlow 2.0 model")
        part = name[len(prefix):]
        if part in parts:
            raise ValueError(f"Duplicate AnyFlow 2.0 adapter: {name}")
        parts[part] = values
        if part.startswith("head"):
            head_indices.add(index)
    if not parts:
        return None
    body = parts.get("body_bf16")
    if steps != 4 or body is None or len(parts) != 5 or any(
        parts.get(f"head{step + 1}_bf16") != [value if index == step else 0 for index, value in enumerate(body)]
        for step in range(4)
    ):
        raise ValueError("Apply the matching AnyFlow 2.0 four-step accelerator profile with its body and four scheduled heads.")
    # MMGP keys a block's CUDA graph on every active adapter's multiplier. The four head
    # files only touch the final layer. Earlier blocks can share a graph wherever the body
    # and additional user LoRAs have identical multipliers.
    body_scales = []
    for index in range(len(multipliers["phase1"])):
        if index not in head_indices:
            values = expand_slist(multipliers, index, 4, 4, 4)
            body_scales.append(values if isinstance(values, list) else [values] * 4)
    signatures = list(zip(*body_scales))
    return tuple(signatures.index(signature) for signature in signatures)


def raw_schedule(final_step_size_scale, device):
    # Upstream shortens the last interval in raw time, before the model's sigma shift.
    nodes = torch.arange(5, dtype=torch.float64, device="cpu")
    nodes = (1 - nodes / (3 + final_step_size_scale)).clamp_min_(0)
    return nodes.to(device=device, dtype=torch.float32)
