# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Phase-two overrides for a saved H3 draft. Keep the stored phase one immutable."""
from pathlib import Path

from .constants import H3_HYPERFLOW_LORA, H3_REGENERATE_IC_LORA


LORA_ROOT = "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/main/loras/"
LORAS = {
    "precise": (H3_HYPERFLOW_LORA, H3_REGENERATE_IC_LORA, "minimax_h3_lms_v1.0_r64.safetensors"),
    "creative": ("minimax_h3_lightx2v_fl2v_turbo_4step_alpha8_v1.3_768p_bf16.safetensors",),
}


def final_settings(model, style):
    if style == "precise":
        model = model.replace("_fl2va", "_ref2va")
        levels = (0.696852, 0.468753)
    else:
        # Euler shift 6 from the original phase-two starting noise, already shifted.
        levels = (0.9035, 0.8041535019874573, 0.6046848297119141)
    return dict(model_type=model, activated_loras=[LORA_ROOT + name for name in LORAS[style]],
                loras_multipliers=" ".join(["0;1"] * len(LORAS[style])) + "|",
                sample_solver="euler", flow_shift=12 if style == "precise" else 6,
                num_inference_steps2=len(levels), switch_threshold=levels[0],
                custom_sigmas="; " + ", ".join(map(str, levels)), guidance_scale=1,
                skip_steps_cache_type="", custom_settings={"audio_refinement": "none"})


def compatible(recipe, style, identity, assets):
    """Permit only the selected adapters and, for Precise, the matching Ref2VA transformer."""
    original = recipe["identity"]
    source = recipe["model_type"]
    target = final_settings(source, style)["model_type"]
    loras = identity["loras"]
    if tuple(Path(path).name for path in loras) != LORAS[style]:
        return False
    if original["model"] != source or identity != dict(original, model=target, loras=loras):
        return False
    saved = dict(recipe["assets"])
    loaded = dict(assets)
    for files, paths in ((saved, original["loras"]), (loaded, loras)):
        for path in paths:
            files.pop(str(Path(path).resolve()), None)
    if target != source:
        transformers = [p for p in saved if Path(p).name.startswith("MiniMax-H3-FL2VA")]
        if len(transformers) != 1:
            return False
        name = Path(transformers[0]).name.replace("-FL2VA", "-Ref2VA")
        replacement = [p for p in loaded if Path(p).name == name]
        if len(replacement) != 1:
            return False
        del saved[transformers[0]], loaded[replacement[0]]
    return saved == loaded
