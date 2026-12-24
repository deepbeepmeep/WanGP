# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanDini supplies the canvas or cutout. Deepy supplies the generation settings."""
from __future__ import annotations

ROLES = {
    "generate": ("gen_image", "Qwen Image 2.1 Turbo 8 Steps"),
    "edit": ("edit_image", "Qwen Image 2.1 Turbo 8 Steps"),
    "object3d": ("gen_3d", "FLiTo 1-Step Native PBR"),
    "video": ("gen_video", "LTX-2 2.5 Distilled"),
}
DEFAULT_UPSCALE = "kandinsky_imagesr_flash*2"


def compatible(plugin, role, preset):
    flags = preset.get("video_prompt_type") or ""
    if role == "generate":
        return True
    if role == "edit":
        return "I" in flags
    model = plugin.get_model_def(preset["model_type"]) or {}
    if role == "video":
        return "S" in (model.get("image_prompt_types_allowed") or "")
    from shared.utils.mesh_postprocessing import mesh_texture
    return bool("I" in flags and model.get("mesh_outputs") and model.get("mesh_postprocessing", True)
                and (preset.get("temporal_upsampling") or mesh_texture(model, preset)))


def upscalers():
    from postprocessing import spatial_upsamplers as spatial
    for label, value in spatial.query_postprocessing_upsampling_choices(image_outputs=True):
        method, scale = spatial.split_upsampling_value(value)
        if scale > 1:
            yield {"name": value, "label": label, "method": method, "scale": scale}


def upscale_choice(name, multiplier):
    options = list(upscalers())
    base = next((p for p in options if p["name"] == (name or DEFAULT_UPSCALE)), None)
    if not base:
        raise ValueError("Choose an available image upsampler.")
    if multiplier is None:
        return base
    possible = [p for p in options if p["method"] == base["method"] and p["scale"] >= multiplier]
    if not possible:
        raise ValueError("Choose a smaller multiplier or a different upsampler.")
    return min(possible, key=lambda p: p["scale"])


def catalog(plugin):
    from shared.deepy import tool_settings
    result = {}
    for role, (task, default) in ROLES.items():
        choices = []
        for label, name in tool_settings.list_tool_variant_choices(task):
            preset = tool_settings.clone_tool_preset(task, name)
            if compatible(plugin, role, preset):
                choices.append({"name": name, "label": label})
        result[role] = {"auto": default, "choices": choices}
    sizes = list(upscalers())
    result["upscale"] = {"auto": DEFAULT_UPSCALE, "choices": sizes}
    result["resize"] = {"auto": DEFAULT_UPSCALE, "choices": [p for p in sizes if p["scale"] == 2] + [{"name": "off", "label": "Off"}]}
    return result


def preset_for(plugin, role, name):
    from shared.deepy import tool_settings
    task, default = ROLES[role]
    # Never resolve a client-supplied path. Deepy owns linked and built-in choices.
    if name and name not in tool_settings.list_tool_variants(task):
        raise ValueError("This template is no longer available. Choose a Deepy template in Settings.")
    preset = tool_settings.clone_tool_preset(task, name or default)
    if name and not compatible(plugin, role, preset):
        raise ValueError("This template cannot use the selected input or produce the required output.")
    for key in ("image_refs", "image_start", "image_end", "image_mask", "image_guide", "audio_guide", "video_guide"):
        preset.pop(key, None)
    preset.update(prompt_enhancer="", batch_size=1)
    return preset
