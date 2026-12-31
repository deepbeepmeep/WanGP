# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Discovery and input contracts for Mundus scene creation and progressive completion."""
import json
from pathlib import Path

from . import enhancer

PANORAMA = "mundus_fast_panorama"
GENERATE = "mundus_fast"
DEV = "mundus_dev_iris"
EXPLORE = "mundus_progressive"
# Keep both Progressive IDs registered so saved worlds can still be opened.
PROGRESSIVE_ENABLED = False
PROGRESSIVE_DISABLED = "Mundus Progressive is disabled. Open saved worlds in the Worlds gallery to walk through existing geometry."
SCENE_LIMITS = (" The scene contains surfaces visible from the panorama. Stay near the starting point. "
                "Moving behind objects or too far away can reveal gaps or stretched textures.")
ARCHITECTURES = (PANORAMA, GENERATE, DEV, EXPLORE)
IRIS_COMPONENTS = "flux2_klein_9b_kv"
FILL_CLIP = "clip_vit_large_patch14"
FILL_VAE = "flux_vae_bf16.safetensors"
DIFIX_VAES = ("difix_vae_bf16.safetensors", "difix_ref_vae_bf16.safetensors")
DEV_LIMITS = (
    "\n\n### Recover Hidden Surfaces\n"
    "- **Off** (default) builds the scene from the visible panorama. Choose this for looking around near the starting point.\n"
    "- **1, 2 or 4 camera moves** fill areas behind objects before saving. Fewer moves cover less of the scene.\n"
    "- **Up to 8 camera moves** gives the planner the full budget. It can stop early if the path is blocked.\n\n"
    "Recovery takes several minutes. Gaps and soft details can remain behind objects. "
    "Walking in the saved scene does not generate more surfaces.\n\n"
    "### Existing Panorama\n"
    "To skip Iris, choose **Existing Panorama** and supply one 2:1 image of at least 2048 × 1024 pixels. "
    "A description guides the fill."
)
DEV_MOVES = (0, 1, 2, 4, 8)
LOW_VRAM = " For 8 GB of VRAM, use the ConvRot checkpoints, memory profile 4 and a manual VRAM preload of 4200 MB."


def exploration():
    from models.flux.flux_handler import family_handler as flux
    encoder = flux.query_model_def("flux", {})
    folder = encoder["text_encoder_folder"]
    guide = ("Select a Mundus Gaussian splat PLY and describe the place. Live opens a viewer on the computer running WanGP. "
             "Walk with WASD, drag to look and press Extend Here to complete gaps. Auto predicts your path and fills ahead. "
             "Nearby regions load as you move. Finish & Save exports all regions to a single PLY you can reopen. "
             "Single View completes one forward view without opening a browser.")
    info = (guide + " Keep visible surfaces in view for alignment. New geometry is inferred and can be inaccurate."
            + LOW_VRAM + " Keep New View Resolution at 512 to leave room for the viewer.")
    return {
        "infos": info, "deepy_infos": info, "prompt_infos": guide, "deepy_prompt_infos": guide,
        "prompt_optional": False, "prompt_description": "Scene Description", "guidance_max_phases": 0, "dtype": "bf16",
        "specialities": [{"name": "Extend a 3D scene", "aliases": ["Mundus", "Gaussian splats"], "description": info}],
        "capability_overrides": {"3d_to_3d": True, "text_to_3d": False, "image_to_3d": False},
        "extra_outputs": ["json"], "cuda_graphs": ["transformer"],
        "custom_guide": {"id": "custom_guide", "type": "file", "name": "Mundus Scene", "label": "Mundus Scene (.ply)",
                         "file_types": [".ply"], "default": None, "required": True},
        "model_modes": {"label": "Exploration", "choices": [("Live (Local Browser)", "live"), ("Single View", "once")],
                        "default": "live"},
        "custom_settings": [
            {"id": "patch_size", "label": "New View Resolution", "name": "New View Resolution", "type": "dropdown",
             "choices": [("512", 512), ("768", 768), ("1024", 1024)], "default": 512},
            {"id": "fill_steps", "label": "Manual Steps per View", "name": "Steps per View", "type": "dropdown",
             "choices": [("8 (Fast)", 8), ("12", 12), ("16 (Dev)", 16)], "default": 8},
            {"id": "predictive_steps", "label": "Automatic Prediction", "name": "Automatic Prediction", "type": "dropdown",
             "choices": [("4 Steps (Fast)", 4), ("6 Steps", 6), ("Match Manual Steps", 0)], "default": 4, "model_mode": "live"},
        ],
        "text_encoder_folder": folder,
        "text_encoder_URLs": [*encoder["text_encoder_URLs"],
                              f"https://huggingface.co/DeepBeepMeep/3D/resolve/main/{folder}/{folder}_enc_int8_convrot.safetensors"],
    }


def iris_components():
    # Klein KV owns the exact Qwen3 ConvRot and BF16 VAE variants Iris consumes.
    from models.flux.flux_handler import family_handler as flux
    return flux.query_model_def(IRIS_COMPONENTS, {})


def iris_files(compute_list, components):
    from models.flux.flux_handler import family_handler as flux
    return flux.query_model_files(compute_list, IRIS_COMPONENTS, components)


def recovery_moves(settings):
    value = (settings or {}).get("offline_moves", 0)
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value)
    if value not in DEV_MOVES:
        raise ValueError("Choose Off or up to 1, 2, 4 or 8 offline camera moves.")
    return int(value)


def select_recovery(model_def, inputs):
    """Derive the checkpoint selection once, before WanGP plans downloads and checks its model cache."""
    from shared import config_groups
    groups = [model_def.get(key) or {} for key in config_groups.CONFIG_KEYS]
    choices = config_groups.split_config_selection(groups, inputs.get("config"))
    choices[0] = "" if recovery_moves(inputs.get("custom_settings")) else "direct"
    inputs["config"] = config_groups.serialize_config_selection(groups, *choices)


def dev_modules():
    # Keep one definition of the fill transformer, shared with the disabled standalone tool.
    defaults = Path(__file__).resolve().parents[2] / "defaults"
    fill = json.loads((defaults / f"{EXPLORE}.json").read_text(encoding="utf-8"))["model"]["URLs"]
    encoder = exploration()
    text = [f"{url}|{encoder['text_encoder_folder']}" for url in encoder["text_encoder_URLs"]]
    refiners = [[f"https://huggingface.co/DeepBeepMeep/3D/resolve/main/{name}_unet_{s}.safetensors"
                 for s in ("bf16", "int8_convrot")] for name in ("difix", "difix_ref")]
    return [fill, text, *refiners]


def dev_runtime(model_def, context):
    if model_def.get("mundus_direct"):
        return dict(model_def, modules=[], cuda_graphs=["transformer"])
    # The second text encoder is a module. Honour the independent encoder precision setting.
    fill, text, *refiners = model_def["modules"]
    from shared.utils import files_locator as fl
    bf16, quanto, convrot = text
    selected = bf16
    if context["text_encoder_quantization"] in ("int8", "fp8"):
        selected = next((url for url in (convrot, quanto) if fl.get_local_model_filename(url)), convrot)
    return dict(model_def, modules=[fill, [selected], *refiners])


def retired_files():
    return [f"t5_xxl_clip_l/t5_xxl_clip_l_{kind}.safetensors" for kind in ("bf16", "int8_convrot")]


def definition(architecture):
    if architecture == EXPLORE:
        return {**exploration(), **enhancer.definition(False), "visible": PROGRESSIVE_ENABLED}
    direct = architecture == PANORAMA
    guide = ("Supply one full 360° equirectangular image, exactly 2:1, at least 2048 × 1024. The prompt only names the result."
             if direct else "Describe a place, supply one to four photos, or do both. The first photo sets the opening direction. "
             "Iris-360 Fast saves a 3200 × 1600 panorama alongside the scene. The default caption asks for an empty scene. "
             "Choose Allow People to remove that instruction.")
    if architecture == DEV:
        guide = guide.replace("Iris-360 Fast", "Iris-360 Dev")
    info = guide + (DEV_LIMITS if architecture == DEV else SCENE_LIMITS)
    result = {
        "infos": info, "deepy_infos": info, "prompt_infos": guide, "deepy_prompt_infos": guide,
        "specialities": [{"name": "panorama to 3D" if direct else "360° scene generation",
                          "aliases": ["Gaussian splats", "Mundus Dev" if architecture == DEV else "Mundus Fast"], "description": info}],
        "image_ref_choices": {"choices": [("Panorama", "I")] if direct else [("No Photos", ""), ("Photos", "I")],
                              "letters_filter": "I", "default": "I" if direct else ""},
        "guidance_max_phases": 0, "dtype": "bf16",
        "capability_overrides": {"text_to_3d": not direct}, "extra_outputs": ["json"] if direct else ["json", "png"],
    }
    if direct:
        result.update(one_image_ref_needed=True, one_image_ref_only=True)
    else:
        shared = iris_components()
        result.update(enhancer.definition(True))
        result.update(prompt_description="Scene Description (optional with photos)", text_encoder_folder=shared["text_encoder_folder"],
                      model_modes={"label": "Scene", "choices": [("No People", "empty"), ("Allow People", "people")], "default": "empty"},
                      text_encoder_URLs=shared["text_encoder_URLs"], cuda_graphs=["transformer"])
    if architecture == DEV:
        result.update(modules=dev_modules(), cuda_graphs=["transformer", "fill_transformer"])
        result["system_configs"] = {"_id": "reconstruction", "_derived": True, "direct": {"mundus_direct": True}}
        result["model_modes"]["choices"].append(("Existing Panorama", "panorama"))
        result["custom_settings"] = [
            {"id": "offline_moves", "name": "Recover Hidden Surfaces", "label": "Recover Hidden Surfaces",
             "type": "dropdown", "choices": [("Off", 0), ("1 Camera Move", 1),
                 *((f"Up to {n} Camera Moves", n) for n in DEV_MOVES if n > 1)], "default": 0}]
    return result


def files(architecture, compute_list=None, model_def=None):
    if architecture == EXPLORE:
        from models.flux.flux_handler import family_handler as flux
        encoder = flux.query_model_def("flux", {})
        folders = (encoder["text_encoder_folder"], FILL_CLIP)
        assets = [entry for entry in flux.query_model_files(compute_list, "flux", encoder)
                  if entry["sourceFolderList"][0] in folders]
        return [*assets, {"repoId": "DeepBeepMeep/3D", "sourceFolderList": ["mundus"], "fileList": [[FILL_VAE]]}]
    if architecture == PANORAMA:
        return []
    assets = iris_files(compute_list, iris_components())
    if architecture == DEV and not (model_def or {}).get("mundus_direct"):
        fill = files(EXPLORE, compute_list)
        fill[-1]["fileList"][0].extend(DIFIX_VAES)
        return [*assets, *fill]
    return assets


def validate(architecture, prompt, photos, model_mode=None):
    if architecture == EXPLORE:
        if not PROGRESSIVE_ENABLED:
            return PROGRESSIVE_DISABLED
        return None if (prompt or "").strip() else "Describe the scene to guide completion."
    if architecture == PANORAMA or (architecture == DEV and model_mode == "panorama"):
        if len(photos) != 1:
            return "Supply one equirectangular panorama."
        if hasattr(photos[0], "width") and (photos[0].width != 2 * photos[0].height or photos[0].width < 2048):
            return "Use a 2:1 panorama of at least 2048 × 1024 pixels."
    elif len(photos) > 4:
        return "Mundus accepts up to four photos."
    elif not photos and not (prompt or "").strip():
        return "Describe the scene or supply photos for Mundus."
