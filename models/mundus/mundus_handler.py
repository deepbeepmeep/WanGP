# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP Worlds backed by the same checkpoints as the Mundus 3D tools."""
from shared.utils.world_instructions import split_instructions
from . import enhancer, settings

FAST = "mundus_world_fast"
DEV = "mundus_world_dev"
PANORAMA = "mundus_world_panorama"
PROGRESSIVE = "mundus_world_progressive"
SOURCE = {FAST: settings.GENERATE, DEV: settings.DEV, PANORAMA: settings.PANORAMA, PROGRESSIVE: settings.EXPLORE}
CONTROLS = ("walk", "look")
FPS = 24
SIZE = 512
VIDEO_WIDTH, VIDEO_HEIGHT = 1280, 720
RESOLUTION = f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}"
VIDEO_SIZES = [
    [f"{size} ({ratio})", size]
    for ratio, sizes in (("16:9", (RESOLUTION, "1920x1080")), ("9:16", ("720x1280", "1080x1920")),
                         ("1:1", ("512x512", "768x768", "1024x1024")))
    for size in sizes
]
STEPS = {FAST: 8, DEV: 50, PANORAMA: 1, PROGRESSIVE: 4}
QUALITY = [(4, "4 Steps"), (6, "6 Steps"), (8, "8 Steps"), (16, "16 Steps")]
PREVIEW_STEPS = 2
VIEW_QUALITY = [(PREVIEW_STEPS, "2 Steps (Refine to 4 When Still)"), *QUALITY]
DESCRIPTION = {
    FAST: "Describe a place or supply up to four reference photos. Iris-360 Fast creates the panorama in eight steps.",
    DEV: "Describe a place or supply up to four reference photos. Iris-360 Dev creates the panorama in 50 steps.",
    PANORAMA: "Supply a full 360° panorama in a 2:1 image of at least 2048 × 1024 pixels.",
    PROGRESSIVE: "Choose a Mundus world or a Mundus Gaussian PLY. Describe the scene for a PLY. New views fill gaps along the path.",
}


def navigation(manifest, model_type):
    from .dev.nav import constants

    # Keep the local viewing range and recovered paths even where the ground
    # is occluded. The visible ground can extend the walk in any direction.
    coverage = manifest.get("coverage", {})
    paths = coverage.get("paths", [])
    recovered = bool(paths) or (model_type == DEV and "coverage" not in manifest)
    return dict(origin=[0., 0., 0.], radius=1.5 if recovered else .5, paths=paths, path_radius=.5, ground=True,
                height=coverage.get("height"), head=constants.CLEARANCE_BODY_RATIO,
                body=constants.CLEARANCE_LEG_REACH_RATIO, drop=constants.CLEARANCE_LEG_HEIGHT_RATIO)


class family_handler:
    @staticmethod
    def query_supported_types():
        return list(SOURCE)

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "mundus"

    @staticmethod
    def query_family_infos():
        return {"mundus": (54, "Mundus")}

    @staticmethod
    def get_lora_dir(base_model_type):
        return base_model_type

    @staticmethod
    def get_rgb_factors(base_model_type):
        if base_model_type in (FAST, DEV):
            from shared.RGB_factors import get_rgb_factors
            return get_rgb_factors("flux", sub_family="flux2")
        return None, None

    @staticmethod
    def query_model_def(base_model_type, model_def):
        source = settings.definition(SOURCE[base_model_type])
        progressive = base_model_type == PROGRESSIVE
        guide = DESCRIPTION[base_model_type] + (
            " Put camera moves on separate lines after the description, for example [Forward 2s] then [Look_Left]. "
            "Choose World, then open the result in Worlds. Use WASD to walk and drag to turn. "
            "Walking follows visible ground and completed paths. Looking up or down keeps your walk level with "
            "Stay in Generated Area enabled. R and F change height. Scripted moves stop at the edge of the scene "
            "and at estimated solid surfaces. In Explore you can toggle "
            "Stay in Generated Area and Avoid Obstacles separately. M toggles a minimap of walkable ground "
            "and obstacles. The arrow shows your position and direction. Home returns to the starting point. "
            "Video Export Resolution sets the size of the camera path video. It has no effect on World Only or on scene detail. "
            "The optional 360° prompt enhancer expands the scene description and keeps camera moves intact."
        ) + (settings.DEV_LIMITS if base_model_type == DEV else settings.SCENE_LIMITS)
        info = guide + (settings.LOW_VRAM if progressive else "")
        result = {k: source[k] for k in ("text_encoder_folder", "text_encoder_URLs", "cuda_graphs", "model_modes", "modules", "system_configs",
                                          "image_ref_choices", "prompt_optional", "prompt_description", "custom_settings") if k in source}
        result.update(
            group="mundus", world_outputs=True, device_explicit=True, dtype="bf16", profiles_dir=[base_model_type],
            fps=FPS, resolution_label="Video Export Resolution", resolutions=VIDEO_SIZES, lock_resolutions=True, vae_block_size=8,
            frames_minimum=FPS, frames_steps=FPS, frames_selection_maximum=FPS*30, sliding_window=False,
            image_prompt_types_allowed="T", guidance_max_phases=0, no_negative_prompt=True, inference_steps=False,
            lock_inference_steps=True, fit_into_canvas_image_refs=0, no_background_removal=True,
            **enhancer.definition(not progressive),
            infos=info, deepy_infos=info, prompt_infos=guide, deepy_prompt_infos=guide,
        )
        if progressive:
            result["visible"] = settings.PROGRESSIVE_ENABLED
            result.pop("model_modes", None)
            result.update(prompt_optional=True, prompt_description="Scene Description and Camera Moves",
                          custom_guide={"id": "custom_guide", "type": "file", "name": "Mundus World",
                                        "label": "Mundus World (.wgpworld) or Gaussian Scene (.ply)",
                                        "default": None, "required": True, "file_types": [".wgpworld", ".ply"]},
                          custom_settings=[{"id": "fill_steps", "label": "Steps per New View", "name": "Steps per New View",
                                            "type": "dropdown", "choices": [(label, value) for value, label in QUALITY], "default": 4}])
        if base_model_type == PANORAMA:
            result.update(one_image_ref_needed=True, prompt_optional=True, prompt_description="Scene Description and Camera Moves")
        if base_model_type == FAST:
            result["accelerated"] = "native"
        return result

    @staticmethod
    def query_retired_files(model_type):
        return settings.retired_files() if model_type == PROGRESSIVE else []

    @staticmethod
    def resolve_runtime_model_def(model_def, runtime_context):
        return settings.dev_runtime(model_def, runtime_context) if model_def.get("architecture") == DEV else model_def

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return settings.files(SOURCE[base_model_type], computeList, model_def)

    @staticmethod
    def query_world_explorer(base_model_type, manifest, memory):
        menus = {"controls": CONTROLS, "viewer": "splat",
                 "navigation": navigation(manifest, base_model_type),
                 "seconds": [(1, "Continuous", FPS)], "steps": [(0, "Walk Only")],
                 "memory": [(FPS, "1", "Spatial paging")], "memory_title": "Nearby regions load as the camera moves.",
                 "defaults": {"seconds": 1, "steps": 0, "memory": FPS}, "task": {}}
        if settings.PROGRESSIVE_ENABLED:
            menus["steps"].extend(VIEW_QUALITY)
            menus["defaults"]["steps"] = STEPS[PROGRESSIVE]
            menus["quality_info"] = "Walk Only uses the existing scene. The 2-step option refines new areas at 4 steps when you pause."
            menus["task"] = {"model_type": PROGRESSIVE, "resolution": RESOLUTION, "video_length": FPS,
                             "image_prompt_type": "T", "video_prompt_type": "", "num_inference_steps": STEPS[PROGRESSIVE]}
        return menus

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        if base_model_type == PROGRESSIVE and not settings.PROGRESSIVE_ENABLED:
            return settings.PROGRESSIVE_DISABLED
        try:
            if base_model_type == DEV:
                settings.select_recovery(model_def, inputs)
            description, instructions = split_instructions(inputs.get("prompt") or "", CONTROLS)
        except ValueError as exc:
            return str(exc)
        if any(m["seconds"] is not None and not 0 < m["seconds"] <= 30 for m in instructions):
            return "A Mundus move must last more than zero and at most 30 seconds."
        if base_model_type == PROGRESSIVE:
            path = inputs.get("custom_guide")
            if not path:
                return "Select a Mundus world or Gaussian PLY."
            if str(path).lower().endswith(".wgpworld"):
                return None
        return settings.validate(SOURCE[base_model_type], description, inputs.get("image_refs") or [], inputs.get("model_mode"))

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update(num_inference_steps=STEPS[base_model_type], guidance_scale=1., video_length=FPS*2,
                           resolution=RESOLUTION, image_prompt_type="T", multi_prompts_gen_type="FG",
                           video_prompt_type="I" if base_model_type == PANORAMA else "", world_output="world")

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, save_quantized=False, **kwargs):
        from .world import InitialWorld, ProgressiveWorld
        cls = ProgressiveWorld if base_model_type == PROGRESSIVE else InitialWorld
        model = cls(model_filename, model_type, SOURCE[base_model_type], kwargs.get("text_encoder_filename"), save_quantized)
        model.world_type = model_type
        return model, model.pipe()
