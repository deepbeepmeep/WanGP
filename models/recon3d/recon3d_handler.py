# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from models import goals_3d
from models.grog3d import settings as grog3d
from models.lingbot_map2 import settings as lingbot
from models.mundus import settings as mundus
from models.mundus.mundus_handler import family_handler as worlds
from models.sam_3d_body import settings as sam_body
from models.sam_3d_objects import settings as objects

from .prompts import (DA3_DEEPY_INFOS, DA3_INFOS, DEEPY_PROMPT_INFOS, MAPANYTHING_DEEPY_INFOS, MAPANYTHING_INFOS, MOGE2_DEEPY_INFOS, MOGE2_INFOS,
                      PROMPT_INFOS)
from .settings import CUSTOM_SETTINGS, MOGE2_MODES

ARCHITECTURES = ["moge2", "mapanything", "da3_points", lingbot.ARCH, grog3d.ARCH, *sam_body.ARCHITECTURES, objects.ARCH, *mundus.ARCHITECTURES]
INFOS = {"moge2": (MOGE2_INFOS, MOGE2_DEEPY_INFOS), "mapanything": (MAPANYTHING_INFOS, MAPANYTHING_DEEPY_INFOS), "da3_points": (DA3_INFOS, DA3_DEEPY_INFOS),
         lingbot.ARCH: (lingbot.INFOS, lingbot.DEEPY_INFOS), grog3d.ARCH: (grog3d.INFOS, grog3d.DEEPY_INFOS)}
SPECIALITIES = {
    lingbot.ARCH: [lingbot.SPECIALITY],
    grog3d.ARCH: [grog3d.SPECIALITY],
    "moge2": [{"name": "photo to 3D", "aliases": ["point cloud", "depth to 3D", "2.5D mesh"],
               "description": "Turns one photo into a metric point cloud or a textured mesh of its visible surface."}],
    "mapanything": [{"name": "multi-view reconstruction", "aliases": ["photogrammetry", "video to 3D", "camera poses", "point cloud"],
                     "description": "Reconstructs a scene in metres with its cameras from several photos or a video."}],
    "da3_points": [{"name": "video to point cloud", "aliases": ["depth to 3D", "camera poses"],
                    "description": "Fast point cloud and cameras from photos or video frames (relative scale)."}],
}
for arch in sam_body.ARCHITECTURES:
    INFOS[arch] = sam_body.INFOS, sam_body.DEEPY_INFOS
    SPECIALITIES[arch] = [sam_body.SPECIALITY]

SETTINGS = {**CUSTOM_SETTINGS, lingbot.ARCH: lingbot.SETTINGS, grog3d.ARCH: grog3d.SETTINGS,
            objects.ARCH: [], **dict.fromkeys(sam_body.ARCHITECTURES, sam_body.SETTINGS), **dict.fromkeys(mundus.ARCHITECTURES, ())}


class family_handler:
    @staticmethod
    def query_supported_types():
        return [*ARCHITECTURES, *worlds.query_supported_types()]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "recon3d"

    @staticmethod
    def query_family_infos():
        return {**goals_3d.family_infos(goals_3d.RECONSTRUCTION), **worlds.query_family_infos()}

    query_world_explorer = staticmethod(worlds.query_world_explorer)

    @staticmethod
    def get_lora_dir(base_model_type):
        return base_model_type

    @staticmethod
    def get_rgb_factors(base_model_type):
        if base_model_type in worlds.query_supported_types():
            return worlds.get_rgb_factors(base_model_type)
        if base_model_type in (mundus.GENERATE, mundus.DEV):
            from shared.RGB_factors import get_rgb_factors
            return get_rgb_factors("flux", sub_family="flux2")
        return None, None

    @staticmethod
    def query_model_def(base_model_type, model_def):
        if base_model_type in worlds.query_supported_types():
            return worlds.query_model_def(base_model_type, model_def)
        extra_model_def = {
            "image_outputs": True,
            "mesh_outputs": True,
            "mesh_navigation": "walk",  # a scene to move through, not an object to turn around
            "mesh_postprocessing": False,  # reconstructed scenes, point clouds and splats
            "device_explicit": True,
            "no_model_swap": True,  # one managed model: kept loaded between samples and queued tasks of the same model
            "no_background_removal": True,
            "fit_into_canvas_image_refs": 0,
            "prompt_description": "Asset Name / Description (optional, used for file names)",
            "prompt_optional": True,  # the prompt only names the output files
            "no_negative_prompt": True,
            "embedded_guidance": False,
            "inference_steps": False,
            "lock_inference_steps": True,
            "image_batch_size_max": 1,
            "custom_settings": [one.copy() for one in SETTINGS[base_model_type]],
            "prompt_enhancer_def": {"selection": [], "labels": {}, "default": ""},
            "profiles_dir": [base_model_type],
        }
        if base_model_type in mundus.ARCHITECTURES:
            if base_model_type != mundus.PANORAMA:
                del extra_model_def["no_model_swap"]
            return {**extra_model_def, **mundus.definition(base_model_type)}
        if base_model_type == objects.ARCH:
            del extra_model_def["no_model_swap"], extra_model_def["mesh_navigation"]
            extra_model_def.update(objects.definition())
            return extra_model_def
        infos, deepy_infos = INFOS[base_model_type]
        extra_model_def.update({
            "infos": infos, "deepy_infos": deepy_infos,
            "prompt_infos": PROMPT_INFOS, "deepy_prompt_infos": DEEPY_PROMPT_INFOS,
            "specialities": SPECIALITIES[base_model_type],
        })
        if base_model_type == "moge2" or base_model_type in sam_body.ARCHITECTURES:
            modes = MOGE2_MODES if base_model_type == "moge2" else sam_body.MODES
            extra_model_def.update({
                "image_ref_choices": {"choices": [("Photo", "I")], "letters_filter": "I", "default": "I"},
                "one_image_ref_needed": True,
                "one_image_ref_only": True,
                "model_modes": {**modes, "choices": list(modes["choices"])},
            })
        else:
            extra_model_def.update({
                "image_ref_choices": {"choices": [("Photos", "I"), ("No Photos", "")], "letters_filter": "I", "default": "I"},
                "guide_custom_choices": {"choices": [("No Video", ""), ("Reference Video", "V")], "letters_filter": "V", "default": "", "label": "Video"},
                "reference_video_enabled": True,
                "skip_video_guide_preprocess": True,  # generate() samples its frames from the file
                "video_guide_label": "Reference Video",
            })
        if base_model_type in sam_body.ARCHITECTURES:
            del extra_model_def["no_model_swap"], extra_model_def["mesh_navigation"]
            extra_model_def["image_ref_choices"]["visible"] = False
            extra_model_def.update({"prompt_infos": sam_body.PROMPT_INFOS, "deepy_prompt_infos": sam_body.DEEPY_PROMPT_INFOS,
                                    "image_refs_keep_alpha": True, "capability_overrides": {"text_to_3d": False},
                                    "extra_outputs": ["json"], "dtype": "bf16", "cuda_graphs": ["transformer"]})
        if base_model_type == lingbot.ARCH:
            extra_model_def["capability_overrides"] = {"text_to_3d": False}
        if base_model_type == grog3d.ARCH:  # a generated mesh: several models per generation, 12 steps of guided flows
            del extra_model_def["no_model_swap"]
            extra_model_def.update({"inference_steps": True, "lock_inference_steps": False, "guidance_max_phases": 1, "capability_overrides": {"text_to_3d": False},
                                    "model_modes": {**grog3d.MODEL_MODES, "choices": list(grog3d.MODEL_MODES["choices"])}})
        return extra_model_def

    @staticmethod
    def query_retired_files(model_type):
        if model_type in worlds.query_supported_types():
            return worlds.query_retired_files(model_type)
        return mundus.retired_files() if model_type == mundus.EXPLORE else []

    @staticmethod
    def resolve_runtime_model_def(model_def, runtime_context):
        if model_def.get("architecture") in worlds.query_supported_types():
            return worlds.resolve_runtime_model_def(model_def, runtime_context)
        if model_def.get("architecture") == mundus.DEV:
            return mundus.dev_runtime(model_def, runtime_context)
        if model_def.get("architecture") == objects.ARCH:
            graphs = ["transformer", "body_transformer"] if "URLs2" in model_def else ["transformer"]
            return dict(model_def, cuda_graphs=graphs, sam_encoders=objects.ENCODERS.get(runtime_context["transformer_quantization"], objects.ENCODERS["bf16"]))
        return model_def

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        if base_model_type in worlds.query_supported_types():
            return worlds.query_model_files(computeList, base_model_type, model_def)
        if base_model_type in mundus.ARCHITECTURES:
            return mundus.files(base_model_type, computeList, model_def)
        if base_model_type == objects.ARCH:
            files = objects.files(model_def or {})
            if not model_def or "sam_encoders" not in model_def or "URLs2" in model_def:
                files.extend(family_handler.query_model_files(computeList, sam_body.DINO))
            return files
        if base_model_type in sam_body.ARCHITECTURES:
            from preprocessing.dwpose.assets import query_download_def
            return [{"repoId": "DeepBeepMeep/3D", "sourceFolderList": ["sam_3d_body"], "fileList": [["mhr_lod1.safetensors", "LICENSE", "LICENSE_MHR"]]},
                    query_download_def(detector_only=True)]
        if base_model_type == grog3d.ARCH:
            return [{"repoId": "DeepBeepMeep/3D", "sourceFolderList": ["trellis2", "dinov3_vitl16", "vggt_omega", grog3d.FILES_FOLDER],
                     "fileList": [["trellis2_ss_decoder_fp16.safetensors", "trellis2_shape_decoder_fp16.safetensors", "trellis2_shape_encoder_fp16.safetensors",
                                   "trellis2_texture_decoder_fp16.safetensors"], ["dinov3_vitl16_lvd1689m.safetensors", "LICENSE_DINOv3.md"],
                                  ["vggt_omega_1b_512_bf16.safetensors", "LICENSE"], ["LICENSE"]]}]
        if base_model_type == lingbot.ARCH:
            return [{"repoId": "DeepBeepMeep/3D", "sourceFolderList": [lingbot.ARCH], "fileList": [[lingbot.CONFIG_FILE]]}]
        if base_model_type != "da3_points":
            return []
        from preprocessing.depth_anything_v3.assets import query_download_def

        return [query_download_def(metric=False)]  # the checkpoint of WanGP's Depth Anything 3 depth preprocessor (DA3-LARGE-1.1)

    @staticmethod
    def custom_preprocess(video_guide, video_mask, expand_scale=0, **kwargs):
        from models.sam_3d_objects.selection import prepare_control
        return prepare_control(video_guide, video_mask, expand_scale)

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        if base_model_type in worlds.query_supported_types():
            return worlds.validate_generative_settings(base_model_type, model_def, inputs)
        if base_model_type in mundus.ARCHITECTURES:
            if base_model_type == mundus.DEV:
                try:
                    mundus.select_recovery(model_def, inputs)
                except ValueError as exc:
                    return str(exc)
            photos = (inputs.get("image_refs") or []) if "I" in (inputs.get("video_prompt_type") or "") else []
            return mundus.validate(base_model_type, inputs.get("prompt"), photos, inputs.get("model_mode"))
        if base_model_type in (*sam_body.ARCHITECTURES, objects.ARCH):
            from shared import config_groups
            if base_model_type == objects.ARCH:
                if inputs["video_prompt_type"] not in ("V", "VA") or inputs.get("image_guide") is None:
                    return "Add the original photo as a Control Image."
                mode = inputs.get("model_mode") or "objects"
                if mode not in dict(objects.MODES["choices"]).values():
                    return "Choose what to extract from the control image."
                if (inputs.get("custom_settings") or {}).get("reconstruction", "detailed") not in ("layout", "detailed"):
                    return "Choose Scene Layout or Detailed Mesh."
                inputs["model_mode"] = mode
                choice = "body" if mode == "body" else ""
            else:
                if inputs["video_prompt_type"] != "I" or len(inputs.get("image_refs") or []) != 1:
                    return "SAM 3D Body needs exactly one photo."
                backbone = (inputs.get("custom_settings") or {}).get("backbone", "dinov3")
                if backbone not in ("dinov3", "vith"):
                    return "Choose DINOv3 or ViT-H."
                choice = "vith" if backbone == "vith" else ""
            groups = [model_def.get(key) or {} for key in config_groups.CONFIG_KEYS]
            choices = config_groups.split_config_selection(groups, inputs.get("config"))
            choices[0] = choice
            inputs["config"] = config_groups.serialize_config_selection(groups, *choices)
            return None
        if base_model_type == lingbot.ARCH and "V" not in inputs["video_prompt_type"] and ("I" not in inputs["video_prompt_type"] or len(inputs["image_refs"] or []) < 8):
            return "LingBot-Map 2.0 needs at least eight ordered photos or video frames."
        if base_model_type != "moge2" and "I" not in inputs["video_prompt_type"] and "V" not in inputs["video_prompt_type"]:
            return "Add Photos, a Reference Video or both to reconstruct."
        return None

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, save_quantized=False, **kwargs):
        if base_model_type in worlds.query_supported_types():
            return worlds.load_model(model_filename, model_type, base_model_type, model_def, save_quantized, **kwargs)
        if base_model_type in mundus.ARCHITECTURES:
            if base_model_type == mundus.EXPLORE:
                from models.mundus.progressive import Progressive as Pipeline
            else:
                from models.mundus.pipeline import Pipeline
            model = Pipeline(model_filename, model_type, base_model_type, kwargs.get("text_encoder_filename"), save_quantized)
            return model, model.pipe()
        if base_model_type == objects.ARCH:
            from models.sam_3d_objects.pipeline import Pipeline
            model = Pipeline(model_filename, model_type, model_def, save_quantized)
            return model, model.pipe()
        if base_model_type in sam_body.ARCHITECTURES:
            from models.sam_3d_body.pipeline import Pipeline
            architecture = model_def.get("body_architecture", base_model_type)
            model = Pipeline(model_filename[0], model_type, architecture, save_quantized)
            return model, {"transformer": model.transformer, "pose_detector": model.detector}
        if base_model_type == grog3d.ARCH:
            from models.grog3d.grog3d_main import model_factory as grog3d_factory
            model = grog3d_factory(model_filename, model_type, base_model_type, save_quantized=save_quantized)
            return model, model.pipe()
        if base_model_type == lingbot.ARCH:
            from models.lingbot_map2.pipeline import Pipeline
            model = Pipeline(model_filename[0], model_type, save_quantized)
            return model, {"transformer": model.transformer}
        from .recon3d_main import model_factory

        model = model_factory(model_filename, model_type, base_model_type, save_quantized=save_quantized)
        return model, {"transformer": model.transformer}

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        if base_model_type == objects.ARCH:
            ui_defaults["video_prompt_type"] = "VA"
        elif base_model_type in sam_body.ARCHITECTURES:
            ui_defaults["video_prompt_type"] = "I"

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        if base_model_type in worlds.query_supported_types():
            return worlds.update_default_settings(base_model_type, model_def, ui_defaults)
        ui_defaults.update({"image_mode": 1, "video_prompt_type": "I", "batch_size": 1, "num_inference_steps": 1, "remove_background_images_ref": 0})
        if base_model_type in (mundus.GENERATE, mundus.DEV):
            ui_defaults.update({"video_prompt_type": "", "num_inference_steps": 50 if base_model_type == mundus.DEV else 8, "model_mode": "empty"})
        if base_model_type == mundus.EXPLORE:
            ui_defaults.update({"video_prompt_type": "", "num_inference_steps": 8, "model_mode": "live"})
        if base_model_type == objects.ARCH:
            ui_defaults.update({"video_prompt_type": "VA", "model_mode": "objects", "num_inference_steps": 25, "guidance_scale": 7})
        if base_model_type == "moge2":
            ui_defaults["model_mode"] = MOGE2_MODES["default"]
        if base_model_type in sam_body.ARCHITECTURES:
            ui_defaults["model_mode"] = sam_body.MODES["default"]
        if base_model_type == grog3d.ARCH:
            ui_defaults.update({"num_inference_steps": 12, "guidance_scale": 7.5, "model_mode": grog3d.MODEL_MODES["default"]})
