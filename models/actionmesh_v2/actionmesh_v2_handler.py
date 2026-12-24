# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from models import goals_3d

from .prompts import DEEPY_INFOS, DEEPY_PROMPT_INFOS, INFOS, PROMPT_INFOS
from .settings import CUSTOM_SETTINGS

ARCHITECTURE = "actionmesh_v2"
REPO, PROJECT = "DeepBeepMeep/3D", "actionmesh_v2"
MESH_FILE_TYPES = [".glb", ".obj", ".ply", ".stl"]


class family_handler:
    @staticmethod
    def query_supported_types():
        return [ARCHITECTURE]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "actionmesh_v2"

    @staticmethod
    def query_family_infos():
        return {"actionmesh_v2": (3042, "ActionMesh V2"), **goals_3d.family_infos(goals_3d.ANIMATE_MESH)}

    @staticmethod
    def get_lora_dir(base_model_type):
        return base_model_type

    @staticmethod
    def query_model_def(base_model_type, model_def):
        return {
            "group": goals_3d.ANIMATE_MESH,
            "image_outputs": True,
            "mesh_outputs": True,
            "model_upsamplers": {"spatial": "3d", "temporal": "3d"},  # generate() runs the 3D Refiner and the Texturer itself, before the animation
            "device_explicit": True,
            "cuda_graphs": ["transformer"],
            "dtype": "bf16",
            "image_prompt_types_allowed": "",
            "guide_custom_choices": {"choices": [("Motion Video", "V")], "letters_filter": "V", "default": "V", "label": "Control Video"},
            "reference_video_enabled": True,
            "skip_video_guide_preprocess": True,  # generate() reads its frames from the file
            "keep_frames_video_guide_not_supported": True,
            "video_guide_label": "Control Video (the motion of one subject)",
            "custom_guide": {"id": "custom_guide", "name": "Mesh", "label": "Input Mesh (optional, in the pose of the first frame; made from it when empty)", "type": "file",
                             "default": None, "required": False, "file_types": MESH_FILE_TYPES},
            "prompt_description": "Asset Name / Description (optional, used for file names)",
            "prompt_optional": True,  # the prompt only names the output files
            "no_negative_prompt": True,
            "embedded_guidance": False,
            "NAG": False,
            "inference_steps": True,
            "guidance_max_phases": 1,
            "capability_overrides": {"text_to_3d": False},
            "profiles_dir": [base_model_type],
            "custom_settings": [one.copy() for one in CUSTOM_SETTINGS],
            "prompt_enhancer_def": {"selection": [], "labels": {}, "default": ""},
            "infos": INFOS,
            "prompt_infos": PROMPT_INFOS,
            "deepy_infos": DEEPY_INFOS,
            "deepy_prompt_infos": DEEPY_PROMPT_INFOS,
            "specialities": [{"name": "video to animated mesh", "aliases": ["mesh animation", "motion capture", "video to 4D", "4D", "animated 3D", "rigged animation"],
                              "description": "Copies the motion of a video onto a mesh of its subject, given or made from the first frame: a rigged, animated GLB."}],
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return [{"repoId": REPO, "sourceFolderList": [PROJECT, "triposg", "hunyuan3d"],
                 "fileList": [["LICENSE", "actionmesh_v2_mesh_decoupler_bf16.safetensors"], ["triposg_vae_encoder_fp16.safetensors"], ["dinov2_large_fp16.safetensors"]]}]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, save_quantized=False, **kwargs):
        from .actionmesh_v2_main import model_factory

        model = model_factory(model_filename, model_type, base_model_type, save_quantized=save_quantized)
        return model, {"pipe": model.pipe(), "budgets": {"decoupler": 100}}  # one pass over all its copies per mesh: streamed

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update({
            "image_mode": 1,
            "video_prompt_type": "V",
            "num_inference_steps": 15,
            "guidance_scale": 1.4,
            "batch_size": 1,
            "prompt_enhancer": "",
        })
