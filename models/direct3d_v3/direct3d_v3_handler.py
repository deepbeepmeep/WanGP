# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from models import goals_3d
from preprocessing.rembg.assets import OBJECT_MODEL

from .prompts import DIRECT3D_V3_DEEPY_INFOS, DIRECT3D_V3_DEEPY_PROMPT_INFOS, DIRECT3D_V3_INFOS, DIRECT3D_V3_PROMPT_INFOS

ARCHITECTURE = "direct3d_v3"
REPO, PROJECT = "DeepBeepMeep/3D", "direct3d_v3"
MESH_FILE_TYPES = [".glb", ".obj", ".ply", ".stl"]
CUSTOM_SETTINGS = [
    {"id": "level", "name": "Refinement Level", "label": "Refinement Level", "type": "dropdown", "default": 1024,
     "choices": [("512 (1 Stage, Fast)", 512), ("1024 (2 Stages, Recommended)", 1024), ("1536 (3 Stages, Finest)", 1536)],
     "info": "Grid of the final stage: each level adds a stage on a finer grid and takes several times longer."},
    {"id": "max_faces", "name": "Max Faces", "label": "Max Faces (0 = 4M)", "type": "int", "min": 0, "max": 5000000, "inc": 100000,
     "default": 0, "info": "Reduces the refined mesh to this number of faces (quadric decimation)."},
    {"id": "max_tokens", "name": "Max Surface Patches", "label": "Max Surface Patches (VRAM)", "type": "int", "min": 20000, "max": 400000, "inc": 10000,
     "default": 180000, "info": "Surface patches a stage may refine; a mesh needing more is scaled down inside the grid. Lower it if VRAM runs out."},
]


class family_handler:
    @staticmethod
    def query_supported_types():
        return [ARCHITECTURE]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "direct3d_v3"

    @staticmethod
    def query_family_infos():
        return {"direct3d_v3": (3045, "Direct3D-V3"), **goals_3d.family_infos(goals_3d.REFINE_MESH)}

    @staticmethod
    def get_lora_dir(base_model_type):
        return base_model_type

    @staticmethod
    def query_model_def(base_model_type, model_def):
        return {
            "group": goals_3d.REFINE_MESH,
            "image_outputs": True,
            "mesh_outputs": True,
            "device_explicit": True,
            "dtype": "bf16",
            "image_ref_choices": {"choices": [("Object Image", "I")], "letters_filter": "I", "default": "I"},
            "one_image_ref_needed": True,
            "one_image_ref_only": True,
            "image_refs_keep_alpha": True,
            "background_removal_model": OBJECT_MODEL,  # BiRefNet, as upstream: no cast shadows in the object cutout
            "fit_into_canvas_image_refs": 0,
            "prompt_description": "Asset Name / Description (optional, used for file names)",
            "prompt_optional": True,  # the prompt only names the output files
            "no_negative_prompt": True,
            "embedded_guidance": False,
            "NAG": False,
            "inference_steps": True,
            "guidance_max_phases": 1,
            "profiles_dir": [base_model_type],
            "custom_guide": {"id": "custom_guide", "name": "Mesh", "label": "Input Mesh (.glb/.obj/.ply/.stl)", "type": "file", "default": None,
                             "required": True, "file_types": MESH_FILE_TYPES},
            "custom_settings": [one.copy() for one in CUSTOM_SETTINGS],
            "prompt_enhancer_def": {"selection": [], "labels": {}, "default": ""},
            "infos": DIRECT3D_V3_INFOS,
            "prompt_infos": DIRECT3D_V3_PROMPT_INFOS,
            "deepy_infos": DIRECT3D_V3_DEEPY_INFOS,
            "deepy_prompt_infos": DIRECT3D_V3_DEEPY_PROMPT_INFOS,
            "specialities": [{"name": "3D mesh refinement", "aliases": ["mesh detail", "refine mesh", "high-resolution geometry", "3D upscaling"],
                              "description": "Adds fine geometric detail (engravings, ornaments, sharp edges) to a coarse mesh from a picture of the same "
                                             "object, or better a normal map of it; geometry only, same frame as the input."}],
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return [{"repoId": REPO, "sourceFolderList": [PROJECT, "dinov3_vith16plus"],
                 "fileList": [["LICENSE"], ["dinov3_vith16plus_lvd1689m_bf16.safetensors", "LICENSE_DINOv3.md"]]}]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, save_quantized=False, **kwargs):
        from .direct3d_v3_main import model_factory

        model = model_factory(model_filename, model_type, base_model_type, save_quantized=save_quantized)
        return model, model.pipe()

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update({
            "image_mode": 1,
            "video_prompt_type": "I",
            "num_inference_steps": 15,
            "guidance_scale": 4.0,
            "batch_size": 1,
            "remove_background_images_ref": 1,
            "prompt_enhancer": "",
        })
