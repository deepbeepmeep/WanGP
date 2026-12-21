# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from decimal import Decimal

from models import goals_3d
from models.trellis2.settings import CUSTOM_SETTINGS, TEXTURE_CUSTOM_SETTINGS
from preprocessing.rembg.assets import OBJECT_MODEL
from shared import config_groups

REPO = "DeepBeepMeep/3D"
DINO = {"bf16": "dinov2_vitl14_reg_bf16.safetensors", "int8": "dinov2_vitl14_reg_int8_convrot.safetensors"}
MESH_HEADS = ["lito_mesh_voxel_decoder_bf16.safetensors", "lito_ovoxel_head_bf16.safetensors"]
SS = "trellis2_ss_decoder_fp16.safetensors"
SHAPE = "trellis2_shape_decoder_fp16.safetensors"
MATERIAL = "trellis2_texture_decoder_fp16.safetensors"
OUTPUTS = {
    "shape": (MESH_HEADS, [SS, SHAPE]),
    "pbr": (MESH_HEADS, [SS, SHAPE, MATERIAL]),
    "splats": (["lito_voxel_decoder_bf16.safetensors", "lito_gs_decoder_bf16.safetensors"], [SS]),
}
# Previous picker entries and the corresponding checkpoint and output choices.
RETIRED = {
    "flito_splat": ("flito", "", "splats"),
    "flito_4step_mfinit": ("flito", "mf4", "shape"),
    "flito_4step_mfinit_splat": ("flito", "mf4", "splats"),
    "flito_fm_splat": ("flito_fm", "", "splats"),
    "flito_teacher_fm": ("flito_fm", "teacher", "shape"),
    "flito_teacher_fm_splat": ("flito_fm", "teacher", "splats"),
}
OUTPUT_MODES = {"label": "Output", "default": "shape", "choices": [
    ("Shape Only", "shape"), ("Native PBR (Experimental)", "pbr"), ("Gaussian Splats", "splats"),
]}
TEACHER_SETTINGS = [
    {"id": "teacher_steps", "label": "LiTo Teacher Steps", "name": "Teacher Steps", "type": "int", "default": 25, "min": 1, "max": 100, "inc": 1,
     "info": "Only used by the LiTo Teacher checkpoint. DMD always uses four steps."},
    {"id": "teacher_guidance", "label": "LiTo Teacher Guidance", "name": "Teacher Guidance", "type": "float", "default": 3.0, "min": 1.0, "max": 20.0, "inc": 0.1,
     "info": "Only used by the LiTo Teacher checkpoint. Higher guidance can exaggerate details."},
]
HELP = """Use one centered photo or render of a complete object. A transparent background works best. Opaque images use background removal.

**Shape Only** produces a GLB mesh. Select a Texturer in Post Processing to paint it, optionally after a 3D Refiner.
The **SUPRA-Tex PBR** and **Hunyuan3D 2.1 Paint PBR** presets set up both stages with the selected checkpoint.

**Native PBR** creates a GLB with materials from the same image tokens. The experimental head can leave holes or soft details.

**Gaussian Splats** creates a PLY with view-dependent color. Use the orbit viewer to see the appearance change.

Leave mesh processors off for Native PBR and Gaussian Splats. Max Faces simplifies a mesh before export. Texture Size sets the resolution of the baked maps."""
TEXTURE_HELP = """Supply a **static triangle mesh** (GLB, OBJ, PLY or STL) and one picture of the same object. FLiTo generates a material field from the image,
aligns it to the supplied mesh and projects base color, roughness and metallic values onto the surface.
The mesh should be upright (Y up) and face the same way as the object in the picture. Mismatched silhouettes and poses can put colors on the wrong parts.
The mesh gets a new UV layout and materials. Leave Max Faces at zero to keep its triangles. The Texturer in Post Processing uses the same method."""
LICENSE_NOTE = ("Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement. "
                "WanGP uses derivatives with training state removed and weights converted to BF16 or INT8 ConvRot.")


def _native_texture(inputs):
    return inputs.get("model_mode") == "pbr"


class family_handler:
    @staticmethod
    def query_supported_types():
        return ["flito", "flito_fm", "flito_texture"]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def migrate_config(server_config, config_version):
        if config_version >= Decimal("1.40"):
            return False
        from shared.deepy.tool_settings import rename_saved_templates
        return rename_saved_templates(server_config, {"gen_3d": {"FLiTo 1-Step Mesh": "FLiTo 1-Step Native PBR"}})

    @staticmethod
    def query_retired_model_types():
        return {key: entry[0] for key, entry in RETIRED.items()}

    @staticmethod
    def convert_retired_settings(model_type, settings):
        base, checkpoint, output = RETIRED[model_type]
        if output == "splats" or settings.get("model_mode") != "pbr":
            settings["model_mode"] = output
        # Preserve any independently selected finetune.
        config = settings.get("config") or ""
        fields = [field.strip() for field in config.split(",") if "=" in field and field.partition("=")[0].strip() not in ("checkpoint", "decoder")]
        settings["config"] = ", ".join(([f"checkpoint={checkpoint}"] if checkpoint else []) + fields)
        if checkpoint == "teacher":
            custom = dict(settings.get("custom_settings") or {})
            custom.update(teacher_steps=settings.get("num_inference_steps", 25), teacher_guidance=settings.get("guidance_scale", 3.0))
            settings["custom_settings"] = custom
        return base

    @staticmethod
    def query_model_family():
        return "flito"

    @staticmethod
    def query_family_infos():
        return {"flito": (3035, "FLiTo"), **goals_3d.family_infos(goals_3d.IMAGE_TO_3D, goals_3d.TEXTURE_MESH)}

    @staticmethod
    def get_lora_dir(base_model_type):
        return "flito" if base_model_type == "flito_texture" else base_model_type

    @staticmethod
    def query_model_def(base_model_type, model_def):
        texture = base_model_type == "flito_texture"
        fm = base_model_type == "flito_fm"
        if texture:
            info = TEXTURE_HELP
            deepy = ("Supply custom_guide (required static GLB/OBJ/PLY/STL) and one matching picture. Experimental one-step PBR transfer, new UVs. "
                     "Keep custom_settings.max_faces=0 to retain triangles. Also available as temporal_upsampling=flito_texture.")
        else:
            choice = ("4-Step DMD is the default. Choose LiTo Teacher for adjustable steps and guidance (start with 25 and 3)." if fm else
                      "1-Step is the default. Choose 4-Step MF for a different reconstruction.")
            info = f"{HELP}\n\nChoose a **Checkpoint** in Advanced Mode → Configs or apply a generator preset. {choice}"
            checkpoint = ('config="checkpoint=teacher" for LiTo Teacher (custom_settings.teacher_steps and teacher_guidance).' if fm else
                          'config="checkpoint=mf4" for 4-Step MF.')
            deepy = (f'{choice} Leave config empty for the default. Use {checkpoint} '
                     "model_mode=shape for GLB geometry and optional post-processing (temporal_upsampling selects a Texturer), "
                     "pbr for native experimental materials or splats for Gaussian PLY. Only shape supports mesh post-processing.")
        definition = {
            "group": goals_3d.TEXTURE_MESH if texture else goals_3d.IMAGE_TO_3D,
            "mesh_outputs": True, "image_outputs": True, "device_explicit": True, "dtype": "bf16", "cuda_graphs": ["transformer"],
            "mesh_postprocessing": not texture, "mesh_texture": True if texture else _native_texture,
            "image_ref_choices": {"choices": [("Object Image", "I")], "letters_filter": "I", "default": "I"},
            "one_image_ref_needed": True, "one_image_ref_only": True, "image_refs_keep_alpha": True,
            "background_removal_model": OBJECT_MODEL, "fit_into_canvas_image_refs": 0,
            "prompt_description": "Asset Name (optional, used for file names)", "prompt_optional": True,
            "no_negative_prompt": True, "prompt_enhancer_def": {"selection": [], "labels": {}, "default": ""},
            "guidance_max_phases": 0, "embedded_guidance": False, "NAG": False, "inference_steps": False,
            "profiles_dir": [family_handler.get_lora_dir(base_model_type)],
            "infos": f"{info}\n\n**Non-commercial scientific research only.** {LICENSE_NOTE}",
            "prompt_infos": "The picture controls the object. Leave the prompt blank or give the file a short name such as **Tin Robot**.",
            "deepy_infos": f"video_prompt_type=I, one image_refs entry. {deepy} Non-commercial scientific research only.",
            "deepy_prompt_infos": "prompt optionally names the file, e.g. Tin Robot. Text does not change the result.",
            "lock_inference_steps": True, "flito_output": "pbr" if texture else "shape", "flito_steps": 4 if fm else 1,
        }
        if not fm:
            definition["accelerated"] = "native"
        if texture:
            definition["custom_guide"] = {"id": "custom_guide", "type": "file", "name": "Mesh", "label": "Input Mesh (.glb/.obj/.ply/.stl)",
                                          "required": True, "default": None, "file_types": [".glb", ".obj", ".ply", ".stl"]}
            definition["custom_settings"] = [dict(setting) for setting in TEXTURE_CUSTOM_SETTINGS[:2]]
        else:
            definition["model_modes"] = OUTPUT_MODES
            definition["preset_profiles_dir"] = [base_model_type + "_presets", "flito_recipes"]
            definition["custom_settings"] = [dict(CUSTOM_SETTINGS[0], model_mode=["shape", "pbr"]), dict(TEXTURE_CUSTOM_SETTINGS[1], model_mode="pbr")]
            if fm:
                definition["custom_settings"].extend(dict(setting) for setting in TEACHER_SETTINGS)
            definition["system_configs2"] = {"_id": "decoder", "_derived": True,
                                              "pbr": {"flito_output": "pbr"}, "splats": {"flito_output": "splats"}}
        return definition

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        if base_model_type == "flito_texture":
            inputs.update(num_inference_steps=1, guidance_scale=1.0)
            return
        mode = inputs.get("model_mode") or "shape"
        if mode not in OUTPUTS:
            return "Choose Shape Only, Native PBR or Gaussian Splats."
        if mode == "splats" and (inputs.get("spatial_upsampling") or inputs.get("temporal_upsampling")):
            return "Gaussian splats have no mesh surface. Choose Shape Only to run a 3D Refiner or Texturer."

        groups = [model_def.get(key) or {} for key in config_groups.CONFIG_KEYS]
        choices = config_groups.split_config_selection(groups, inputs.get("config"))
        checkpoint = choices[0]
        if checkpoint and checkpoint not in dict(config_groups.get_config_items(groups[0])):
            return f"Unknown FLiTo checkpoint '{checkpoint}'. Choose a checkpoint supported by this model."
        steps = groups[0][checkpoint]["flito_steps"] if checkpoint else model_def["flito_steps"]
        # A separate one-step FLiTo texturing pass can borrow the generator and its material decoder.
        borrow = steps == 1 and inputs.get("temporal_upsampling") == "flito_texture"
        choices[1] = "pbr" if borrow else ("" if mode == "shape" else mode)
        inputs["config"] = config_groups.serialize_config_selection(groups, *choices)
        custom = inputs.get("custom_settings") or {}
        inputs["num_inference_steps"] = custom.get("teacher_steps", 25) if steps == 25 else steps
        inputs["guidance_scale"] = custom.get("teacher_guidance", 3.0) if steps == 25 else 1.0

    @staticmethod
    def resolve_runtime_model_def(model_def, runtime_context):
        return dict(model_def, flito_dino=DINO.get(runtime_context["transformer_quantization"], DINO["bf16"]))

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        # The unresolved definition supplies the full inventory to Models Manager.
        if model_def is not None and "flito_dino" in model_def:
            encoders = [model_def["flito_dino"]]
            outputs = [model_def["flito_output"]]
        else:
            encoders = DINO.values()
            outputs = ["pbr"] if base_model_type == "flito_texture" else OUTPUTS
        files = [list(dict.fromkeys(name for mode in outputs for name in OUTPUTS[mode][index])) for index in (0, 1)]
        return [{"repoId": REPO, "sourceFolderList": ["flito", "trellis2"], "fileList": [[*encoders, *files[0]], files[1]]}]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, save_quantized=False, **kwargs):
        from .pipeline import Pipeline

        pipeline = Pipeline(model_filename[0], model_type, base_model_type, model_def, save_quantized)
        return pipeline, pipeline.pipe()

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update(image_mode=1, video_prompt_type="I", batch_size=1, num_inference_steps=model_def["flito_steps"], guidance_scale=1.0,
                           remove_background_images_ref=1, prompt_enhancer="")
        if base_model_type != "flito_texture":
            ui_defaults["model_mode"] = "shape"
