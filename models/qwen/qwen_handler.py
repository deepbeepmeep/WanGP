# Copyright (c) 2025-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from models.help_shared import merge_help
from .infos import qwen_help
import torch
import gradio as gr
from shared.utils.hf import build_hf_url
from .vae_variants import query_vae_files, vae_configs

class family_handler():
    @staticmethod
    def query_model_def(base_model_type, model_def):
        if base_model_type == "qwen_image_21_7B":
            from models.qwen21.qwen21_handler import family_handler as qwen21
            return qwen21.query_model_def(base_model_type, model_def)
        extra_model_def = {
            "image_outputs" : True,
            "sage_v_scaling": True,  # v overflows the fp16 P.V sums of the SageAttention Triton kernels: NaN without scaling
            "device_explicit": base_model_type in ("qwen_image_20B", "qwen_image_edit_20B", "qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B", "qwen_image_layered_20B"),
            "cuda_graphs": ["transformer"],
            "sample_solvers":[
                            ("Default", "default"),
                            ("Lightning", "lightning")],
            "guidance_max_phases" : 1,
            "fit_into_canvas_image_refs": 0,
            "profiles_dir": ["qwen"],
        }
        text_encoder_folder = "Qwen2.5-VL-7B-Instruct"
        extra_model_def["text_encoder_URLs"] = [
            build_hf_url("DeepBeepMeep/Qwen_image", text_encoder_folder, "Qwen2.5-VL-7B-Instruct_bf16.safetensors"),
            build_hf_url("DeepBeepMeep/Qwen_image", text_encoder_folder, "Qwen2.5-VL-7B-Instruct_quanto_bf16_int8.safetensors"),
        ]
        extra_model_def["text_encoder_folder"] = text_encoder_folder
        if base_model_type != "qwen_image_layered_20B":
            extra_model_def["system_configs"] = vae_configs()
            extra_model_def["tiny_vae_architecture"] = "t2v"

        extra_model_def["vae_upsampler"] = [1,2]
        extra_model_def["vae_upsamplers"] = {"qwen_vae_pid(1.5)": [1, 2]}
        extra_model_def["excluded_spatial_upsamplers"] = ["qwen_pid(1.5)"]

        if base_model_type in ["qwen_image_layered_20B"]:
            extra_model_def["specialities"] = [{"name": "layer decomposition", "aliases": ["editable layers"], "description": "Decompose an input image into RGBA layers."}, {"name": "alpha output", "aliases": ["RGBA", "transparent layers"], "description": "Decompose a supplied image into RGBA layers with alpha."}]
            extra_model_def["batch_size_label"] = "Number of Layers"
            extra_model_def["set_video_prompt_type"] = "V"
            extra_model_def["guide_preprocessing"] = {
                "selection": ["V"],
                "labels": {"V": "Control Image"},
                "visible": False,
            }
            extra_model_def["vae_upsampler"] = [1]
            extra_model_def["vae_upsamplers"] = {}
            extra_model_def["excluded_spatial_upsamplers"] = []
            extra_model_def["sample_solvers"] = [("Default", "default")]

        if base_model_type in ["qwen_image_20B"]:
            extra_model_def["inpaint_support"] = True
            extra_model_def["inpaint_video_prompt_type"] = "VA"
            extra_model_def["image_video_prompt_type"] = ""            
            extra_model_def["video_guide_outpainting"] = [2]
            extra_model_def["outpainting_quantize_margins"]= 16
            extra_model_def["model_modes"] = {
                        "choices": [
                            ("LanPaint (2 steps): ~2x slower, easy task", 2),
                            ("LanPaint (5 steps): ~5x slower, medium task", 3),
                            ("LanPaint (10 steps): ~10x slower, hard task", 4),
                            ("LanPaint (15 steps): ~15x slower, very hard task", 5),
                            ],
                        "default": 2,
                        "label" : "Inpainting Method",
                        "image_modes" : [2],
            }

        if base_model_type in ["qwen_image_edit_20B", "qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B"]:
            extra_model_def["inpaint_support"] = True
            if base_model_type in ["qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B"]:
                extra_model_def["inpaint_video_prompt_type"]= "VAG"            
                extra_model_def["inpaint_with_image_ref"]= True            
            extra_model_def["image_ref_inpaint"]=  base_model_type in ["qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B"]
            extra_model_def["image_ref_choices"] = {
            "choices": [
                ("None", ""),
                ("Conditional Image is first Main Subject / Landscape and may be followed by People / Objects", "KI"),
                ("Conditional Images are People / Objects", "I"),
                ],
            "letters_filter": "KI",
            }
            extra_model_def["background_removal_label"]= "Remove Backgrounds only behind People / Objects except main Subject / Landscape" 
            extra_model_def["video_guide_outpainting"] = [2]
            extra_model_def["model_modes"] = {
                        "choices": [
                            ("Lora Inpainting: Inpainted area completely unrelated to masked content", 1),
                            ("Masked Denoising : Inpainted area may reuse some content that has been masked", 0),
                            ("LanPaint (2 steps): ~2x slower, easy task", 2),
                            ("LanPaint (5 steps): ~5x slower, medium task", 3),
                            ("LanPaint (10 steps): ~10x slower, hard task", 4),
                            ("LanPaint (15 steps): ~15x slower, very hard task", 5),
                            ],
                        "default": 1,
                        "label" : "Inpainting Method",
                        "image_modes" : [2],
            }
            extra_model_def["inpaint_color"] = "FF0000"

        if base_model_type in ["qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B"]:
            extra_model_def["guide_preprocessing"] = {
                    "selection": ["", "PV", "DV", "SV", "CV", "V"], #, "MV" 
                    "labels": {"V": "Qwen Raw Format"},
                }

            extra_model_def["mask_strength_always_enabled"] = True

            extra_model_def["mask_preprocessing"] = {
                    "selection": ["", "A"],
                    "visible": True,
                }
        return merge_help(extra_model_def, qwen_help(base_model_type))

    @staticmethod
    def query_supported_types():
        return ["qwen_image_20B", "qwen_image_edit_20B", "qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B", "qwen_image_layered_20B", "qwen_image_21_7B"]

    @staticmethod
    def query_family_maps():
        models_eqv_map = {
            "qwen_image_edit_plus2_20B": "qwen_image_edit_plus_20B",
        }
        models_comp_map = {
            "qwen_image_edit_plus_20B": ["qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B"],
        }
        return models_eqv_map, models_comp_map

    @staticmethod
    def query_model_family():
        return "qwen"

    @staticmethod
    def query_family_infos():
        return {
            "qwen": (1110, "Qwen Image"),
            "qwen_image_2": (1111, "Qwen Image 2.1"),
        }

    @staticmethod
    def get_lora_dir(base_model_type):
        if base_model_type == "qwen_image_21_7B":
            return "qwen21"
        return "qwen"

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        if base_model_type == "qwen_image_21_7B":
            from models.qwen21.qwen21_handler import family_handler as qwen21
            return qwen21.query_model_files(computeList, base_model_type, model_def)
        layered = base_model_type == "qwen_image_layered_20B"
        download_def = [{  
            "repoId" : "DeepBeepMeep/Qwen_image", 
            "sourceFolderList" :  ["Qwen2.5-VL-7B-Instruct"],
            "fileList" : [["merges.txt", "tokenizer_config.json", "config.json", "vocab.json", "video_preprocessor_config.json", "preprocessor_config.json", "chat_template.json"]]
            }]
        if layered:
            download_def.append({"repoId": "DeepBeepMeep/Qwen_image", "sourceFolderList": [""], "fileList": [["qwen_image_layered_vae_bf16.safetensors"]]})
        else:
            download_def += query_vae_files(model_def)
        return download_def

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, quantizeTransformer = False, text_encoder_quantization = None, dtype = torch.bfloat16, VAE_dtype = torch.float32, mixed_precision_transformer = False, save_quantized = False, submodel_no_list = None, text_encoder_filename = None, VAE_upsampling = None, **kwargs):
        if base_model_type == "qwen_image_21_7B":
            from models.qwen21.qwen21_handler import family_handler as qwen21
            return qwen21.load_model(model_filename, model_type, base_model_type, model_def, text_encoder_filename=text_encoder_filename, save_quantized=save_quantized, quantizeTransformer=quantizeTransformer, VAE_dtype=VAE_dtype)
        from .qwen_main import model_factory
        from mmgp import offload

        pipe_processor = model_factory(
            checkpoint_dir="ckpts",
            model_filename=model_filename,
            model_type = model_type, 
            model_def = model_def,
            base_model_type=base_model_type,
            text_encoder_filename=text_encoder_filename,
            quantizeTransformer = quantizeTransformer,
            dtype = dtype,
            VAE_dtype = VAE_dtype, 
            mixed_precision_transformer = mixed_precision_transformer,
            save_quantized = save_quantized,
            VAE_upsampling = VAE_upsampling,
        )

        pipe = {"tokenizer" : pipe_processor.tokenizer, "transformer" : pipe_processor.transformer, "text_encoder" : pipe_processor.text_encoder, "vae" : pipe_processor.vae}

        return pipe_processor, pipe


    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        if base_model_type == "qwen_image_21_7B":
            from models.qwen21.qwen21_handler import family_handler as qwen21
            qwen21.fix_settings(base_model_type, settings_version, model_def, ui_defaults)
        if ui_defaults.get("sample_solver", "") == "": 
            ui_defaults["sample_solver"] = "default"

        if settings_version < 2.32:
            ui_defaults["denoising_strength"] = 1.
                            
    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        if base_model_type == "qwen_image_21_7B":
            from models.qwen21.qwen21_handler import family_handler as qwen21
            return qwen21.update_default_settings(base_model_type, model_def, ui_defaults)
        ui_defaults.update({
            "guidance_scale":  4,
            "sample_solver": "default",
        })            
        if base_model_type in ["qwen_image_edit_20B"]: 
            ui_defaults.update({
                "video_prompt_type": "KI",
                "denoising_strength" : 1.,
                "model_mode" : 0,
            })
        elif base_model_type in ["qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B"]:
            ui_defaults.update({
                "video_prompt_type": "",
                "denoising_strength" : 1.,
                "model_mode" : 0,
            })
        elif base_model_type in ["qwen_image_layered_20B"]:
            ui_defaults.update({
                "video_prompt_type": "V",
            })

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        if model_def.get("qwen21_dwd"):  # its head was trained without CFG
            inputs["guidance_scale"] = 1.0
        if base_model_type in ["qwen_image_20B", "qwen_image_edit_20B", "qwen_image_edit_plus_20B", "qwen_image_edit_plus2_20B"]:
            model_mode = inputs["model_mode"]
            denoising_strength = inputs["denoising_strength"]
            masking_strength = inputs["masking_strength"]
            model_mode_int = None
            if model_mode is not None:
                try:
                    model_mode_int = int(model_mode)
                except (TypeError, ValueError):
                    model_mode_int = None

            if model_mode_int in (2, 3, 4, 5):
                if denoising_strength != 1 or masking_strength != 1:
                    gr.Info("LanPaint forces Denoising Strength and Masking Strength to 1; non-1 values will be ignored.")
            elif denoising_strength < 1 and model_mode_int != 0:
                gr.Info("Denoising Strength will be ignored if Masked Denoising is not used")

        if base_model_type in ["qwen_image_layered_20B"]:
            if inputs.get("image_guide") is None:
                return "Qwen Image Layered requires a Control Image."

    @staticmethod
    def custom_prompt_preprocess(prompt, video_guide_outpainting, model_mode, **kwargs):
        if kwargs.get("base_model_type") == "qwen_image_21_7B" or kwargs.get("model_type") == "qwen_image_21_7B":
            # The 2.1 pipeline owns this instruction for its selectable border methods.
            return prompt
        if model_mode == 0:
            # from wgp import get_outpainting_dims
            outpainting_ratio = (kwargs.get("video_guide_outpainting_ratio") or "").strip()
            if ((len(video_guide_outpainting) and not video_guide_outpainting.startswith("#") and video_guide_outpainting != "0 0 0 0") or (len(outpainting_ratio) > 0 and not video_guide_outpainting.startswith("#"))):
                if not prompt.endswith("."): prompt += "."
                prompt += "Remove the red paddings on the sides and show what's behind them."
        return prompt  


    @staticmethod
    def get_rgb_factors(base_model_type ):
        if base_model_type == "qwen_image_21_7B":
            from models.qwen21.rgb_factors import RGB_FACTORS, RGB_BIAS
            return RGB_FACTORS, RGB_BIAS
        from shared.RGB_factors import get_rgb_factors
        latent_rgb_factors, latent_rgb_factors_bias = get_rgb_factors("qwen")
        return latent_rgb_factors, latent_rgb_factors_bias
