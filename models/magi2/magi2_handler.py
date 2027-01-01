# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import re
from pathlib import Path

import torch

from shared.utils import checkpoint_quantization as checkpoint_quant
from shared.utils.hf import build_hf_url, resolve_sharded_checkpoint
from .full import S4_SOLVER, S4_STEPS, SCALE_MODULES, SINGLE_FILE_MODULES
from .infos import (MAGI2_DEEPY_INFOS, MAGI2_DEEPY_PROMPT_INFOS, MAGI2_INFOS, MAGI2_PROMPT_INFOS, MAGI2_REFINER_DEEPY_INFOS,
                    MAGI2_REFINER_DEEPY_PROMPT_INFOS, MAGI2_REFINER_INFOS, MAGI2_DECODER_INFOS)

PREVIEW_ARCH = "magi2"
FULL_ARCH = "magi2_full"
FULL_FOLDER = "MAGI-2-NVFP4"
FULL_QTIP_TYPES = {"qtip2": "magi2_full_q2", "qtip15": "magi2_full_q1_5"}
REFINER_ARCH = "magi2_refiner"  # the refiner alone, on a MAGI-2 preview video
REFINED_ARCH = "magi2_1080p"  # the preview stage then the 1080p refiner: its own architecture (25 fps where the preview alone gives 12.5)
MAGI2_REPO = "DeepBeepMeep/Magi_2"
MAGI_HUMAN_REPO = "DeepBeepMeep/MagiHuman"
TEXT_ENCODER_FOLDER = "Qwen3.5-27B"
VISION_FOLDER = f"{TEXT_ENCODER_FOLDER}/vision"
VISION_FILE = "qwen3_5_27b_vision_int8_convrot.safetensors"
TEXT_ENCODER_URL = build_hf_url(MAGI2_REPO, TEXT_ENCODER_FOLDER, "qwen3_5_27b_text_int8_convrot.safetensors")
PROMPTS = Path(__file__).parent / "prompts"


CAPTION_IMAGE_RULES = """
The clip starts from the given image: its first frame is that image. Describe the subjects, their clothing, positions and the setting
exactly as the image shows them (never change a person's look, gender or age), keep the image's framing at 00:00.0, and let the action
start from what the image shows. Speakers are subjects seen in the image whenever they are visible in it.
"""


def _caption_instructions(image):
    """WanGP's MAGI-2 caption compiler: the compact layout the model's text encoder reads (what upstream's compact renderer makes of a
    JSON caption), written directly so that local enhancers with a few thousand tokens produce it reliably."""
    text = (PROMPTS / "caption_t2v.md").read_text(encoding="utf-8")
    return text.replace("\nRules:\n", CAPTION_IMAGE_RULES + "\nRules:\n", 1) if image else text


def _enhancer_instructions(name):
    """MAGI-2's own caption compilers (Apache-2.0, SandAI): the user prompt is sent as the message, so i2v's inline input block goes."""
    text = (PROMPTS / name).read_text(encoding="utf-8")
    return re.sub(r"=+\nInput Variables\n=+\n.*?(?==+\n)", "", text, flags=re.S)


class family_handler:
    @staticmethod
    def query_supported_types():
        return [PREVIEW_ARCH, REFINED_ARCH, REFINER_ARCH, FULL_ARCH]

    @staticmethod
    def query_retired_files(model_type):
        if model_type == FULL_ARCH or model_type in FULL_QTIP_TYPES.values():
            return [f"{TEXT_ENCODER_FOLDER}/model.safetensors-00011-of-00011.safetensors"]
        return []

    @staticmethod
    def query_retired_model_types():
        # Full keeps its model ID for Q4. Older jobs selected other releases via config.
        return {FULL_ARCH: FULL_ARCH}

    @staticmethod
    def convert_retired_settings(model_type, settings):
        from shared.utils.generation_overrides import set_override
        choice, remaining = None, []
        for field in (settings.get("config") or "").split(","):
            key, _, value = field.partition("=")
            if key.strip() == "weights":
                choice = value.strip()
            elif field.strip():
                remaining.append(field.strip())
        if choice is None:
            return model_type
        settings["config"] = ", ".join(remaining)
        if choice in FULL_QTIP_TYPES:
            return FULL_QTIP_TYPES[choice]
        if choice in ("w4a8", "int4", "nvfp4"):
            preference = "w4a4" if choice == "int4" else choice
            settings["overrides"] = set_override(settings.get("overrides") or "", "transformer_quantization", preference)
        return model_type

    @staticmethod
    def query_family_maps():
        return {REFINED_ARCH: PREVIEW_ARCH}, {PREVIEW_ARCH: [REFINED_ARCH]}

    @staticmethod
    def query_model_family():
        return "magi"

    @staticmethod
    def query_family_infos():
        return {}  # the MAGI family, declared by models/magi_human

    @staticmethod
    def get_lora_dir(base_model_type):
        return PREVIEW_ARCH if base_model_type == REFINED_ARCH else base_model_type

    @staticmethod
    def get_rgb_factors(base_model_type):
        from shared.RGB_factors import get_rgb_factors

        return get_rgb_factors("wan", "ti2v_2_2")

    @staticmethod
    def query_model_def(base_model_type, model_def):
        if base_model_type == FULL_ARCH:
            from .infos import FULL_INFOS, FULL_PROMPT, FULL_DEEPY_INFOS, FULL_DEEPY_PROMPT

            options = {}
            if model_def.get("sharded_checkpoint"):
                options["system_configs"] = {
                    "_id": "activation_precision", "_name": "Q4 Activations", "_default_label": "More precise",
                    "_infos": "More precise uses a second term to correct activation rounding in NVFP4 and W4A4, "
                              "including routed experts. Faster uses one term. Neither setting changes W4A8 or "
                              "the automatic use of 8-bit activations for INT4 ConvRot on RTX 50 series GPUs.",
                    "fast": {"name": "Faster", "single_term_activations": True},
                }
            return {
                "magi2_full": True, "device_explicit": True, "tiny_vae_architecture": "ti2v_2_2", "size": "large",
                "returns_audio": True, "multimedia_generation": True, "fps": 12.5,
                "frames_minimum": 5, "frames_steps": 1, "max_duration_seconds": 30,
                "sliding_window": False, "image_prompt_types_allowed": "TS",
                "image_ref_choices": {
                    "choices": [("Generate without Reference Images", ""),
                                ("First Reference Image Is the Main Subject and Defines Output Dimensions", "KI"),
                                ("Use Reference Images", "I")],
                    "letters_filter": "KI", "default": "", "label": "Reference Images",
                },
                "reference_image_enabled": True, "return_image_refs_tensor": False, "fit_into_canvas_image_refs": 0,
                "any_image_refs_relative_size": True,
                "image_refs_relative_size": {"label": "Reference Image Size (% of Output Frame Pixels, 0 = Auto)",
                                             "min": 0, "max": 400, "step": 1},
                "no_background_removal": True,
                "guide_custom_choices": {
                    "choices": [("Generate without a Reference Video", ""), ("Use One Reference Video", "V-U"),
                                ("Use Two Reference Videos", "V+-U"), ("Use Three Reference Videos", "V+*-U")],
                    "letters_filter": "V+*-U", "default": "", "label": "Reference Videos",
                },
                "reference_video_enabled": True, "skip_video_guide_preprocess": True, "preprocess_video_guide2": True,
                "video_guide_label": "Reference Video 1", "video_guide2_label": "Reference Video 2", "video_guide3_label": "Reference Video 3",
                "any_audio_prompt": True, "audio_prompt_choices": True, "reference_audio_enabled": True,
                "audio_reference_max_total_duration": 60, "video_length_not_limited_by_audio": True,
                "audio_guide_label": "Audio Reference 1", "audio_guide2_label": "Audio Reference 2", "audio_guide3_label": "Audio Reference 3",
                "audio_prompt_type_sources": {
                    "selection": ["", "A", "AB", "ABD", "K"],
                    "labels": {"": "Generate without an Audio Reference", "A": "Use One Audio Reference",
                               "AB": "Use Two Audio References", "ABD": "Use Three Audio References",
                               "K": "Use Reference Video Soundtracks as Audio References"},
                    "letters_filter": "ABDK", "label": "Audio References", "show_label": True, "default": "",
                },
                "sample_solvers": [("Euler", "euler"), (f"Warped Euler + AB2 Audio ({S4_STEPS} Steps)", S4_SOLVER)],
                "guidance_max_phases": 0, "no_negative_prompt": True,
                "skip_prompt_template": True,  # SandAI captions contain literal JSON braces.
                "prompt_enhancer_def": {
                    "selection": ["T", "T2", "TI", "TI2", "TI1"], "default": "",
                    "labels": {
                        "T": "Text to Video (Timed JSON)",
                        "T2": "Text to Video (Plain Text)",
                        "TI": "Start Image to Video (Timed JSON)",
                        "TI2": "Start Image to Video (Plain Text)",
                        "TI1": "References to Video (Plain Text)",
                    },
                },
                "steps_skipping": ["taylor_1", "taylor_2"],
                "vae_block_size": 16, "profiles_dir": [FULL_ARCH], "video_decoder": "wan",
                "text_encoder_folder": TEXT_ENCODER_FOLDER,
                "text_encoder_URLs": [TEXT_ENCODER_URL],
                "infos": FULL_INFOS, "prompt_infos": FULL_PROMPT, "deepy_infos": FULL_DEEPY_INFOS, "deepy_prompt_infos": FULL_DEEPY_PROMPT,
                **options,
                **model_def,
            }
        refined, refiner_only = base_model_type == REFINED_ARCH, base_model_type == REFINER_ARCH
        extra = {
            "tiny_vae_architecture": "ti2v_2_2",
            "size": "large",
            "returns_audio": True,
            "multimedia_generation": True,
            "skip_prompt_template": True,
            "audio_guidance": True,
            "fps": 25 if refined or refiner_only else 12.5,
            "video_length_locked": 249 if refined or refiner_only else 125,
            "frames_minimum": 249 if refined or refiner_only else 125,
            "frames_steps": 4,
            "sliding_window": False,
            "image_prompt_types_allowed": "TS",
            "sample_solvers": [("UniPC", "unipc")],
            "guidance_max_phases": 1,
            "vae_block_size": 16,
            "profiles_dir": [PREVIEW_ARCH],
            "text_encoder_folder": TEXT_ENCODER_FOLDER,
            "text_encoder_URLs": [TEXT_ENCODER_URL],
            "infos": MAGI2_INFOS,
            "prompt_infos": MAGI2_PROMPT_INFOS,
            "deepy_infos": MAGI2_DEEPY_INFOS,
            "deepy_prompt_infos": MAGI2_DEEPY_PROMPT_INFOS,
            # T / TI: the compact caption (WanGP's compiler); T1 / TI1: SandAI's structured JSON caption compilers, for capable LLMs
            "prompt_enhancer_def": {"selection": ["T", "TI", "T1", "TI1"], "default": "",
                                    "labels": {"T": "A MAGI-2 Caption with Timed Dialogue", "TI": "A MAGI-2 Caption with Timed Dialogue using {image_inputs}",
                                               "T1": "A Structured JSON Caption (SandAI's, for large LLMs)", "TI1": "A Structured JSON Caption using {image_inputs} (SandAI's, for large LLMs)"}},
            "text_prompt_enhancer_instructions": _caption_instructions(False),
            "video_prompt_enhancer_instructions": _caption_instructions(True),
            "text_prompt_enhancer_max_tokens": 2048,
            "video_prompt_enhancer_max_tokens": 2048,
            "text_prompt_enhancer_instructions1": _enhancer_instructions("t2v.md"),
            "video_prompt_enhancer_instructions1": _enhancer_instructions("i2v.md"),
            "text_prompt_enhancer_max_tokens1": 4096,
            "video_prompt_enhancer_max_tokens1": 4096,
        }
        if refined:  # the refiner's layers CUDA graphed where list attention runs (the preview's MoE layers stay eager: their expert streaming
            # plans each bank call on the host, which a graph cannot replay)
            extra.update({"multiple_submodels": True, "refiner_steps": 5, "refiner_shift": 5.0, "refiner_guidance": 2.0, "refiner_noise": 220, "cuda_graphs": ["transformer2"]})
        if refiner_only:
            extra.update({
                "magi2_refiner": True,
                "cuda_graphs": ["transformer"],  # where list attention runs (Triton): Magi2RefinerTransformer.forward
                "refiner_noise": 220,
                "audio_guidance": False,
                "image_prompt_types_allowed": "",
                # the preview to refine is the Control Video, read by the pipeline from its file (no WanGP frame preprocessing): WanGP
                # keeps its soundtrack (audio letter K: its first audio track becomes audio_guide, the output's audio)
                "guide_custom_choices": {"choices": [("Refine the Control Video", "V")], "letters_filter": "V", "default": "V", "label": "Control Video",
                                         "audio_letters": {"V": "K"}, "audio_letters_filter": "K"},
                "video_guide_label": "Control Video (10 s MAGI-2 Preview or Full clip at 12.5 fps)",
                "keep_frames_video_guide_not_supported": True, "skip_video_guide_preprocess": True, "output_audio_is_input_audio": True,
                "profiles_dir": [REFINER_ARCH],
                "infos": MAGI2_REFINER_INFOS,
                "deepy_infos": MAGI2_REFINER_DEEPY_INFOS,
                "deepy_prompt_infos": MAGI2_REFINER_DEEPY_PROMPT_INFOS,
            })
        extra.update({"video_decoder": "wan", "system_configs": {"_id": "video_decoder",
                                                                 "_name": "Video Decoder", "_default_label": "Wan 2.2 VAE (higher quality)", "_infos": MAGI2_DECODER_INFOS,
                                                                 "turbo": {"name": "Turbo (faster)", "video_decoder": "turbo"}}})
        extra.update(model_def)
        return extra

    @staticmethod
    def resolve_runtime_model_def(model_def, server_config):
        if not model_def.get("magi2_full") or not model_def.get("sharded_checkpoint"):
            return model_def
        # Resolve before both the space check and download. Only the selected
        # release supplies the other shards, index and audio statistics.
        choice = checkpoint_quant.select_q4(server_config, checkpoint_quant.formats(model_def),
                                             server_config.get("transformer_quantization"))
        first = next(url for url in model_def["URLs"] if checkpoint_quant.format_of(url) == choice)
        resolved = resolve_sharded_checkpoint(model_def, first)
        single = model_def.get("single_term_activations", False)
        resolved["nvfp4_two_term"] = choice == "nvfp4" and not single and model_def.get("nvfp4_two_term", False)
        resolved["single_term_activations"] = choice == "w4a4" and single
        return resolved

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        turbo = model_def["video_decoder"] == "turbo"
        files = [
            {"repoId": MAGI2_REPO, "sourceFolderList": [TEXT_ENCODER_FOLDER], "fileList": [["config.json", "tokenizer.json", "tokenizer_config.json"]]},
            {"repoId": "DeepBeepMeep/Wan2.2", "sourceFolderList": [""], "fileList": [["Wan2.2_VAE.safetensors"]]},
        ]
        if base_model_type == FULL_ARCH:
            files.append({"repoId": MAGI2_REPO, "sourceFolderList": [VISION_FOLDER], "fileList": [[VISION_FILE]]})
            # Inventory sees every release. Runtime sees just the resolved URL.
            sharded = model_def.get("sharded_checkpoint")
            folders = [url.partition("|")[2] for url in model_def["URLs"]] if sharded else [FULL_FOLDER]
            for folder in folders:
                files.append({"repoId": "mesmertech/" + folder, "sourceFolderList": [""], "targetFolderList": [folder],
                              "fileList": [["audio_latent_stats.safetensors", "LICENSE", "NOTICE"] +
                                           (["model.safetensors.index.json"] if sharded else [])]})
                if sharded and folder in SCALE_MODULES:
                    files.append({"repoId": MAGI2_REPO, "sourceFolderList": [""], "targetFolderList": [folder],
                                  "fileList": [[SCALE_MODULES[folder]]]})
            if not sharded:
                for url in model_def.get("URLs", ()):
                    module = SINGLE_FILE_MODULES.get(Path(url.partition("|")[0]).name)
                    if module is not None:
                        files.append({"repoId": MAGI2_REPO, "sourceFolderList": [""], "fileList": [[module.filename]]})
            return files + [{"repoId": "earlab/EAR_VAE", "sourceFolderList": ["pretrained_weight"], "targetFolderList": [FULL_FOLDER],
                             "fileList": [["ear_vae_44k.pyt"]]}]
        return files + [
            {  # the refiner alone keeps the preview's soundtrack: no audio VAE; the Turbo decoder only when chosen
                "repoId": MAGI_HUMAN_REPO,
                "sourceFolderList": (["stable-audio-open-1.0"] if base_model_type != REFINER_ARCH else []) + (["turbo_vae"] if turbo else []),
                "fileList": ([["model_config.json", "model.safetensors"]] if base_model_type != REFINER_ARCH else []) + ([["TurboV3-Wan22-TinyShallow_7_7.json", "TurboV3-Wan22-TinyShallow_7_7.safetensors"]] if turbo else []),
            },
        ]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, quantizeTransformer=False, text_encoder_quantization=None, dtype=torch.bfloat16,
                   VAE_dtype=torch.float32, mixed_precision_transformer=False, save_quantized=False, submodel_no_list=None, text_encoder_filename=None, **kwargs):
        from .magi2_model import Magi2Model

        model = Magi2Model(model_filename, model_type, base_model_type, model_def, text_encoder_filename=text_encoder_filename,
                           save_quantized=save_quantized, VAE_dtype=VAE_dtype, submodel_no_list=submodel_no_list)
        pipe = {"transformer": model.transformer, "text_encoder": model.text_encoder, "vae": model.vae.model}
        if model.turbo_vae is not None:
            pipe["turbo_vae"] = model.turbo_vae
        if model.audio_vae is not None:
            pipe["audio_vae"] = model.audio_vae if base_model_type == FULL_ARCH else model.audio_vae.vae_model
        if base_model_type == FULL_ARCH:
            pipe["audio_encoder"] = model.audio_encoder
            pipe["vision_encoder"] = model.vision_encoder
        if model.refiner is not None and model.refiner is not model.transformer:
            pipe["transformer2"] = model.refiner
        return model, pipe

    @staticmethod
    def get_custom_prompt_enhancer_instructions(model_type, prompt_enhancer_mode, is_image, enhancer_kwargs):
        if model_type != FULL_ARCH and model_type not in FULL_QTIP_TYPES.values():
            return None, None
        from .full.prompts import instructions
        return instructions(prompt_enhancer_mode, enhancer_kwargs or {})

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        pass

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        if base_model_type == FULL_ARCH:
            if inputs.get("force_fps", "") not in ("", "auto", "12.5", "25", "25.0", 12.5, 25):
                return "MAGI-2 Full supports 12.5 fps (model default) or 25 fps."
            from .full.references import reference_inputs
            try:
                refs = reference_inputs(inputs, inputs.get("image_refs"))
                refs.validate()
                if refs and isinstance(inputs.get("prompt"), str):
                    refs.prompt(inputs["prompt"])
            except (OSError, ValueError) as error:
                return str(error)
            solver = inputs.get("sample_solver") or "euler"
            if solver == S4_SOLVER:
                inputs["num_inference_steps"] = S4_STEPS
            elif solver != "euler":
                return f"Unsupported MAGI-2 Full sampler '{solver}'."

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        if base_model_type == FULL_ARCH:
            ui_defaults.update(num_inference_steps=16, guidance_scale=1.0, flow_shift=7.0, sample_solver="euler", video_length=125,
                               resolution="896x512", image_prompt_type="", video_prompt_type="", audio_prompt_type="",
                               image_refs_relative_size=0, remove_background_images_ref=0, skip_steps_cache_type="", skip_steps_start_step_perc=25)
            return
        if base_model_type == REFINER_ARCH:  # the released refiner settings
            ui_defaults.update({"num_inference_steps": 5, "guidance_scale": 2.0, "flow_shift": 5.0, "sample_solver": "unipc", "video_length": 249,
                                "resolution": "1920x1088", "image_prompt_type": "", "video_prompt_type": "V", "audio_prompt_type": "K"})
            return
        ui_defaults.update({
            "num_inference_steps": 100,
            "guidance_scale": 5.0,
            "audio_guidance_scale": 7.0,
            "flow_shift": 7.0,
            "sample_solver": "unipc",
            "video_length": 249 if base_model_type == REFINED_ARCH else 125,
            "resolution": "1920x1088" if base_model_type == REFINED_ARCH else "896x512",
            "image_prompt_type": "",
        })
