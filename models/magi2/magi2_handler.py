# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import re
from pathlib import Path

import torch

from shared.utils.hf import build_hf_url
from .infos import (MAGI2_DEEPY_INFOS, MAGI2_DEEPY_PROMPT_INFOS, MAGI2_INFOS, MAGI2_PROMPT_INFOS, MAGI2_REFINER_DEEPY_INFOS,
                    MAGI2_REFINER_DEEPY_PROMPT_INFOS, MAGI2_REFINER_INFOS, MAGI2_DECODER_INFOS)

PREVIEW_ARCH = "magi2"
REFINER_ARCH = "magi2_refiner"  # the refiner alone, on a MAGI-2 preview video
REFINED_ARCH = "magi2_1080p"  # the preview stage then the 1080p refiner: its own architecture (25 fps where the preview alone gives 12.5)
MAGI2_REPO = "DeepBeepMeep/Magi_2"
MAGI_HUMAN_REPO = "DeepBeepMeep/MagiHuman"
TEXT_ENCODER_FOLDER = "Qwen3.5-27B"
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
        return [PREVIEW_ARCH, REFINED_ARCH, REFINER_ARCH]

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
        return REFINER_ARCH if base_model_type == REFINER_ARCH else PREVIEW_ARCH  # preview LoRAs for both preview architectures, refiner LoRAs apart

    @staticmethod
    def get_rgb_factors(base_model_type):
        from shared.RGB_factors import get_rgb_factors

        return get_rgb_factors("wan", "ti2v_2_2")

    @staticmethod
    def query_model_def(base_model_type, model_def):
        refined, refiner_only = base_model_type == REFINED_ARCH, base_model_type == REFINER_ARCH
        extra = {
            "tiny_vae_architecture": "ti2v_2_2",
            "size": "large",
            "returns_audio": True,
            "multimedia_generation": True,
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
            "text_encoder_URLs": [build_hf_url(MAGI2_REPO, TEXT_ENCODER_FOLDER, "qwen3_5_27b_text_int8_convrot.safetensors")],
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
                "video_guide_label": "Control Video (a 10 s MAGI-2 Preview clip)",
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
    def query_model_files(computeList, base_model_type, model_def=None):
        turbo = model_def["video_decoder"] == "turbo"
        return [
            {"repoId": MAGI2_REPO, "sourceFolderList": [TEXT_ENCODER_FOLDER], "fileList": [["config.json", "tokenizer.json", "tokenizer_config.json"]]},
            {  # the refiner alone keeps the preview's soundtrack: no audio VAE; the Turbo decoder only when chosen
                "repoId": MAGI_HUMAN_REPO,
                "sourceFolderList": (["stable-audio-open-1.0"] if base_model_type != REFINER_ARCH else []) + (["turbo_vae"] if turbo else []),
                "fileList": ([["model_config.json", "model.safetensors"]] if base_model_type != REFINER_ARCH else []) + ([["TurboV3-Wan22-TinyShallow_7_7.json", "TurboV3-Wan22-TinyShallow_7_7.safetensors"]] if turbo else []),
            },
            {"repoId": "DeepBeepMeep/Wan2.2", "sourceFolderList": [""], "fileList": [["Wan2.2_VAE.safetensors"]]},
        ]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, quantizeTransformer=False, text_encoder_quantization=None, dtype=torch.bfloat16,
                   VAE_dtype=torch.float32, mixed_precision_transformer=False, save_quantized=False, submodel_no_list=None, text_encoder_filename=None, **kwargs):
        from .magi2_model import Magi2Model

        model = Magi2Model(model_filename, model_type, base_model_type, model_def, text_encoder_filename=text_encoder_filename, save_quantized=save_quantized, VAE_dtype=VAE_dtype)
        pipe = {"transformer": model.transformer, "text_encoder": model.text_encoder, "vae": model.vae.model}
        if model.turbo_vae is not None:
            pipe["turbo_vae"] = model.turbo_vae
        if model.audio_vae is not None:
            pipe["audio_vae"] = model.audio_vae.vae_model
        if model.refiner is not None and model.refiner is not model.transformer:
            pipe["transformer2"] = model.refiner
        return model, pipe

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        pass

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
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
