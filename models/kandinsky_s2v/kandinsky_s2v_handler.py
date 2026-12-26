# Copyright (c) 2026 Kandinsky Lab. MIT License (see LICENSE).
import torch
from models.help_shared import specialities

LITE_ARCH = "kandinsky_s2v_lite"
PRO_ARCH = "kandinsky_s2v_pro"

LITE_DISTILL_ARCH = "kandinsky_s2v_lite_distill"
PRO_DISTILL_ARCH = "kandinsky_s2v_pro_distill"
WEIGHTS_REPO = "kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers"
OMNI_FOLDER = "Kandinsky-S2V-Omni"
CHUNK_FRAMES = 125  # 32 latent frames: 5 s at 25 fps

INFOS = """
# Kandinsky S2V 1.0

Speech-to-video by Kandinsky Lab: a start image and a voice track become a talking video with lip sync.

- **Inputs**: a start image (the person to animate) and a voice track. The prompt is optional; when left empty, the reference talking-head prompt is used.
- **Length**: the frame count caps the video (125 frames by default). For longer clips, increase it to cover the voice track. Generation continues in 5-second chunks.
- **Resolutions**: 512x512, 768x512 and 512x768, the buckets the model was trained on. The start image is cropped to the chosen one.
- **Base**: 50 steps, guidance 3.0. Leave the negative prompt empty to use the reference default.
- **Distilled**: 16 steps per chunk, no guidance.

Weights: [Lite](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite), [Pro](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro), [Lite distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill), [Pro distill](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-distill). Code: [kandinskylab/kandinsky-s2v](https://github.com/kandinskylab/kandinsky-s2v).
"""

PROMPT_INFOS = """
# Kandinsky S2V prompts

Describe the person and how they talk: framing, lighting, head and shoulder motion, facial expression. The speech itself comes from the voice track, not from the prompt.
"""


def validate_sampling_steps(steps, distilled):
    minimum = 1 if distilled else 2
    if steps < minimum:
        return "Kandinsky S2V Distilled requires at least 1 step" if distilled else "Kandinsky S2V Base requires at least 2 schedule points"
    return None


class family_handler:
    @staticmethod
    def query_supported_types():
        return [LITE_ARCH, PRO_ARCH, LITE_DISTILL_ARCH, PRO_DISTILL_ARCH]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "kandinsky_s2v"

    @staticmethod
    def query_family_infos():
        return {"kandinsky_s2v": (54, "Kandinsky S2V")}

    @staticmethod
    def get_lora_dir(base_model_type):
        return base_model_type

    @staticmethod
    def get_rgb_factors(base_model_type):
        from shared.RGB_factors import get_rgb_factors

        return get_rgb_factors("hunyuan")

    @staticmethod
    def query_model_def(base_model_type, model_def):
        distilled = base_model_type in (LITE_DISTILL_ARCH, PRO_DISTILL_ARCH)
        return {
            "dtype": "bf16",
            "tiny_vae_architecture": "hunyuan",
            "size": "large" if base_model_type in (PRO_ARCH, PRO_DISTILL_ARCH) else "lighter",
            "fps": 25,
            "frames_minimum": 5,
            "frames_steps": 1,  # Only the internal 125-frame chunks need VAE alignment.
            "frames_selection_maximum": 24 * CHUNK_FRAMES,  # 2 minutes
            "sliding_window": False,
            "image_prompt_types_allowed": "S",
            "any_audio_prompt": True,
            "audio_guide_label": "Voice to follow",
            "guidance_max_phases": 0 if distilled else 1,
            "no_negative_prompt": distilled,
            "prompt_optional": True,  # empty: the reference talking-head prompt
            "inference_steps": True,
            "no_background_removal": True,
            "lock_resolutions": True,  # the trained buckets: the start image is cropped to the chosen one
            "resolutions": [("512x512 (1:1)", "512x512"), ("768x512 (3:2)", "768x512"), ("512x768 (2:3)", "512x768")],
            "profiles_dir": [base_model_type],
            "infos": INFOS,
            "specialities": specialities("lip sync"),
            "prompt_infos": PROMPT_INFOS,
        }

    @staticmethod
    def validate_generative_settings(model_type, model_def, inputs):
        architecture = model_def.get("architecture") or model_type
        distilled = architecture in (LITE_DISTILL_ARCH, PRO_DISTILL_ARCH)
        return validate_sampling_steps(inputs["num_inference_steps"], distilled)

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return [
            {
                "repoId": WEIGHTS_REPO,
                "sourceFolderList": ["text_encoder", "tokenizer"],
                "targetFolderList": [OMNI_FOLDER, OMNI_FOLDER],
                "fileList": [
                    ["model.safetensors", "config.json"],
                    ["tokenizer.json", "tokenizer_config.json", "processor_config.json"],
                ],
            },
            {
                "repoId": "DeepBeepMeep/HunyuanVideo",
                "sourceFolderList": ["clip_vit_large_patch14", ""],
                "fileList": [
                    ["text_config.json", "merges.txt", "model.safetensors", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"],
                    ["hunyuan_video_VAE_fp32.safetensors", "hunyuan_video_VAE_config.json"],
                ],
            },
        ]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, quantizeTransformer=False, text_encoder_quantization=None, dtype=torch.bfloat16,
                   VAE_dtype=torch.float32, mixed_precision_transformer=False, save_quantized=False, submodel_no_list=None, text_encoder_filename=None, **kwargs):
        from .kandinsky_s2v_main import model_factory

        model = model_factory(model_filename, model_type, base_model_type, VAE_dtype=VAE_dtype, save_quantized=save_quantized)
        pipe = {
            "transformer": model.transformer,
            "text_encoder": model.text_encoder.model,
            "audio_encoder": model.text_encoder.audio_tower,
            "text_encoder_2": model.clip.model,
            "vae": model.vae,
        }
        return model, pipe

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        distilled = base_model_type in (LITE_DISTILL_ARCH, PRO_DISTILL_ARCH)
        ui_defaults.update({
            "num_inference_steps": 16 if distilled else 50,
            "guidance_scale": 1.0 if distilled else 3.0,
            "video_length": CHUNK_FRAMES,
            "resolution": "512x512",
            "image_prompt_type": "S",
            "audio_prompt_type": "A",
        })
