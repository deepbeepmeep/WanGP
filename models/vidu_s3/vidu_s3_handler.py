# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import torch

from models.help_shared import merge_help
from shared.utils.hf import build_hf_url
from .enhancer import VIDU_S3_AVATAR_ENHANCER_PROMPT, VIDU_S3_AVATAR_VISION_PROMPT, VIDU_S3_ENHANCER_PROMPT, VIDU_S3_VISION_PROMPT
from .infos import VIDU_S3_AVATAR_HELP, VIDU_S3_DECODER_INFOS, VIDU_S3_EDITING_HELP, VIDU_S3_TEXT_ENCODER_INFOS

VIDU_S3_REPO = "DeepBeepMeep/Vidu-S3"
EDITING_MINI = "vidu_s3_editing_mini"
AVATAR_MINI = "vidu_s3_avatar_mini"
TEXT_ENCODER_FOLDER = "t5gemma-9b-9b-prefixlm-it"
TEXT_ENCODER_W4A8 = "w4a8"  # the Text Encoder config of the 4-bit encoder


def text_encoder_url(suffix):
    return build_hf_url(VIDU_S3_REPO, TEXT_ENCODER_FOLDER, f"{TEXT_ENCODER_FOLDER}_{suffix}.safetensors")


def text_encoder_configs():
    """The Text Encoder choice (the first config group, the Video Decoder the second): Auto follows the Text Encoder Quantization setting."""
    return {"_name": "Text Encoder", "_default_label": "Auto (Text Encoder Quantization)", "_infos": VIDU_S3_TEXT_ENCODER_INFOS,
            TEXT_ENCODER_W4A8: {"name": "T5Gemma W4A8 (4-bit)", "text_encoder_URLs": [text_encoder_url("w4a8")]}}


# the cached frames' keys and values of the causal backbones, kept in VRAM as far as it allows and in RAM beyond whatever the choice
KV_CACHE_SETTING = {"id": "kv_cache", "name": "KV Cache", "label": "KV Cache (Keys and Values of the Frames Already Made)", "type": "dropdown", "default": "bf16",
                    "choices": [("16-bit: Exact", "bf16"), ("INT8: Half the Memory, Slightly Different Result", "int8")]}


class family_handler:
    @staticmethod
    def query_supported_types():
        return [EDITING_MINI, AVATAR_MINI]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "vidu_s3"

    @staticmethod
    def query_family_infos():
        return {"vidu_s3": (72, "Vidu S3")}

    @staticmethod
    def get_lora_dir(base_model_type):
        return base_model_type

    @staticmethod
    def query_model_def(base_model_type, model_def):
        if base_model_type == AVATAR_MINI:
            return family_handler._avatar_model_def(model_def)
        extra_model_def = {
            "group": "vidu_s3",
            "fps": 24,
            "frames_minimum": 5,
            "frames_steps": 4,
            "latent_size": 4,
            "frames_selection_maximum": 24 * 600 + 1,
            "sliding_window": False,
            "cuda_graphs": ["transformer", "transformer2"],
            "guidance_max_phases": 0,
            "lock_inference_steps": True,
            "no_negative_prompt": True,
            "keep_frames_video_guide_not_supported": True,
            "skip_video_guide_preprocess": True,  # the model reads the Control Video itself, chunk after chunk (shared.utils.live_stream)
            "streaming_output": True,  # each edited chunk is shown live (a video gallery item playing the stream), the recording is the output
            # DLSS applied by the model to each chunk it makes (the live view and the recording show it); the only upsamplers offered
            "model_upsamplers": {"spatial": ["dlss5"], "temporal": ["dlssg"]},
            "camera_guide": True,
            "supports_early_stop": True,  # Early Stop ends the edit and keeps what was edited (Abort keeps nothing)  # the Control Video input offers the cameras of the machine (shared.gradio.camera_picker), read live by the model
            # a video file read on its own clock: frames skipped while the edit is slower than real time (cameras always give their newest frames)
            "custom_settings": [{"id": "frame_skipping", "name": "Pace", "label": "Pace and Frame Rate (Real Time: Frames Skipped Evenly When the Edit Is Slower)", "type": "dropdown", "default": "off",
                                 "choices": [("Every Frame at 24 fps (Slower than Real Time)", "off"), ("Real Time, up to 24 fps", "on"),
                                             ("Real Time, Unlock FPS (Up to the Video's or Camera's Own Frame Rate)", "unlock")]},
                                # figures in the upper left corner of the live view (not of the recording)
                                {"id": "live_stats", "name": "Stats Overlay", "label": "Stats Overlay (Live View: FPS, Time per Chunk, Speed)", "type": "dropdown", "default": "off",
                                 "choices": [("Off", "off"), ("On", "on")]}, KV_CACHE_SETTING],
            "guide_custom_choices": {
                "choices": [("Edit the Control Video", "UV"), ("Edit the Control Video with Reference Images", "UVI")],
                "default": "UV",
                "letters_filter": "UVI",
                "label": "Type of Edit",
                "scale": 3,
            },
            "video_guide_label": "Video to Edit",
            "fit_into_canvas_image_refs": 0,
            "no_background_removal": True,
            "config_file": "models/vidu_s3/configs/vidu_s3_editing_mini.json",
            "text_encoder_folder": TEXT_ENCODER_FOLDER,
            "text_encoder_URLs": [text_encoder_url(suffix) for suffix in ("bf16", "int8_convrot")],
            # the enhancer writes the six-section edit caption: it sees the Control Video's first frame (or the camera's picture) as its Control
            # Image, to name who or what is edited, and the reference images; without the video it has nothing to name, so it requires it
            "prompt_enhancer_def": {"selection": ["TI"], "labels": {"TI": "An Edit Caption from the Instruction, the Video to Edit and the Reference Images"}, "default": ""},
            "prompt_enhancer_control_video_frame": True, "prompt_enhancer_requires_control_video": True,
            "text_prompt_enhancer_instructions": VIDU_S3_ENHANCER_PROMPT, "video_prompt_enhancer_instructions": VIDU_S3_ENHANCER_PROMPT,
            "text_prompt_enhancer_max_tokens": 1536, "video_prompt_enhancer_max_tokens": 1536,
            "image_prompt_enhancer_vision_instructions": VIDU_S3_VISION_PROMPT,
            "video_decoder": "light",
            "system_configs": text_encoder_configs(),
            "system_configs2": {"_name": "Video Decoder", "_default_label": "LightVAE (real time)", "_infos": VIDU_S3_DECODER_INFOS,
                                "full": {"name": "Wan 2.2 VAE (higher quality)", "video_decoder": "full"}},
        }
        extra_model_def.update(model_def)
        return merge_help(extra_model_def, VIDU_S3_EDITING_HELP)

    @staticmethod
    def _avatar_model_def(model_def):
        extra_model_def = {
            "group": "vidu_s3",
            "fps": 24,
            "frames_minimum": 13,  # the head frame, then 0.5 s chunks of 12 frames
            "frames_steps": 12,
            "latent_size": 12,
            "frames_selection_maximum": 24 * 600 + 1,
            "sliding_window": False,
            "guidance_max_phases": 0,
            "lock_inference_steps": True,
            "no_negative_prompt": True,
            "skip_prompt_template": True,  # prompt timelines are JSON: no {variable} macros
            "prompt_segments": True,  # [/duration=...] and [/refs=...] segments, followed by the model itself in one generation
            # the Directions panel of the live gallery item (shared.utils.live_stream): instructions with a duration and up to three reference
            # images, applied from the next chunk while the video is made
            "live_controls": {"instructions": {"label": "Directions", "placeholder": "What the person does next (gestures, expressions, camera)",
                                               "help": "Tell the avatar what to do next, part by part, while the video is made",
                                               "seconds": {"min": 0.5, "max": 20, "step": 0.5, "default": 3}, "max_references": 3}},
            # the backbone's blocks once the cache is full (its 25 audio tokens and small video chunks are launch-bound eager: 3x faster at 480p);
            # the refiner's at small sizes only (avatar_model.REFINER_GRAPH_FRAME_TOKENS)
            "cuda_graphs": ["transformer", "transformer2"],
            "streaming_output": True,  # each 0.5 s chunk is shown live (a video gallery item playing the stream), the recording is the output
            # DLSS applied by the model to each chunk it makes (the live view and the recording show it); the only upsamplers offered
            "model_upsamplers": {"spatial": ["dlss5"], "temporal": ["dlssg"]},
            "supports_early_stop": True,
            "image_prompt_types_allowed": "S",  # the portrait: the first frame
            "any_audio_prompt": True,
            "audio_guide_label": "Driving Audio (Voice or Song)",
            "microphone_guide": True,  # the audio input offers the microphones of the machine (shared.gradio.microphone_picker), read live by the model
            # the live view plays the driving audio with its frames (a file's: a live microphone is never played back, it would echo)
            "custom_settings": [{"id": "live_audio", "name": "Live Audio", "label": "Live Audio (Play the Driving Audio in the Live View: Smooth When the Video Is Made in Real Time, as at 480p)",
                                 "type": "dropdown", "default": "off", "choices": [("Off", "off"), ("On", "on")]},
                                KV_CACHE_SETTING],
            "video_length_not_limited_by_audio": True,  # the model stops with its audio itself (a live microphone's placeholder is one second long)
            "image_ref_choices": {"choices": [("No Reference Image", ""), ("Reference Images (Outfits, Props, Backgrounds)", "I")], "letters_filter": "I", "default": "",
                                  "label": "Reference Images"},
            "fit_into_canvas_image_refs": 0,
            "no_background_removal": True,
            "config_file": "models/vidu_s3/configs/vidu_s3_avatar_mini.json",
            # the enhancer writes the timeline of seven-section captions; it can see the portrait and references (I) and read a transcript of
            # the driving audio (W), to time gestures and expressions to what is said
            "prompt_enhancer_def": {"selection": ["TI", "TIW"], "default": "",
                                    "labels": {"TI": "Avatar Captions from the Direction, the Portrait and the Reference Images",
                                               "TIW": "Avatar Captions from the Direction, the Portrait, the Reference Images and the Words Spoken"}},
            "text_prompt_enhancer_instructions": VIDU_S3_AVATAR_ENHANCER_PROMPT, "video_prompt_enhancer_instructions": VIDU_S3_AVATAR_ENHANCER_PROMPT,
            "text_prompt_enhancer_max_tokens": 3072, "video_prompt_enhancer_max_tokens": 3072,
            "image_prompt_enhancer_vision_instructions": VIDU_S3_AVATAR_VISION_PROMPT,
            "text_encoder_folder": TEXT_ENCODER_FOLDER,
            "text_encoder_URLs": [text_encoder_url(suffix) for suffix in ("bf16", "int8_convrot")],
            "video_decoder": "light",
            "system_configs": text_encoder_configs(),
            "system_configs2": {"_name": "Video Decoder", "_default_label": "LightVAE (real time)", "_infos": VIDU_S3_DECODER_INFOS,
                                "full": {"name": "Wan 2.2 VAE (higher quality)", "video_decoder": "full"}},
        }
        extra_model_def.update(model_def)
        return merge_help(extra_model_def, VIDU_S3_AVATAR_HELP)

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        light = model_def["video_decoder"] == "light"  # the LightVAE decoder only when chosen (the full one is in the Wan 2.2 VAE file)
        avatar = base_model_type == AVATAR_MINI
        return [
            *([{"repoId": VIDU_S3_REPO, "sourceFolderList": ["vidu_s3"], "fileList": [["vidu_s3_dac_encoder_fp32.safetensors"]]},
               {"repoId": "DeepBeepMeep/Wan2.1", "sourceFolderList": ["wav2vec"], "fileList": [["config.json", "feature_extractor_config.json", "model.safetensors",
                "preprocessor_config.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]]}] if avatar else []),
            {"repoId": VIDU_S3_REPO, "sourceFolderList": [TEXT_ENCODER_FOLDER] + (["vidu_s3"] if light else []),
             "fileList": [["config.json", "generation_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json"]]
                         + ([["vidu_s3_lightvae_decoder_bf16.safetensors"]] if light else [])},
            {"repoId": "DeepBeepMeep/Wan2.2", "sourceFolderList": [""], "fileList": [["Wan2.2_VAE.safetensors"]]},
        ]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, quantizeTransformer=False, text_encoder_quantization=None, dtype=torch.bfloat16,
                   VAE_dtype=torch.float32, mixed_precision_transformer=False, save_quantized=False, submodel_no_list=None, text_encoder_filename=None, **kwargs):
        if base_model_type == AVATAR_MINI:
            from .avatar_model import ViduS3AvatarModel as Model
        else:
            from .vidu_s3_model import ViduS3EditingModel as Model
        model = Model(model_filename, model_def, text_encoder_filename, dtype=dtype, VAE_dtype=VAE_dtype, save_quantized=save_quantized, model_type=model_type)
        pipe = {"transformer": model.backbone, "transformer2": model.refiner, "text_encoder": model.text_encoder.model, "vae": model.vae.model}
        if base_model_type == AVATAR_MINI:  # the audio encoders run once per video, before the chunks
            pipe.update({"audio_encoder": model.wav2vec, "dac_encoder": model.dac})
        # the backbone, refiner and VAE run one after the other for every chunk: they stay loaded together (the text encoder leaves VRAM);
        # their residency follows the memory profile (its budgets and VRAM preload)
        co_tenants = {"transformer": ["transformer2", "vae"], "transformer2": ["transformer", "vae"], "vae": ["transformer", "transformer2"]}
        if base_model_type == AVATAR_MINI:  # a live audio source is encoded chunk by chunk, between them: its encoders (< 1 GB) stay beside them
            chunk_models = ["transformer", "transformer2", "vae", "audio_encoder", "dac_encoder"]
            co_tenants = {name: [other for other in chunk_models if other != name] for name in chunk_models}
        return model, {"pipe": pipe, "coTenantsMap": co_tenants}

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        if settings_version < 2.85:  # the Text Encoder choice became the first config group, the Video Decoder the second
            decoder, encoder, third, user = (str(ui_defaults.get("config", "")).split(",") + [""] * 4)[:4]
            ui_defaults["config"] = ",".join((encoder, decoder, third, user)).rstrip(",")

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        inputs.update({"guidance_scale": 1.0, "num_inference_steps": 3 if base_model_type == AVATAR_MINI else 2})

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        if base_model_type == AVATAR_MINI:
            ui_defaults.update({"image_prompt_type": "S", "audio_prompt_type": "A", "video_prompt_type": "", "multi_prompts_gen_type": "FG", "guidance_scale": 1.0,
                                "num_inference_steps": 3, "video_length": 361, "resolution": "1088x1920", "custom_settings": {"live_audio": "off", "kv_cache": "bf16"}})
            return
        ui_defaults.update({
            "video_prompt_type": "UV",
            "multi_prompts_gen_type": "FG",  # a caption's lines are one prompt
            "guidance_scale": 1.0,
            "num_inference_steps": 2,
            "video_length": 241,
            "resolution": "1920x1088",
            "custom_settings": {"frame_skipping": "off", "live_stats": "off", "kv_cache": "bf16"},
        })
