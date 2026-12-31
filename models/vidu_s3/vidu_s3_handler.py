# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import torch

from models.help_shared import merge_help
from shared.config_groups import CONFIG_KEYS, is_legacy_selection, selected_model_configs
from shared.utils.hf import build_hf_url
from shared.utils.live_edit import (DBM_LIGHT_DECODER, edit_co_tenants, editing_options, kv_cache_setting, live_stats_setting, prepare_fps,
                                    restore_control_fps, vae_files, video_decoder_configs, with_tiny_vae_graphs)
from .enhancer import VIDU_S3_AVATAR_ENHANCER_PROMPT, VIDU_S3_AVATAR_VISION_PROMPT, VIDU_S3_ENHANCER_PROMPT, VIDU_S3_VISION_PROMPT
from .infos import VIDU_S3_AVATAR_HELP, VIDU_S3_EDITING_HELP, VIDU_S3_TEXT_ENCODER_INFOS

VIDU_S3_REPO = "DeepBeepMeep/Vidu-S3"
EDITING_MINI = "vidu_s3_editing_mini"
AVATAR_MINI = "vidu_s3_avatar_mini"
TEXT_ENCODER_FOLDER = "t5gemma-9b-9b-prefixlm-it"
TEXT_ENCODER_W4A8 = "w4a8"  # the Text Encoder config of the 4-bit encoder


def text_encoder_url(suffix):
    return build_hf_url(VIDU_S3_REPO, TEXT_ENCODER_FOLDER, f"{TEXT_ENCODER_FOLDER}_{suffix}.safetensors")


def text_encoder_configs():
    """Auto follows the Text Encoder Quantization setting."""
    return {"_id": "text_encoder", "_name": "Text Encoder", "_default_label": "Auto (Text Encoder Quantization)", "_infos": VIDU_S3_TEXT_ENCODER_INFOS,
            TEXT_ENCODER_W4A8: {"name": "T5Gemma W4A8 (4-bit)", "text_encoder_URLs": [text_encoder_url("w4a8")]}}


def video_configs(*, avatar=False):
    encoder = {"_id": "video_encoder", "_name": "Video Encoder", "_default_label": "Wan 2.2 (Original)"}
    if avatar:
        encoder.update({
            "_infos": "With full refinement the last frame guides the next half-second of motion. Tiny VAE encodes that frame faster. "
                      "Portrait and reference images always use Wan 2.2. Direct mode skips feedback.",
            "tiny": {"name": "Tiny VAE (Feedback)", "video_encoder": "tiny"},
        })
    else:
        encoder.update({
            "_infos": "Each update encodes the input video and the last edited frame that guides the next update (feedback). "
                      "Tiny VAE speeds up either or both. It can change motion or fine detail. Reference images always use Wan 2.2.",
            "tiny": {"name": "Tiny VAE (Input and Feedback)", "video_encoder": "tiny"},
            "tiny_source": {"name": "Tiny VAE (Input Only)", "video_encoder": "tiny_source"},
            "tiny_feedback": {"name": "Tiny VAE (Feedback Only)", "video_encoder": "tiny_feedback"},
        })
    return {"video_encoder": "wan", "video_decoder": "light", "system_configs": text_encoder_configs(),
            "system_configs2": encoder, "system_configs3": video_decoder_configs(avatar=avatar)}


class family_handler:
    @staticmethod
    def query_retired_model_types():
        from shared.utils.checkpoint_quantization import retired_types
        return retired_types(EDITING_MINI, AVATAR_MINI)

    @staticmethod
    def convert_retired_settings(model_type, settings):
        from shared.utils.checkpoint_quantization import migrate_settings
        return migrate_settings(model_type, settings)

    @staticmethod
    def query_supported_types():
        return [EDITING_MINI, AVATAR_MINI]

    @staticmethod
    def query_retired_files(model_type):
        if model_type == AVATAR_MINI:
            return ["vidu_s3_avatar_mini_refiner_light.safetensors", "vidu_s3_avatar_mini_steps_v3.safetensors",
                    "vidu_s3_avatar_mini_steps_v6.safetensors"]
        if model_type == AVATAR_MINI + "_q4":
            return [path for fmt in ("w4a8", "nvfp4")
                    for path in family_handler.query_retired_files(AVATAR_MINI + "_" + fmt)]
        if model_type not in ("vidu_s3_avatar_mini_nvfp4", "vidu_s3_avatar_mini_w4a8"):
            return []
        precision = model_type.rsplit("_", 1)[-1]
        from .avatar_options import SLIM_ADAPTER
        older = ["vidu_s3_avatar_mini_nvfp4_mixed.safetensors", SLIM_ADAPTER] if precision == "nvfp4" else []
        older.append(f"vidu_s3_avatar_mini_slim_{precision}.safetensors")
        return older + [f"vidu_s3_avatar_mini_refiner_{kind}_{precision}.safetensors" for kind in ("slim", "slim_v2", "slim_v3", "compact")]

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
            "frames_steps": 1,  # the editor pads and trims a partial final update
            "latent_size": 1,
            "frames_selection_maximum": 24 * 600 + 1,
            "sliding_window": False,
            "device_explicit": True,
            "cuda_graphs": ["transformer", "transformer2"],
            "guidance_max_phases": 0,
            "lock_inference_steps": True,
            "no_negative_prompt": True,
            **editing_options(),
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
            **video_configs(),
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
            "device_explicit": True,
            # Dynamic rings share graphs from the opening portrait. The refiner
            # stays under avatar_model.REFINER_GRAPH_FRAME_TOKENS.
            "cuda_graphs": ["transformer", "transformer2", "dac_encoder", "audio_encoder"],
            "streaming_output": True,  # each 0.5 s chunk is shown live (a video gallery item playing the stream), the recording is the output
            # Applied as each chunk is made, for both live view and the recording.
            "model_upsamplers": {"spatial": "realtime", "temporal": "realtime"},
            "supports_early_stop": True,
            "image_prompt_types_allowed": "S",  # the portrait: the first frame
            "any_audio_prompt": True,
            "audio_guide_label": "Driving Audio (Voice or Song)",
            "microphone_guide": True,  # the audio input offers the microphones of the machine (shared.gradio.microphone_picker), read live by the model
            # the live view plays the driving audio with its frames (a file's: a live microphone is never played back, it would echo)
            "custom_settings": [{"id": "live_audio", "name": "Live Audio", "label": "Live Audio (Play the Driving Audio in the Live View: Smooth When the Video Is Made in Real Time, as at 480p)",
                                 "type": "dropdown", "default": "off", "choices": [("Off", "off"), ("On", "on")]},
                                kv_cache_setting(q4=True)],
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
            **video_configs(avatar=True),
            "light_decoder_file": DBM_LIGHT_DECODER,
        }
        extra_model_def.update(model_def)
        if (model_def.get("avatar_options") or {}).get("pose_adapter"):
            from .infos import VTUBER_HELP
            extra_model_def.update({
                "image_ref_choices": {"choices": [("Start Image Only", ""), ("Add Outfit, Prop or Background References", "I")],
                                      "letters_filter": "I", "default": "", "label": "Extra References (Optional)"},
                "guide_custom_choices": {"choices": [("Extract Pose from Performance", "PV"), ("Use Rendered Pose Map", "UV")],
                                         "default": "PV", "letters_filter": "PUV", "label": "Motion Source"},
                "custom_video_selection": {"label": "Pose Alignment to Start Image", "trigger": "P", "letters_filter": "12",
                                           "choices": [("Auto Alignment", ""), ("Face Alignment", "1"), ("Off", "2")], "default": ""},
                "video_guide_label": "Performance, Webcam or Pose Video", "keep_frames_video_guide_not_supported": True,
                "camera_guide": True, "skip_video_guide_preprocess": True, "streaming_pose": True,
                "custom_settings": [*extra_model_def["custom_settings"], live_stats_setting(),
                                    {"id": "camera_update", "name": "Camera Update", "label": "Webcam With Live Microphone",
                                     "type": "dropdown", "default": "8", "video_prompt_type": "P",
                                     "choices": [("Lower Latency (8 Frames, Experimental)", "8"), ("Original (12 Frames)", "12")]},
                                    {"id": "obs_output", "name": "OBS Output", "label": "OBS Browser Source · Local Only · /gradio_api/wangp_obs",
                                     "type": "dropdown", "default": "off", "video_prompt_type": "P",
                                     "choices": [("Off", "off"), ("On · Video and Microphone", "on")]}],
                "cuda_graphs": [*extra_model_def["cuda_graphs"], "vae"],
                "audio_prompt_choices": True,
                "audio_prompt_type_sources": {"selection": ["K", "A"], "labels": {"K": "Video Soundtrack or Camera Microphone", "A": "Separate Driving Audio"},
                                              "letters_filter": "AK", "label": "Lip Sync", "show_label": True, "default": "K"},
            })
            return merge_help(extra_model_def, VTUBER_HELP)
        definition = merge_help(extra_model_def, VIDU_S3_AVATAR_HELP)
        if (model_def.get("avatar_options") or {}).get("pdd"):
            note = "PDD keeps the three original passes for the opening half-second and uses two passes for each later chunk."
            for key in ("infos", "deepy_infos"):
                definition[key] += "\n\n" + note
        return definition

    @staticmethod
    def resolve_runtime_model_def(model_def, server_config):
        from .avatar_options import resolve_files
        return with_tiny_vae_graphs(resolve_files(model_def))

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        model_def = model_def or {}
        avatar = base_model_type == AVATAR_MINI
        options = (model_def.get("avatar_options") or {}) if avatar else {}
        step_adapter, pose_adapter = options.get("step_adapter"), options.get("pose_adapter")
        return [
            *([{"repoId": VIDU_S3_REPO, "sourceFolderList": [""], "fileList": [[step_adapter]]}] if step_adapter else []),
            *([{"repoId": VIDU_S3_REPO, "sourceFolderList": ["vidu_s3"], "fileList": [["vidu_s3_dac_encoder_fp32.safetensors", *([pose_adapter] if pose_adapter else [])]]},
               {"repoId": "DeepBeepMeep/Wan2.1", "sourceFolderList": ["wav2vec"], "fileList": [["config.json", "feature_extractor_config.json", "model.safetensors",
                "preprocessor_config.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"]]}] if avatar else []),
            {"repoId": VIDU_S3_REPO, "sourceFolderList": [TEXT_ENCODER_FOLDER],
                "fileList": [["config.json", "generation_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json"]]},
            *vae_files(model_def),
            {"repoId": "DeepBeepMeep/Wan2.2", "sourceFolderList": [""], "fileList": [["Wan2.2_VAE.safetensors"]]},
        ]

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, quantizeTransformer=False, text_encoder_quantization=None, dtype=torch.bfloat16,
                   VAE_dtype=torch.float32, mixed_precision_transformer=False, save_quantized=False, submodel_no_list=None, text_encoder_filename=None, **kwargs):
        if base_model_type == AVATAR_MINI:
            from .avatar_model import ViduS3AvatarModel as Model
        else:
            from .vidu_s3_model import ViduS3EditingModel as Model
        options = {"avatar_options": model_def.get("avatar_options")} if base_model_type == AVATAR_MINI else {}
        model = Model(model_filename, model_def, text_encoder_filename, dtype=dtype, VAE_dtype=VAE_dtype, save_quantized=save_quantized, model_type=model_type, **options)
        pipe = {"transformer": model.backbone}
        if model.refiner is not None:
            pipe["transformer2"] = model.refiner
        pipe["text_encoder"] = model.text_encoder.model
        pipe["vae"] = model.vae.model
        if base_model_type == AVATAR_MINI:  # the audio encoders run once per video, before the chunks
            pipe.update({"audio_encoder": model.wav2vec, "dac_encoder": model.dac})
            # Keep live audio beside the video stages. A new direction may stream through the text encoder
            # between two chunks, leaving those stages alone. MMGP manages T5GemmaEncoder inside its wrapper.
            directions = (options.get("avatar_options") or {}).get("stream_directions")
            if directions:
                model.text_encoder.stream_directions = True
                pipe["text_encoder"].encoder._auto_preload_max = 100 * 2**20  # normal encoder budget even on later passes
            chunk_models = [name for name in pipe if directions or name != "text_encoder"]
            co_tenants = {name: [other for other in chunk_models if other != name] for name in chunk_models}
        else:
            co_tenants = edit_co_tenants(pipe, not model.full_decoder, kwargs.get("profile"), kwargs.get("vram_preload"))
        model.vae.stream_graphs = "vae" in co_tenants
        placement = {"pipe": pipe, "coTenantsMap": co_tenants}
        if (model_def.get("avatar_options") or {}).get("pose_adapter"):
            # The short encoder needs a registered tower for the repeated pose encode.
            pipe["vae"]._cuda_graph_towers = ("encoder.downsamples",)
            placement["prefetchWindow"] = 2
        return model, placement

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        if is_legacy_selection(ui_defaults.get("config")):
            # Positional saves predate Video Encoder. Before 2.85 Video Decoder was first.
            text, video, decoder, user = (str(ui_defaults["config"]).split(",") + [""] * 4)[:4]
            if settings_version < 2.85 and (text == "full" or video == TEXT_ENCODER_W4A8):
                text, video = video, text
            if video == "full" and not decoder:
                video, decoder = "", video
            ui_defaults["config"] = ",".join((text, video, decoder, user)).rstrip(",")
        if base_model_type == EDITING_MINI or (model_def.get("avatar_options") or {}).get("pose_adapter"):
            restore_control_fps(ui_defaults)
        if base_model_type == EDITING_MINI:
            settings = ui_defaults.get("custom_settings") or {}
            if "frame_skipping" in settings:
                ui_defaults["custom_settings"] = {key: value for key, value in settings.items() if key != "frame_skipping"}

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        if base_model_type == EDITING_MINI:
            prepare_fps(inputs)
        if (model_def.get("avatar_options") or {}).get("pose_adapter"):
            from shared.utils import live_stream
            mode = inputs.get("video_prompt_type") or ""
            if inputs.get("video_guide") is None or "V" not in mode or ("P" in mode) == ("U" in mode):
                return "Live VTuber needs a performance video, a live camera or a rendered pose map."
            if inputs.get("image_start") is None:
                return "Live VTuber requires a portrait as the Start Image."
            camera = live_stream.camera_address(inputs["video_guide"])
            if camera and "P" not in mode:
                return "Choose Extract Pose from Performance for a live camera."
            audio = inputs.get("audio_prompt_type") or "K"
            if (camera and "K" in audio) or live_stream.microphone_address(inputs.get("audio_guide")):
                # Vocal separation is a whole-file operation and would replace a microphone placeholder.
                inputs["audio_prompt_type"] = audio.replace("V", "")
            inputs.setdefault("force_fps", "control")
            prepare_fps(inputs)
            # Validation sees the base definition, before the loader applies Configs.
            groups = [model_def.get(key) or {} for key in CONFIG_KEYS]
            options = model_def["avatar_options"]
            for _, _, choice in selected_model_configs(groups, inputs.get("config")):
                options = choice.get("avatar_options", options)
            inputs.update(guidance_scale=1.0, num_inference_steps=2 if options.get("pdd") else 3)
            return
        pdd = (model_def.get("avatar_options") or {}).get("pdd")
        inputs.update({"guidance_scale": 1.0, "num_inference_steps": 3 if base_model_type == AVATAR_MINI and not pdd else 2})

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        if base_model_type == AVATAR_MINI:
            ui_defaults.update({"image_prompt_type": "S", "audio_prompt_type": "A", "video_prompt_type": "", "multi_prompts_gen_type": "FG", "guidance_scale": 1.0,
                                "num_inference_steps": 2 if (model_def.get("avatar_options") or {}).get("pdd") else 3,
                                "video_length": 361, "resolution": "1088x1920", "custom_settings": {"live_audio": "off", "kv_cache": "bf16"}})
            if (model_def.get("avatar_options") or {}).get("pose_adapter"):
                ui_defaults.update(video_prompt_type="PV", audio_prompt_type="K", video_length=241, force_fps="control")
                ui_defaults["custom_settings"].update(camera_update="8", obs_output="off", live_stats="off")
            return
        ui_defaults.update({
            "video_prompt_type": "UV",
            "multi_prompts_gen_type": "FG",  # a caption's lines are one prompt
            "guidance_scale": 1.0,
            "num_inference_steps": 2,
            "video_length": 241,
            "resolution": "1920x1088",
            "force_fps": "control",
            "custom_settings": {entry["id"]: entry["default"] for entry in editing_options()["custom_settings"]},
        })
