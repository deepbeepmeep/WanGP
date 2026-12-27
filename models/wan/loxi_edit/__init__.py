# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Single-reference character replacement with Soul-AILab's Loxi-Edit."""
from shared.utils import live_edit

VAE = "Wan2.1_VAE_bf16.safetensors"
CONTEXT = "replace.npz"
TINY = "taew2_1"

HELP = """### Character replacement

Use **Reference Image** for a clear view of one replacement character. The video or camera supplies the performance and scene. To change only the clothes using a garment photo, choose **WearAct**.

Start with one performer in view, with their head, shoulders and upper body visible. Match the framing in the character photo. The photo fits on a white canvas and the video is center-cropped. A tight face crop can leave the original face unchanged, especially with a nonhuman character. In **Loxi-Edit Q4**, try the **Close-Up Camera (W4A8)** preset if that happens. It also works on files.

- **Use Selected Resolution** follows your chosen dimensions. Start with 480 × 832 for portrait or 832 × 480 for landscape.
- **Match Character Photo Aspect Ratio** fits the photo's shape within the resolution budget unless global Output Resolution is fixed.
- **Video Encoder** and **Video Decoder** default to **Tiny VAE (Real Time)** for files and cameras. Choose **Wan 2.1 (Original)** for the encoder to preserve motion and expressions, or for the decoder to keep finer detail. The character photo always uses Wan 2.1. Tiny reads three frames ahead for files and uses only captured frames for cameras.
- **Close-Up Camera (W4A8)** selects the more accurate, slower Q4 transformer for this model and both Tiny codecs. Try 400 × 704 for faster updates. At 320 × 560 the original face can show through. Use **Realtime Tiny VAE** to return to your Performance preference.
- **KV Cache** reduces memory at lower precision, which can change fine detail and motion.
- **Edit History** keeps four previous updates by default. Shorter histories speed up attention and can change expressions, clothing and motion. The photo and first target always stay visible.

### Camera and timing

Choose **Start a Realtime Session** in the empty video input and select your camera. The optional **Realtime Tiny VAE** preset restores both Tiny codecs and enables INT8 history, Profile 3, CUDA graphs and Live Stats. Try 320 × 560 if the camera skips frames. The first update takes five frames and each subsequent update takes four. The first run can pause while kernels warm up.

**Override Frames Per Second** defaults to **Control Video fps**. Files keep their frame timing. Cameras skip evenly if editing falls behind. A fixed rate resamples files or caps live capture. Model Default is 24 fps.

On supported hardware, use **Post Processing** to enlarge the video with **DLSS 5 Neural Rendering**, add intermediate frames with **DLSS Frame Generation**, or enable both. Both the live view and recording receive the result. Upsampling uses extra GPU time and can increase camera skips.

**Latest Frame** shows the newest result once per update. The recording keeps all edited frames. **Live Stats** shows the update rate, skipped frames and capture-to-send delay. Early Stop saves the edited part. Abort discards it.

[Source and weights](https://github.com/Soul-AILab/Loxi-Edit) by Soul-AILab, Apache 2.0."""
PROMPT = """Show one replacement character in the reference image. For a garment photo, use WearAct. Text only names the output. Leave it blank or enter a short label such as “Studio rehearsal”."""


def definition(model_def):
    options = live_edit.editing_options(q4=True)
    options["custom_settings"].append({
        "id": "edit_history", "name": "Edit History", "label": "Edit History (Shorter Can Change Motion and Detail)",
        "type": "dropdown", "default": "4",
        "choices": [("4 Updates (Original)", "4"), ("3 Updates (Faster)", "3"), ("2 Updates (Fastest)", "2")],
    })
    return {
        **options,
        "group": "wan", "device_explicit": True, "dtype": "bf16", "accelerated": "native",
        "profiles_dir": ["loxi_edit"], "preset_profiles_dir": ["loxi_edit_presets"], "tiny_vae_architecture": "t2v",
        "config_file": "models/wan/configs/t2v_1.3B.json", "fps": 24, "vae_block_size": 16,
        "resolution_budget": "640x640", "capability_overrides": {"text_to_video": False},
        "frames_minimum": 5, "frames_steps": 1, "latent_size": 1, "frames_selection_maximum": 14400,
        "sliding_window": False, "cuda_graphs": ["transformer", "transformer2"], "guidance_max_phases": 0,
        "lock_inference_steps": True, "no_steps_skipping": True, "no_negative_prompt": True,
        "prompt_optional": True, "prompt_description": "Output Name (Optional)", "prompt_enhancer_def": {"selection": [], "default": ""},
        "guide_custom_choices": {"choices": [("Character Replacement", "UV")], "default": "UV", "letters_filter": "UV",
                                 "label": "Type of Process", "visible": False, "show_label": False},
        "video_guide_label": "Performance Video or Camera (Show Upper Body)",
        "image_ref_choices": {"choices": [("Match Character Photo Aspect Ratio", "KI"), ("Use Selected Resolution", "I")],
                              "default": "I", "letters_filter": "KI", "label": "Character Photo and Output Framing"},
        "one_image_ref_needed": True, "no_background_removal": True, "fit_into_canvas_image_refs": 0,
        "video_decoder": "tiny",
        "system_configs": {"_id": "video_decoder", "_name": "Video Decoder", "_default_label": "Tiny VAE (Real Time)",
                           "_infos": "Tiny VAE decodes faster. Wan 2.1 keeps finer detail.",
                           "full": {"name": "Wan 2.1 (Original)", "video_decoder": "full"}},
        "video_encoder": "tiny",
        "system_configs2": {"_id": "video_encoder", "_name": "Video Encoder", "_default_label": "Tiny VAE (Real Time)",
                            "_infos": "Tiny VAE speeds up camera and file input. Choose Wan 2.1 for more accurate motion "
                                      "and expressions. The character photo always uses Wan 2.1.",
                            "wan": {"name": "Wan 2.1 (Original)", "video_encoder": "wan"}},
        "specialities": [{"name": "Character replacement", "aliases": ["live character swap"],
                          "description": "Replace one performer in a video or camera feed using one character image."}],
        "infos": HELP, "prompt_infos": PROMPT, "deepy_prompt_infos": PROMPT,
        "deepy_infos": "Provide video_guide or a live camera and exactly one character photo in image_refs. "
                       "Frame the performer's upper body. For a garment-only reference use WearAct. "
                       "If a close-up keeps the original face, try the Close-Up Camera (W4A8) preset in Loxi-Edit Q4. "
                       "Use video_prompt_type UVI for selected dimensions or UVKI to follow the photo aspect ratio. "
                       "The whole photo is white-padded and the performance center-cropped. Use 480x832 or 832x480. "
                       "Tiny VAE is the default for video input and output. For more accurate motion and detail, "
                       "set config to video_decoder=full, video_encoder=wan. The photo uses Wan 2.1. Four fixed steps per update. "
                       "force_fps=control follows source timing, a numeric rate caps cameras or resamples files. "
                       "custom_settings supports live_stats (off/on), live_preview (smooth/latest), kv_cache (bf16/int8/q4) "
                       "and edit_history (4 original, 3 or 2 for speed with changes to detail and motion). "
                       "A camera may skip source frames. Real-time upsampling also affects the recording.",
        **model_def,
    }


def migrate_video_config(model_def, settings):
    # A single explicit Tiny choice in older tasks left the other stage on Wan 2.1.
    from shared import config_groups
    groups = [model_def.get(key) or {} for key in config_groups.CONFIG_KEYS]
    decoder, encoder, *others = config_groups.split_config_selection(groups, settings.get("config"))
    if "tiny" in (decoder, encoder):
        settings["config"] = config_groups.serialize_config_selection(
            groups, "" if decoder == "tiny" else decoder or "full", "" if encoder == "tiny" else encoder or "wan", *others)


def files(model_def):
    result = [
        {"repoId": "DeepBeepMeep/Wan2.1", "sourceFolderList": [""], "fileList": [[VAE]]},
        {"repoId": "DeepBeepMeep/Loxi-Edit", "sourceFolderList": ["loxi_edit"], "fileList": [[CONTEXT]]},
    ]
    if "tiny" in (model_def.get("video_decoder", "tiny"), model_def.get("video_encoder", "tiny")):
        from shared.tinyvae.decoder import REGISTRY
        decoder = REGISTRY["decoders"][TINY]
        result.append({"repoId": decoder["repo"], "sourceFolderList": ["preview_decoders"], "fileList": [[decoder["filename"]]]})
    return result
