# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP integration of Taobao & Tmall's WearAct-480p."""
from shared.utils.hf import build_hf_url
from shared.utils.live_edit import DECODER_RESIDENCY, editing_options

FPS = 22
LIGHT_DECODER = "vidu_s3_lightvae_decoder_bf16.safetensors"
TINY_ENCODER = "taew2_2"
PROMPT = """Upload the garment photo under **Reference Image** and call it [image1]. The camera or video supplies the person and their movement. Name the clothing to replace and what should stay visible.

> Replace the dancer's top with the tweed jacket in [image1]. Keep their trousers, face, movements and the studio unchanged."""
ENHANCER = """Rewrite the request as one short virtual try-on instruction in the user's language. Refer to the sole garment photo as [image1]. Identify the wearer and the clothing to replace using only details supplied in the request. Preserve the user's exact wording for text, logos and exclusions. Keep other clothes, identity, movement and background unchanged unless the user asks otherwise. Do not invent garment details, camera moves or actions. Return only the instruction."""
HELP = """### Virtual try-on

Use **Reference Image** for one clear photo of the garment. The person and their movement come from the video or camera. Both **Output Framing** choices use the entire garment photo, padded with black as needed. The video is center-cropped to the output frame.

- **Use Selected Resolution** keeps your chosen width and height. Match them to the video to minimize cropping.
- **Match Garment Photo Aspect Ratio** uses the photo's shape within WanGP's resolution budget or outer box. A square photo can produce a square video. The global fixed **Output Resolution** setting overrides this choice.

Use 480 × 832 for portrait, 640 × 640 for square or 832 × 480 for landscape. The 480p checkpoint can produce severe edge artifacts at larger native sizes. For larger output on supported hardware, use DLSS 5 Neural Rendering at 1.5× in Post Processing.

**Video Encoder** defaults to **Wan 2.2**. Choose **Tiny VAE** for faster camera and video edits. Cameras use the newest captured frame immediately. Files read three frames ahead to keep the edit aligned with the video. Fast motion and fine details can change. **VAE Tiling** limits the encoder's working memory. Both encoders work with either **Video Decoder** and use Wan 2.2 for the garment photo.

### Live editing

Select **Start a Realtime Session** in the empty video input, choose a camera and click **Generate**. The first update shows five frames.

- **Misc. → Override Frames Per Second** defaults to **Control Video fps**. WearAct processes each video frame once, up to the requested length. A webcam follows its capture rate and skips frames evenly when processing falls behind.
- Choose a **fixed FPS** to resample a file or cap the live rate. **Model Default** selects 22 fps. Temporal upsampling applies after this step.
- **Presets → Live Low Latency** selects Profile 3/3+ or 1 with CUDA graphs, four frames per update and the newest preview frame. It keeps your FPS choice.
- **Frames per Update** defaults to **Auto**. Cameras use four frames and files use eight. Four is experimental and can change motion or skip more input frames on slower hardware.
- **Live Preview** normally plays each batch smoothly. **Latest Frame** immediately shows the newest result once per update. It lowers delay at the cost of fewer preview frames. The recording still includes every generated frame.
- **Live Stats** shows the interval between completed updates and the median delay from capture to transmission. For low latency, start with Profile 1 or 3 (dynamic preload), CUDA graphs, LightVAE at 480p and DLSS off. **Early Stop** saves the edited part. **Abort** discards it.
- **KV Cache** controls how previous frames are stored. BF16 preserves the original detail. INT8 uses about half the space for those frames and Q4 uses 28%. Lower precision can change motion or fine details. The garment and text keep their original precision.

### DLSS in Post Processing

On supported hardware, choose **DLSS 5 Neural Rendering** to refine or enlarge the picture, **DLSS Frame Generation** to add frames between edits, or both. For example, 2× frame generation turns a 22 fps file edit into a 44 fps video. The live view and recording both show the result.

DLSS takes extra GPU time. A live camera may skip more input frames. For other upsamplers, use **Late Post Processing** on the saved video.

[WearAct-480p weights](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p) by Taobao & Tmall Algorithm Team, CC BY-NC-ND 4.0."""


def vae_files(model_def):
    files = []
    if model_def.get("video_decoder", "light") == "light":
        files.append({"repoId": "DeepBeepMeep/Vidu-S3", "sourceFolderList": ["vidu_s3"], "fileList": [[LIGHT_DECODER]]})
    if model_def.get("video_encoder") == "tiny":
        from shared.tinyvae.decoder import REGISTRY
        checkpoint = REGISTRY["decoders"][TINY_ENCODER]
        files.append({"repoId": checkpoint["repo"], "sourceFolderList": ["preview_decoders"], "fileList": [[checkpoint["filename"]]]})
    return files


def definition(model_def):
    editing = editing_options(q4=True)
    editing["custom_settings"].append({
        "id": "frames_per_update", "name": "Frames per Update", "label": "Frames per Update After the First Five",
        "type": "dropdown", "default": "auto",
        "choices": [("Auto (4 Live, 8 Offline)", "auto"), ("8 Frames (Standard)", "8"), ("4 Frames (Lower Latency, Experimental)", "4")],
    })
    editing["custom_settings"].append({
        "id": "live_preview", "name": "Live Preview", "label": "Live Preview (Recording Keeps Every Generated Frame)",
        "type": "dropdown", "default": "smooth",
        "choices": [("Smooth Playback", "smooth"), ("Latest Frame per Update (Lowest Latency)", "latest")],
    })
    return {
        "group": "wan2_2", "device_explicit": True, "dtype": "bf16", "accelerated": "native",
        "profiles_dir": ["wearact"], "preset_profiles_dir": ["wearact_presets"], "tiny_vae_architecture": "ti2v_2_2",
        "config_file": "models/wan/configs/wearact.json", "fps": FPS, "vae_block_size": 32, "resolution_budget": "640x640",
        "capability_overrides": {"text_to_video": False},
        "frames_minimum": 5, "frames_steps": 1, "latent_size": 1, "frames_selection_maximum": FPS * 600,
        "sliding_window": False, "cuda_graphs": ["transformer"], "guidance_max_phases": 0,
        "lock_inference_steps": True, "no_negative_prompt": True,
        "prompt_enhancer_def": {"selection": ["T"], "labels": {"T": "Refine the Try-On Instruction"}, "default": ""},
        "text_prompt_enhancer_instructions": ENHANCER, "video_prompt_enhancer_instructions": ENHANCER,
        "prompt_enhancer_video_duration": False,
        **editing,
        "guide_custom_choices": {"choices": [("Virtual Try-On", "UV")], "default": "UV", "letters_filter": "UV",
                                 "label": "Type of Process", "visible": False, "show_label": False},
        "video_guide_label": "Video or Camera for Virtual Try-On",
        "image_ref_choices": {"choices": [("Match Garment Photo Aspect Ratio", "KI"),
                                          ("Use Selected Resolution", "I")],
                              "default": "I", "letters_filter": "KI", "label": "Output Framing"},
        "one_image_ref_needed": True, "no_background_removal": True, "fit_into_canvas_image_refs": 0,
        "text_encoder_folder": "umt5-xxl",
        "text_encoder_URLs": [
            build_hf_url("DeepBeepMeep/Wan2.1", "umt5-xxl", "models_t5_umt5-xxl-enc-bf16.safetensors"),
            build_hf_url("DeepBeepMeep/LongCat", "umt5-xxl", "models_t5_umt5-xxl-enc-int8_convrot.safetensors"),
        ],
        "video_decoder": "light",
        "system_configs": {"_id": "video_decoder", "_name": "Video Decoder", "_default_label": "LightVAE (Faster)",
                           "_infos": DECODER_RESIDENCY + " It preserves finer detail and takes longer to process each chunk. "
                                     "VAE Tiling applies to the full decoder. The video encoder is selected separately.",
                           "full": {"name": "Wan 2.2 VAE (Higher Quality)", "video_decoder": "full"}},
        "video_encoder": "wan",
        "system_configs2": {"_id": "video_encoder", "_name": "Video Encoder", "_default_label": "Wan 2.2 (Original)",
                            "_infos": "Tiny VAE speeds up video and camera input. It never waits for future camera frames. "
                                      "Choose Wan 2.2 for the most accurate details and motion. Garment photos always use Wan 2.2.",
                            "tiny": {"name": "Tiny VAE (Faster)", "video_encoder": "tiny",
                                     "cuda_graphs": ["transformer", "vae"]}},
        "specialities": [{"name": "Virtual try-on", "aliases": ["garment transfer"],
                          "description": "Dress a person in a video or live camera feed using one garment photo."}],
        "infos": HELP, "prompt_infos": PROMPT, "deepy_prompt_infos": PROMPT,
        "deepy_infos": "Set `video_prompt_type` to `UVI` with `video_guide` and exactly one garment photo in `image_refs`. "
                       "Both framing modes use the full garment. `UVI` keeps `resolution` and center-crops the video. "
                       "`UVKI` fits the garment photo's aspect ratio unless global Output Resolution is fixed. "
                       "Prefer 480x832 or 832x480. Larger native sizes can cause severe edge artifacts. Use spatial upsampling for larger output. "
                       "For faster camera and file edits, select `video_encoder=tiny` in `config`. Fine detail and motion may change. Garment photos use Wan 2.2. "
                       "After five initial frames, `custom_settings.frames_per_update` selects `auto` (4 live, 8 offline), `8` (standard) or `4` (experimental lower latency, may change motion). "
                       "`custom_settings.live_preview` selects `smooth` or `latest` (one fresh preview per update, recording unchanged). "
                       "The default `force_fps=control` preserves each file frame or follows the webcam rate. "
                       "A fixed FPS resamples files and caps live capture. Cameras skip evenly when processing falls behind. "
                       "Temporal upsampling acts on the edited frames. Model Default selects 22 fps. "
                       "Set `custom_settings.live_stats` to `on` for preview-only stats. `custom_settings.kv_cache` selects "
                       "`bf16` (default), `int8` or `q4` for previous video frames. Lower precision trades detail for memory. "
                       "Optional DLSS applies to the live view and recording. Use `spatial_upsampling` (e.g. `dlss5*2`) to enlarge "
                       "the picture and/or `temporal_upsampling` (e.g. `dlssg*2`) to interpolate frames on supported hardware. "
                       "Count `video_length` at the selected FPS before upsampling. Other upsamplers require Late Post Processing.",
        **model_def,
    }
