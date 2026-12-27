import os

H3_PHASE_2_NOISE_LEVEL_START_DEFAULT = 0.9035
H3_PHASE_2_NOISE_LEVEL_START_SETTING = {"label": "Phase 2 Noise Level Start", "type": "number", "min": 0.01, "max": 1.0, "step": 0.0001}
REFVSR_LORA_KEY = "minimax_h3_refvsr_lora"
REFVSR_ADAPTER = "taomate_refvsr_1550_adapter_bf16.safetensors"
REFVSR_UPSAMPLER = "taomate_refvsr_1550_upsampler_bf16.safetensors"
H3_REGENERATE_LORA = "open_h3_regenerate_2k_lora.safetensors"
# Open-H3-Regenerate-2K-IC: a Ref2VA LoRA that regenerates the phase-1 draft, kept in context as a reference video, at the phase-2 size
H3_REGENERATE_IC_LORA = "open_h3_regenerate_2k_ic_lora_bf16.safetensors"
H3_REGENERATE_IC_TASK = ("Enhance <Video 1> into a high-quality version of the same video. Preserve the scene, objects, camera motion, timing, "
                         "and composition of every frame. Restore fine details and remove degradation. Do not continue or change the scene.")
# Video Rebirth's HyperFlow 8-step LoRA, repacked by WanGP with per-(t, r) AdaLN offsets in place of its time-embedder LoRAs
H3_HYPERFLOW_LORA = "minimax_h3_hyperflow_8step_lora_bf16.safetensors"
H3_AUDIO_REFINEMENT_SETTING = "audio_refinement"
H3_AUDIO_REFINEMENT_DENOISE = 0.5
H3_AUDIO_REFINEMENT_STEPS = 6

# Retain the latent-handoff experiment for further investigation. It worsened the
# first outpainting join; False restores pixel conditioning and 1 + 17n overlaps.
H3_CONTROL_LATENT_CONTINUATION = False

H3_MASK_MODE_SETTING = "h3_mask_mode"
H3_MASK_MODE_SHARED_TIMESTEP = "shared_timestep"
H3_MASK_MODE_GROUPED_ROWS = "grouped_rows"
H3_MASK_MODE_DEFAULT = H3_MASK_MODE_GROUPED_ROWS
H3_MASK_MODES = (H3_MASK_MODE_SHARED_TIMESTEP, H3_MASK_MODE_GROUPED_ROWS)


# Veda variants: transformer layers kept on full attention (ComfyUI's Veda node "full attention layers"; "0,1,49" was reported there to remove
# white flash frames)
H3_VEDA_FULL_LAYERS_SETTING = "h3_veda_full_attention_layers"
H3_VEDA_FULL_LAYERS_CHOICES = [("Veda on Every Layer", "none"), ("Full Attention on the First Two and Last Layers (against white flash frames, a little slower)", "0,1,49")]
H3_VEDA_LAYERS = 50


def h3_veda_full_layers(custom_settings):
    """The layers of a Veda variant that keep full attention: its dropdown's value ("none", or layer numbers from 0 to 49 separated by commas)."""
    value = str((custom_settings or {}).get(H3_VEDA_FULL_LAYERS_SETTING) or "none")
    items = [] if value == "none" else value.replace(",", " ").split()
    if not items and value != "none" or not all(item.isdigit() and int(item) < H3_VEDA_LAYERS for item in items):
        raise ValueError(f"Veda Full Attention Layers must be 'none' or layer numbers from 0 to {H3_VEDA_LAYERS - 1} separated by commas, such as 0,1,49")
    return frozenset(map(int, items))


def h3_grouped_masking_enabled(custom_settings):
    mode = H3_MASK_MODE_DEFAULT if custom_settings is None else custom_settings.get(H3_MASK_MODE_SETTING, H3_MASK_MODE_DEFAULT)
    if mode not in H3_MASK_MODES:
        raise ValueError(f"Unsupported MiniMax H3 mask denoising mode {mode!r}")
    return mode == H3_MASK_MODE_GROUPED_ROWS


# checkpoint names: here, so that the handler reads them without importing the model. The INT8 VAEs are "qkv_split" files: the q / k / v
# rows of their attention projections are stored grouped, so that their load splits them without a copy in RAM
VIDEO_VAE_FILE = "MiniMax-H3-video_vae_fp16.safetensors"
VIDEO_VAE_FP8MIX_FILE = "minimax_h3_video_vae_fp8mix.safetensors"
VIDEO_VAE_INT8_FILE = "minimax_h3/minimax_h3_video_vae_qkv_split_int8_convrot.safetensors"
VIDEO_VAE_LIGHT_FILE = "minimax_h3/minimax_h3_lightvae_lite_bf16.safetensors"
VIDEO_VAE_LIGHT_INT8_FILE = "minimax_h3/minimax_h3_lightvae_qkv_split_lite_int8_convrot.safetensors"
VIDEO_VAE_SOL_INT8_FILE = "minimax_h3/minimax_h3_sol_vae_int8_convrot.safetensors"  # the H3 encoder with Sol-H3-VAE's decoder
LIVEVAE_ENCODER_FILE = "minimax_h3/h3_livevae_encoder_int8_convrot.safetensors"
LIVEVAE_INT8_FILE = "minimax_h3/h3_livevae_decoder_int8_convrot.safetensors"
AUDIO_VAE_FILE = "MiniMax-H3-audio_vae_fp32.safetensors"
LATENT_UPSCALER_FOLDER = "minimax_h3"
LATENT_UPSCALER_FILE = "minimax_h3_latent_upscaler_3d_bf16.safetensors"
TEXT_ENCODER_FOLDER = "Qwen3-VL-32B-Instruct"

# PDD students: 32 heads on the fine grid, fused 4 per step (8 steps)
PDD_NUM_STEPS = 32
PDD_BLOCK_SIZE = 4


def h3_selected_lora(loras_selected, loras_slists, name, phase):
    """(path, multiplier) of the selected LoRA file `name` in phase 1 or 2, (None, 0.0) when it is not selected."""
    if loras_slists is None:
        return None, 0.0
    for index, lora in enumerate(loras_selected or ()):
        path = str(lora).split("|", 1)[0]
        if os.path.basename(path).lower() == name:
            multiplier = loras_slists[f"phase{phase}"][index]
            values = set(multiplier) if isinstance(multiplier, list) else {multiplier}
            if len(values) > 1:
                raise ValueError(f"The LoRA '{name}' takes one multiplier per phase")
            return path, float(values.pop())
    return None, 0.0


def refvsr_phase_2(settings):
    """Match the same adapter and multipliers at preflight as at the phase switch."""
    from shared.utils.loras_mutipliers import parse_loras_multipliers

    loras = settings.get("activated_loras") or []
    if not any(os.path.basename(str(lora).partition("|")[0]).lower() == REFVSR_ADAPTER for lora in loras):
        return False
    _, slists, error = parse_loras_multipliers(settings.get("loras_multipliers") or "", len(loras), 1, nb_phases=2)
    if error:
        raise ValueError(error)
    return bool(h3_selected_lora(loras, slists, REFVSR_ADAPTER, 2)[1])
