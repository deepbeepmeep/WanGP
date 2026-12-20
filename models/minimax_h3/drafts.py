# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""H3-only handoff encoding. The shared draft context owns persistence and leases."""
import numpy as np
import torch
from PIL import Image

SCHEMA = 1
STATE_FIELDS = frozenset((
    "video", "audio", "input_prompt", "image_start", "image_end", "input_ref_images",
    "video_sources", "soundtracks", "audio_latents", "audio_keyframes", "refs", "payload",
    "target_height", "target_width", "height", "width", "frame_num", "target_frames",
    "aligned_target_frames", "fps", "reference_mode", "audio_time_offset", "latent_t",
    "latent_h", "latent_w", "audio_t", "audio_tail_latents", "loras_slists",
    "phase_2_sigmas", "grid_max_t", "shift", "audio_shift",
))


def _error(code, message):
    from shared.drafts.contract import DraftError
    raise DraftError(code, message)


def snapshot(state):
    """Copy only explicit handoff data; never retain live storage or runtime caches."""
    tensors = {}

    def pack(value):
        if isinstance(value, Image.Image):
            return {"image": pack(torch.from_numpy(np.array(value.convert("RGB"), copy=True)))}
        if isinstance(value, np.ndarray):
            return {"array": pack(torch.from_numpy(value.copy()))}
        if isinstance(value, torch.Tensor):
            key = f"tensor_{len(tensors)}"
            tensors[key] = value.detach().to(device="cpu", copy=True).contiguous()
            return {"tensor": key}
        if isinstance(value, dict):
            return {"dict": {key: pack(item) for key, item in value.items()}}
        if isinstance(value, (list, tuple)):
            return {"list": [pack(item) for item in value], "tuple": isinstance(value, tuple)}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        _error("draft_unsupported", f"Unsupported H3 handoff value: {type(value).__name__}")

    return tensors, {"h3_schema": SCHEMA, "state": pack(state)}


def restore(context, reference_mode=None):
    tensors, metadata = context.restore()

    def unpack(value):
        if not isinstance(value, dict):
            return value
        if "tensor" in value:
            tensor = tensors[value["tensor"]]
            if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
                raise ValueError("H3 checkpoint tensors must be on CPU")
            # A reusable checkpoint must survive in-place solver and VAE operations.
            return tensor.clone()
        if "image" in value:
            return Image.fromarray(unpack(value["image"]).numpy())
        if "array" in value:
            return unpack(value["array"]).numpy()
        if "dict" in value:
            return {key: unpack(item) for key, item in value["dict"].items()}
        if "list" in value:
            items = [unpack(item) for item in value["list"]]
            return tuple(items) if value.get("tuple") else items
        raise ValueError("Invalid H3 handoff value")

    try:
        if metadata["h3_schema"] != SCHEMA:
            _error("draft_incompatible", "Unsupported H3 checkpoint schema")
        state = unpack(metadata["state"])
        if not isinstance(state, dict) or not STATE_FIELDS.issubset(state):
            raise ValueError("Incomplete H3 handoff")
        if not {"audio_keyframes", "cond_audio_rows", "frame_count", "fps", "audio_time_offset",
                "target_audio_condition_latents", "target_video_condition_frames", "attention_sparsity"}.issubset(state["payload"]):
            raise ValueError("Incomplete H3 audio payload")
        video, audio = state["video"], state["audio"]
        if not video.is_floating_point() or not audio.is_floating_point():
            raise ValueError("H3 latents must retain their floating-point dtype")
        frames = state["aligned_target_frames"]
        if frames < 5 or (frames - 5) % 17 or frames != state["frame_num"] or frames != state["target_frames"]:
            raise ValueError("H3 drafts require one complete 17k+5 frame window")
        if state["latent_t"] != 2 + (frames - 5) // 17 * 5 or state["audio_time_offset"] != 0:
            raise ValueError("Invalid H3 temporal grid")
        if state["fps"] <= 0 or state["audio_t"] != round(frames / state["fps"] * 40) + state["audio_tail_latents"]:
            raise ValueError("Invalid H3 audio grid")
        if min(state["height"], state["width"]) < 32 or (state["latent_h"], state["latent_w"]) != (state["height"] // 16, state["width"] // 16):
            raise ValueError("Invalid H3 spatial grid")
        if video.ndim != 5 or video.shape[:2] != (1, 24) or audio.ndim != 4 or audio.shape[:3] != (1, 32, 2):
            raise ValueError("Invalid H3 latent shape")
        if video.shape[2:] != (state["latent_t"], state["latent_h"], state["latent_w"]) or audio.shape[-1] != state["audio_t"]:
            raise ValueError("H3 latent dimensions disagree with the handoff")
        style = getattr(context, "style", "")
        if style not in ("", "precise", "creative"):
            _error("draft_unsupported", "Unknown H3 restore style")
        if reference_mode is not None and state["reference_mode"] != reference_mode:
            recipe = getattr(getattr(context, "reservation", None), "recipe", {})
            source = recipe.get("model_type")
            if not (style == "precise" and reference_mode and not state["reference_mode"]
                    and source in ("minimax_h3_fl2va", "minimax_h3_fl2va_pruned")):
                _error("draft_incompatible", "H3 reference route differs from the checkpoint")
        return state
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, RuntimeError, OverflowError) as exc:
        from shared.drafts.contract import DraftError
        if isinstance(exc, DraftError):
            raise
        _error("draft_corrupt", f"Invalid H3 checkpoint: {exc}")
