# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Private LTX handoff: tensor payload plus JSON, with no model or file handles."""
from dataclasses import dataclass

import torch


FINALIZE_SIGMAS = (0.60, 0.30, 0.0)


def draft_error(code, message):
    from shared.drafts.contract import DraftError
    return DraftError(code, message)


@dataclass(frozen=True)
class ExecutionPlan:
    mode: str
    two_stage: bool

    @classmethod
    def resolve(cls, skip_stage_2, context):
        if context is None:
            return cls("single" if skip_stage_2 else "two", not skip_stage_2)
        if context.mode not in {"create", "finalize", "preview"}:
            raise draft_error("draft_unsupported", "Unknown LTX draft mode.")
        return cls(context.mode, True)

    def stage_two_sigmas(self, defaults, custom_sigmas, device):
        if self.mode == "finalize":
            # Refine the saved video gently, irrespective of the original full render schedule.
            return torch.tensor(FINALIZE_SIGMAS, dtype=torch.float32, device=device)
        if custom_sigmas and len(custom_sigmas) > 1 and custom_sigmas[1] is not None:
            return torch.tensor([*custom_sigmas[1], 0.0], dtype=torch.float32, device=device)
        return torch.Tensor(defaults).to(device)

    @property
    def decode_low(self):
        return self.mode in {"single", "create", "preview"}


def check_supported(**features):
    unsupported = [name for name, enabled in features.items() if enabled]
    if unsupported:
        raise draft_error("draft_unsupported", "LTX drafts do not support: " + ", ".join(unsupported))



def default_generator(device):
    """Dev's diffusion decoder uses the device default RNG on the ordinary path."""
    device = torch.device(device)
    if device.type == "cpu":
        return torch.default_generator
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return torch.cuda.default_generators[index]
    raise draft_error("draft_unsupported", "LTX draft decoder RNG supports CPU and CUDA only.")


def _audio_types():
    from ..ltx_core.conditioning.types.latent_cond import (
        AudioConditionByLatent, AudioConditionByLatentPrefix,
        AudioConditionByReferenceLatent, AudioConditionByAppendedReferenceLatent,
    )
    return {cls.__name__: cls for cls in (
        AudioConditionByLatent, AudioConditionByLatentPrefix,
        AudioConditionByReferenceLatent, AudioConditionByAppendedReferenceLatent,
    )}


def stage(context, family, geometry, state, generators):
    """Snapshot only explicit draft jobs; live two-pass tensors never come here."""
    tensors = {}
    audio_types = _audio_types()

    def pack(value):
        if isinstance(value, torch.Tensor):
            key = f"tensor_{len(tensors)}"
            tensors[key] = value.detach().to("cpu", copy=True).contiguous()
            return {"tensor": key}
        if type(value).__name__ in audio_types and type(value) is audio_types[type(value).__name__]:
            return {"audio_type": type(value).__name__, "fields": pack(vars(value))}
        if isinstance(value, (list, tuple)):
            return [pack(item) for item in value]
        if isinstance(value, dict):
            return {key: pack(item) for key, item in value.items()}
        if value is None or type(value) in (str, int, float, bool):
            return value
        raise draft_error("draft_unsupported", f"Unsupported LTX handoff value: {type(value).__name__}")

    metadata = {
        "ltx_schema": 1, "family": family, "geometry": list(geometry),
        "torch_version": str(torch.__version__),
        "state": pack(state),
        "generators": {},
    }
    for name, generator in generators.items():
        if generator is not None:
            tensors[f"rng_{name}"] = generator.get_state().clone().cpu()
            metadata["generators"][name] = generator.device.type
    context.stage(tensors, metadata)


def restore(context, family, geometry, device, generators):
    tensors, metadata = context.restore()
    try:
        if (metadata["ltx_schema"] != 1 or metadata["family"] != family
                or metadata["geometry"] != list(geometry)
                or metadata["torch_version"] != str(torch.__version__)):
            raise draft_error("draft_incompatible", "LTX checkpoint recipe or runtime differs.")
        audio_types = _audio_types()

        def unpack(value):
            if isinstance(value, list):
                return [unpack(item) for item in value]
            if isinstance(value, dict):
                if set(value) == {"tensor"}:
                    tensor = tensors[value["tensor"]]
                    if not isinstance(tensor, torch.Tensor):
                        raise ValueError("Non-tensor payload")
                    return tensor.to(device=device)
                if set(value) == {"audio_type", "fields"}:
                    return audio_types[value["audio_type"]](**unpack(value["fields"]))
                return {key: unpack(item) for key, item in value.items()}
            return value

        state = unpack(metadata["state"])
        required = {"video", "audio", "images", "guides", "audio_conditionings", "audio_identity_guidance_scale"}
        required.update({"v_context_p", "a_context_p"} if family == "dev" else {"video_context", "audio_context", "video_NAG", "audio_NAG"})
        if not required.issubset(state):
            raise ValueError("Incomplete handoff")
        video = state["video"]
        audio = state["audio"]
        height, width, frames, _ = geometry
        expected_shape = (1, (frames - 1) // 8 + 1, height // 64, width // 64)
        if (video.ndim != 5 or (video.shape[0], *video.shape[2:]) != expected_shape
                or (audio is not None and (audio.ndim != 4 or audio.shape[0] != 1))):
            raise ValueError("Invalid handoff latent dimensions")
        for name, generator in generators.items():
            saved_device = metadata["generators"].get(name)
            if (generator is None) != (saved_device is None):
                raise draft_error("draft_incompatible", "LTX generator recipe differs.")
            if generator is not None:
                if saved_device != generator.device.type:
                    raise draft_error("draft_incompatible", "LTX RNG device type differs.")
                generator.set_state(tensors[f"rng_{name}"].cpu())
        return state
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        from shared.drafts.contract import DraftError
        if isinstance(error, DraftError):
            raise
        raise draft_error("draft_corrupt", "Invalid LTX handoff: " + str(error)) from error


def prepare_images(images, height, width, dtype, device):
    from .utils.media_io import load_image_conditioning
    prepared = []
    for entry in images or []:
        pixels = load_image_conditioning(
            entry[0], height, width, dtype, device,
            resample=entry[3] if len(entry) >= 4 else None,
        )
        prepared.append([pixels, int(entry[1]), float(entry[2]), bool(len(entry) == 5 and entry[4])])
    return prepared


def image_conditionings(prepared, video_encoder, tiling_config, guiding=False):
    from ..ltx_core.model.video_vae import encode_video
    from ..ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
    from ..ltx_core.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex
    result = []
    for pixels, position, strength, literal in prepared:
        latent = encode_video(pixels, video_encoder, tiling_config)
        if guiding:
            result.append(VideoConditionByKeyframeIndex(
                latent, position, strength, num_pixel_frames=1 if literal else None,
                literal_frame_index=literal,
            ))
        else:
            result.append(VideoConditionByLatentIndex(latent, strength, position))
    return result
