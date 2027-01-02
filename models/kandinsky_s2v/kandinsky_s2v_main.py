# Copyright (c) 2026 Kandinsky Lab. MIT License (see LICENSE).
# Kandinsky S2V 1.0 pipeline for WanGP: a reference image and a speech track become a talking video, generated in 5-second
# chunks. Each chunk is denoised from fresh noise, conditioned on the reference frame, its own slice of the speech and the FramePack
# memory of the previous chunk; the video is cut to the requested length.
import json
import math
import os

import torch
from accelerate import init_empty_weights
from mmgp import offload
from models.hyvideo.vae.autoencoder_kl_causal_3d import AutoencoderKLCausal3D
from models.kandinsky6 import piflow
from shared.utils import files_locator as fl
from shared.utils.phase_progress import (
    check_abort,
    generation_progress,
    set_phase_status,
)
from tqdm import tqdm

from .encoders import (
    AUDIO_SAMPLE_RATE,
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_PROMPT,
    ClipPooledEncoder,
    OmniSpeechTextEncoder,
    load_waveform,
    pad_with_silence,
)
from .kandinsky_s2v_handler import OMNI_FOLDER, validate_sampling_steps
from .transformer import KandinskyS2VTransformer

VAE_FILE = "hunyuan_video_VAE_fp32.safetensors"  # the HunyuanVideo VAE, shared with Kandinsky 5 / 6 and HunyuanVideo
VAE_CONFIG_FILE = "hunyuan_video_VAE_config.json"
CLIP_FOLDER = "clip_vit_large_patch14"
TEMPORAL_COMPRESSION = 4
VAE_TILE_KEYS = ("tile_sample_min_tsize", "tile_latent_min_tsize", "tile_sample_min_size", "tile_latent_min_size", "tile_overlap_factor")


def _align(size, multiple):
    return (size // multiple) * multiple


def _piflow_step(prediction, latents, raw, sigma, segment, config):
    """S2V packs the pi-Flow grid in the last dimension, with frames as the batch."""
    grid = prediction.reshape(*latents.shape[:-1], config["n_grid"], latents.shape[-1]).movedim(-2, 1)
    shape = (latents.shape[0],) + (1,) * (latents.ndim - 1)
    sigma = sigma.expand(shape)
    src = raw.expand(shape)
    # On the last step the policy grid spans the nominal segment down to zero.
    # Only the rollout stops at eps. Using src - dst for the grid changes the trained policy.
    dst = (src - segment).clamp(min=config["eps"])
    policy = piflow.DXPolicy(grid, latents, sigma, raw.new_full(shape, segment), config["shift"], config["eps"])
    return piflow.policy_rollout(latents, sigma, src, dst, config["num_policy_substeps"], policy)


class model_factory:
    def __init__(self, model_filename, model_type, base_model_type, VAE_dtype=torch.float32, save_quantized=False):
        self.device = torch.device("cuda")
        with open(os.path.join(os.path.dirname(__file__), "configs", f"{base_model_type}.json"), encoding="utf-8") as reader:
            self.config = json.load(reader)
        model_filename = model_filename[0] if isinstance(model_filename, (list, tuple)) else model_filename
        with init_empty_weights():
            transformer = KandinskyS2VTransformer(**self.config["transformer"])
        transformer.lock_fp32_modules()
        offload.load_model_data(transformer, model_filename, writable_tensors=False, default_dtype=torch.bfloat16)
        self.transformer = transformer.eval().requires_grad_(False)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(transformer, model_type, model_filename, torch.bfloat16, None)
        omni_folder = fl.locate_folder(OMNI_FOLDER)
        self.text_encoder = OmniSpeechTextEncoder(omni_folder, self.config["transformer"]["text_rope_max_pos"])
        self.clip = ClipPooledEncoder(fl.locate_folder(CLIP_FOLDER))
        self.vae = offload.fast_load_transformers_model(fl.locate_file(VAE_FILE), writable_tensors=False, modelClass=AutoencoderKLCausal3D,
                                                        defaultConfigPath=fl.locate_file(VAE_CONFIG_FILE), default_dtype=VAE_dtype).eval()
        self.vae._model_dtype = VAE_dtype
        self._interrupt = False

    def _set_vae_tiling(self, tile_config):
        if tile_config is None:
            # Direct callers may omit the budget that WanGP computes before generation.
            capacity = torch.cuda.get_device_properties(self.device).total_memory / 2**20
            tile_config = self.vae.get_VAE_tile_size(0, capacity, False)
        for key in VAE_TILE_KEYS:
            setattr(self.vae, key, tile_config[key])
        self.vae.enable_tiling()

    def _encode_reference(self, image, generator):
        """(3, H, W) image in [-1, 1] -> scaled latent (1, H/8, W/8, C) cropped to whole patches; the posterior is sampled with the
        generator of the noise, as the reference."""
        image = image.to(device=self.device, dtype=self.vae.dtype)[None, :, None]
        latent = self.vae.encode(image).latent_dist.sample(generator).permute(0, 2, 3, 4, 1)
        latent = (latent * self.vae.config.scaling_factor).squeeze(1)
        patch = self.transformer.patch_size
        return latent[:, :_align(latent.shape[1], patch[1]), :_align(latent.shape[2], patch[2])]

    def _init_memory(self, height, width):
        transformer = self.transformer
        return [torch.zeros(bucket, _align(height, transformer.patch_size[1] * coef[1]), _align(width, transformer.patch_size[2] * coef[2]),
                            transformer.in_visual_dim, device=self.device) for bucket, coef in zip(transformer.frame_buckets, transformer.memory_coefs)]

    def _roll_memory(self, latents):
        """The tail of a chunk becomes the next chunk's [1x, 2x, 4x] memory."""
        transformer, offsets = self.transformer, [0]
        for bucket in transformer.frame_buckets:
            offsets.append(offsets[-1] + bucket)
        frames, height, width = latents.shape[:3]
        return [latents[frames - offsets[i + 1]:frames - offsets[i], :_align(height, transformer.patch_size[1] * coef[1]),
                        :_align(width, transformer.patch_size[2] * coef[2])].clone() for i, coef in enumerate(transformer.memory_coefs)]

    def _decode(self, latents):
        latents = (latents / self.vae.config.scaling_factor).permute(3, 0, 1, 2)[None].to(self.vae.dtype)
        return self.vae.decode(latents).sample[0].float().cpu()

    @generation_progress
    @torch.inference_mode()
    def generate(self, input_prompt, seed, sampling_steps, frame_num, height, width, image_start=None, audio_guide=None, callback=None,
                 VAE_tile_size=None, fps=25, guide_scale=3.0, n_prompt="", **kwargs):
        if image_start is None:
            raise ValueError("Kandinsky S2V animates a start image: please provide one")
        if audio_guide is None:
            raise ValueError("Kandinsky S2V is driven by a voice: please provide an audio track")
        device, transformer, config = self.device, self.transformer, self.config
        piflow_config = config.get("piflow")
        error = validate_sampling_steps(sampling_steps, piflow_config is not None)
        if error:
            raise ValueError(error)
        self._set_vae_tiling(VAE_tile_size)
        latent_frames = config["num_latent_frames"]
        chunk_frames = (latent_frames - 1) * TEMPORAL_COMPRESSION + 1
        waveform = load_waveform(audio_guide)
        if not waveform.size:
            raise ValueError("The voice track is empty")
        track_frames = int(waveform.shape[0] * fps / AUDIO_SAMPLE_RATE)
        frame_num = max(1, min(frame_num, track_frames))
        num_chunks = math.ceil(frame_num / chunk_frames)
        speech_seconds = num_chunks * chunk_frames / fps
        if speech_seconds > self.text_encoder.max_seconds + 0.01:
            raise ValueError(f"{num_chunks} chunks need {speech_seconds:g} s of speech, but the speech encoder stops at {self.text_encoder.max_seconds:g} s")

        set_phase_status("Encoding Prompt and Voice")
        prompt = (input_prompt or "").strip() or DEFAULT_PROMPT
        text, speech = self.text_encoder.encode(prompt, pad_with_silence(waveform, speech_seconds), device)
        pooled = self.clip.encode(prompt, device)
        use_cfg = piflow_config is None and guide_scale != 1.0
        if use_cfg:
            negative = (n_prompt or "").strip() or DEFAULT_NEGATIVE_PROMPT
            neg_text, _ = self.text_encoder.encode(negative, None, device)
            neg_pooled = self.clip.encode(negative, device)
            neg_text, neg_pooled = neg_text.bfloat16(), neg_pooled.bfloat16()
        tokens_per_chunk = chunk_frames * config["audio_tokens_per_second"] / fps
        expected_tokens = round(num_chunks * tokens_per_chunk)
        if abs(speech.shape[0] - expected_tokens) > 1:
            raise ValueError(f"the speech encoder returned {speech.shape[0]} tokens for {speech_seconds:.1f} s, expected about {expected_tokens}")
        dtype = torch.bfloat16
        text, pooled = text.to(dtype), pooled.to(dtype)
        # Round absolute boundaries so a fractional token per chunk cannot accumulate into lip-sync drift.
        boundaries = [round(i * tokens_per_chunk) for i in range(1, num_chunks)]
        speech_chunks = speech.to(dtype).tensor_split(boundaries, dim=0)
        check_abort()

        generator = torch.Generator("cpu").manual_seed(seed)
        reference = self._encode_reference(image_start, generator).to(dtype)
        latent_height, latent_width = reference.shape[1:3]
        memory = self._init_memory(latent_height, latent_width)
        if piflow_config is None:
            # Native base schedule counts the zero endpoint, so 50 grid points give 49 Euler updates.
            grid = torch.linspace(1, 0, sampling_steps, device="cpu", dtype=torch.float32)
            shift = config["euler"]["shift"]
            sigmas = (shift * grid / (1 + (shift - 1) * grid)).to(device)
            timesteps = sigmas[:-1] * config["euler"]["num_train_timesteps"]
        else:
            eps = piflow_config["eps"]
            segments = piflow.segment_schedule(sampling_steps, piflow_config["final_step_size_scale"], eps)
            raw = torch.ones((), dtype=torch.float32, device=device)
            raws = []
            # Match the reference sampler's iterative FP32 rounding at each boundary.
            for segment in segments:
                raws.append(raw)
                raw = (raw - segment).clamp(min=eps)
            sigmas = piflow.shift_timesteps(torch.stack(raws), piflow_config["shift"])
            timesteps = sigmas * piflow_config["num_train_timesteps"]
        steps_per_chunk = sampling_steps if piflow_config else sampling_steps - 1
        scale_factor = tuple(config["rope_scale_factor"])
        total_steps = num_chunks * steps_per_chunk
        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=total_steps)

        chunks = []
        for chunk_no in range(num_chunks):
            set_phase_status(f"Chunk {chunk_no + 1}/{num_chunks}")
            latents = torch.randn((latent_frames, latent_height, latent_width, transformer.in_visual_dim), generator=generator, dtype=torch.float32, device="cpu").to(device)
            memory_inputs = [buffer.to(dtype) for buffer in memory]
            for step_no in tqdm(range(steps_per_chunk), desc=f"chunk {chunk_no + 1}/{num_chunks}"):
                sample = latents.to(dtype)
                timestep = timesteps[step_no].expand(1)
                prediction = transformer(sample, text, pooled, speech_chunks[chunk_no], reference, memory_inputs, timestep, scale_factor)
                if piflow_config is not None:
                    latents = _piflow_step(prediction, latents, raws[step_no], sigmas[step_no], segments[step_no], piflow_config)
                else:
                    if use_cfg:
                        check_abort()
                        silent = torch.zeros_like(speech_chunks[chunk_no])
                        uncond = transformer(sample, neg_text, neg_pooled, silent, reference, memory_inputs, timestep, scale_factor)
                        prediction = uncond + guide_scale * (prediction - uncond)
                        del uncond
                    latents = latents + (sigmas[step_no + 1] - sigmas[step_no]) * prediction.float()
                del sample, prediction
                if callback is not None:
                    callback(chunk_no * steps_per_chunk + step_no, latents.permute(3, 0, 1, 2), False)
                check_abort()
            # Only the next chunk needs GPU memory. Keep completed chunks on the host.
            chunks.append(latents.cpu() if num_chunks > 1 else latents)
            if chunk_no + 1 < num_chunks:
                memory = self._roll_memory(latents)
        del latents, memory, memory_inputs, text, pooled, speech, speech_chunks, reference

        set_phase_status("VAE Decoding")
        if num_chunks == 1:
            return self._decode(chunks[0])[:, :frame_num]
        # Avoid holding two full decoded videos during concatenation (13 GiB each at 120 s).
        video = None
        for index, chunk in enumerate(chunks):
            check_abort()
            decoded = self._decode(chunk.to(device))
            if video is None:
                video = decoded.new_empty((decoded.shape[0], frame_num, *decoded.shape[2:]))
            start = index * chunk_frames
            count = min(chunk_frames, frame_num - start)
            video[:, start:start + count].copy_(decoded[:, :count])
            del decoded
        return video
