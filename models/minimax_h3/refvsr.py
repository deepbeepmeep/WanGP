# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""TaoMate-RefVSR 1550-raw on WanGP's MiniMax H3 Ref2VA. See REFVSR_NOTICE."""
import math
from contextlib import nullcontext

import torch
from PIL import Image, ImageOps
from tqdm import tqdm

from mmgp import offload
from postprocessing.h3_windows import FRAME_OFFSET, TEMPORAL_STRIDE
from shared.utils.phase_progress import control_video_encoding, generation_progress, set_phase_status
from .pipeline import (AUDIO_LATENT_FPS, AUDIO_SAMPLE_RATE, SOL_ATTN_TAU_END, _crop_spatial_tile, _fit_audio_samples, _phase_2_tiles, _pil_to_video, _qwen_frames,
                       _return_none_on_interrupt, _to_pil)
from .transformer import patchify_video, unpatchify_video
from .video_vae import LATENTS_MEAN, LATENTS_STD


def sigma_schedule(strength, steps):
    """Time shift 12, starting at an already shifted sigma."""
    if steps not in (1, 2) or not 0 < strength <= 1:
        raise ValueError("TaoMate-RefVSR requires one or two steps and strength in (0, 1].")
    start = strength / (12 - 11 * strength)
    clock = torch.linspace(start, 0, steps + 1, device="cpu", dtype=torch.float32)
    sigmas = 12 * clock / (1 + 11 * clock)
    sigmas[0] = strength
    return sigmas.tolist()


def pad_source(video):
    """Pad on the CPU, keeping byte video in its original precision. The last 5 frames occupy two latent planes."""
    channels, frames, h, w = video.shape
    t = frames + (FRAME_OFFSET - frames) % TEMPORAL_STRIDE
    height, width = math.ceil(h / 128) * 128, math.ceil(w / 128) * 128
    if (t, height, width) == (frames, h, w):
        return video
    top, left = (height - h) // 2, (width - w) // 2
    padded = video.new_empty(channels, t, height, width, device="cpu")
    body = padded[:, :frames, top:top + h]
    body[..., left:left + w].copy_(video)
    body[..., :left].copy_(video[..., :1])
    body[..., left + w:].copy_(video[..., -1:])
    padded[:, :frames, :top].copy_(body[:, :, :1])
    padded[:, :frames, top + h:].copy_(body[:, :, -1:])
    padded[:, frames:].copy_(padded[:, frames - 1:frames])
    return padded


def _prefix(image, target, visible):
    h, w = target
    vh, vw = visible
    picture = ImageOps.contain(_to_pil(image), (vw, vh), Image.Resampling.LANCZOS)
    x, y = (w - vw) // 2 + (vw - picture.width) // 2, (h - vh) // 2 + (vh - picture.height) // 2
    frame = torch.nn.functional.pad(_pil_to_video(picture)[:, 0], (x, w - x - picture.width, y, h - y - picture.height), mode="replicate")
    return frame[:, None].expand(-1, 5, -1, -1)


def _conditions(pipe, images, anchor, target, visible, planes, seed):
    presentation, refs, rows, keyframes = [], [], [], []

    def encode(frames):
        pipe._check_abort()
        return pipe.vae.encode_condition(frames.unsqueeze(0), pipe.device, seed=seed).cpu()

    history = None
    if anchor is not None:
        # H3 history spans 1 + 4 frames and shifts both the target video and audio clocks.
        history = encode(_prefix(anchor, target, visible))
        keyframes.append({"anchor": "history", "latent_frame_count": 2, "timestep": 1.0})
    for image in images:
        image = _to_pil(image)
        scale = 768 / min(image.size)
        size = tuple(max(32, round(side * scale / 32) * 32) for side in image.size)
        frames = _pil_to_video(image.resize(size, Image.Resampling.LANCZOS))
        latent = encode(frames)
        presentation.append({"type": "image", "frames": _qwen_frames(frames)})
        h, w = latent.shape[-2:]
        refs.append({"kind": "image", "latent_h": h, "latent_w": w})
        # The release restarts the RNG for each picture, taking plane zero of the full temporal noise draw.
        noise = torch.randn(1, 24, planes + len(images), h, w, dtype=torch.float32, device="cpu",
                            generator=torch.Generator(device="cpu").manual_seed(seed))
        rows.append(patchify_video(latent).mul_(0.999).add_(patchify_video(noise[:, :, :1]), alpha=1 - 0.999))
        del noise
    conditioning = torch.cat(rows) if len(rows) > 1 else rows[0] if rows else None
    return presentation, dict(refs=refs, keyframes=keyframes, cond_video_rows=conditioning), history


def _resize(pipe, model, latent, target):
    h, w = target[0] // 16, target[1] // 16
    scale = math.sqrt(h * w / (latent.shape[-2] * latent.shape[-1]))
    mean = latent.new_tensor(LATENTS_MEAN, dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = latent.new_tensor(LATENTS_STD, dtype=torch.float32).view_as(mean)
    # This second affine transform belongs to the learned resizer, in addition to the VAE normalization.
    x = ((latent.float() - mean) / std).to(device=pipe.device, dtype=torch.bfloat16)
    result = model(x, scale, target_size=(latent.shape[2], h, w), abort_callback=pipe._check_abort)
    return result.float().mul_(std.to(result.device)).add_(mean.to(result.device))


def restore(pipe, latent, audio, *, target, prompt, images, fps, seed, sigmas, callback,
            anchor=None, visible=None, upscaler_context=None, pass_no=None, attention_sparsity=1.0, tiled=False):
    """The same full-clip Euler pass for a phase-one latent and an encoded video. Audio is read-only."""
    pipe._check_abort()
    pipe._use_shared_components()
    if images or anchor is not None:
        set_phase_status("Encoding Reference Images")
    presentation, payload, history = _conditions(pipe, images, anchor, target, visible, latent.shape[2], seed)
    set_phase_status("Encoding Text Prompt")
    context, tags = pipe._encode_prompt(prompt, presentation)
    del presentation
    pipe._check_abort()
    set_phase_status("Upscaling Video Latents")
    resizer = upscaler_context if upscaler_context is not None else nullcontext(pipe.latent_upscaler)
    with resizer as model:
        video = _resize(pipe, model, latent, target)
    del model, resizer
    pipe._check_abort()
    _, channels, t, h, w = video.shape
    if tiled:
        # Keep the canvas and accumulation off the device. Draw one noise field for the whole clip.
        video = video.cpu()
        tiles, weight_sum = _phase_2_tiles(*target)
    else:
        tiles = [(0, 0, h, w, None)]
    noise_rows = torch.randn(t * (h // 2) * (w // 2), channels * 4, device="cpu", dtype=torch.float32,
                             generator=torch.Generator(device="cpu").manual_seed(seed))
    noise = unpatchify_video(noise_rows, t, h // 2, w // 2, channels)
    video.mul_(1 - sigmas[0]).add_(noise.to(video.device), alpha=sigmas[0])
    del noise, noise_rows
    audio = audio.to(device=pipe.device, dtype=torch.float32)
    refs = payload["cond_video_rows"]
    if refs is not None:
        refs = refs.to(pipe.device)
    payload["cond_video_rows"] = refs
    payload.update(text_token_tags=tags, fps=fps, target_audio_condition_latents=audio.shape[-1])
    pipe._use_transformer()
    offload.set_step_no_for_lora(pipe.transformer, 0)
    context = pipe.transformer.preprocess_text_embeds(context.to(pipe.device))
    steps = len(sigmas) - 1
    schedule = torch.tensor(sigmas, dtype=torch.float32, device=pipe.device)
    clean_audio = schedule.new_zeros(1)
    total = steps * len(tiles)
    extra = {"pass_no": pass_no} if pass_no is not None else {}
    title = "TaoMate-RefVSR Denoising" + (" Tiled" if tiled else "")
    set_phase_status(title)
    if callback is not None:
        callback(-1, None, True, override_num_inference_steps=total, denoising_extra=title, **extra)
    with tqdm(total=total, desc=title) as progress:
        for step in range(steps):
            pipe._check_abort()
            offload.set_step_no_for_lora(pipe.transformer, step)
            payload["attention_sparsity"] = attention_sparsity + (SOL_ATTN_TAU_END - attention_sparsity) * step / max(1, steps - 1)
            delta = sigmas[step] - sigmas[step + 1]
            if tiled:
                accumulator = torch.zeros_like(video)
            for index, (top, left, height, width, weights) in enumerate(tiles):
                pipe._check_abort()
                # Per-tile layout and RoPE use the full target coordinates. Only history follows the crop.
                if tiled:
                    tile = _crop_spatial_tile(video, top, left, height, width).to(pipe.device)
                    inputs = dict(payload, target_spatial_context=(h, w, top, left))
                else:
                    tile, inputs = video, payload
                if history is not None and (tiled or step == 0):
                    prefix = patchify_video(_crop_spatial_tile(history, top, left, height, width)).to(pipe.device)
                    inputs["cond_video_rows"] = torch.cat((prefix, refs)) if refs is not None else prefix
                    del prefix
                velocity, audio_velocity = pipe.transformer(tile, audio, schedule[step:step + 1], clean_audio, context, inputs)
                del inputs, tile, audio_velocity
                pipe._check_abort()
                if tiled:
                    _crop_spatial_tile(accumulator, top, left, height, width).addcmul_(velocity.float().cpu(), weights)
                else:
                    video.add_(velocity, alpha=delta)
                del velocity
                last = index + 1 == len(tiles)
                if tiled and last:
                    video.add_(accumulator.div_(weight_sum), alpha=delta)
                    del accumulator
                progress.update()
                if callback is not None:
                    callback(step * len(tiles) + index, video[0].detach() if last else None, False, denoising_extra=title, **extra)
    pipe._check_abort()
    return video.to(pipe.device)


@_return_none_on_interrupt
@generation_progress
@torch.inference_mode()
def upscale_video(self, video, waveform, sample_rate, *, scale, prompt, images, hd_first, seed, fps, strength, steps,
                  callback, set_progress_status, vae_tile_size=None, upscaler_context=None, tiled=False):
    sigmas = sigma_schedule(strength, steps)
    frames, h, w = video.shape[1:]
    if min(frames, h, w) <= 0 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("TaoMate-RefVSR requires a nonempty video and a positive frame rate")
    self._set_interrupt_state()
    self._configure_tiling(vae_tile_size)
    set_phase_status("Preparing Source Video")
    padded = pad_source(video)
    count, ph, pw = padded.shape[1:]
    target = ph * scale, pw * scale
    visible = h * scale, w * scale
    with control_video_encoding():
        latent = self.vae.encode_condition(padded.unsqueeze(0), self.device, seed=seed).cpu()
    del padded
    self._check_abort()
    set_phase_status("Encoding Source Audio")
    samples = round(count * AUDIO_SAMPLE_RATE / fps)
    sound = self._waveform(waveform, sample_rate)
    if sound is None:
        sound = torch.zeros(1, 2, samples, device="cpu", dtype=torch.float32)
    audio = self._encode_audio(_fit_audio_samples(sound, samples))
    audio = _fit_audio_samples(audio, round(count * AUDIO_LATENT_FPS / fps))
    result = restore(self, latent, audio, target=target, visible=visible, prompt=prompt, images=images,
                     anchor=images[0] if hd_first else None, seed=seed, fps=fps, sigmas=sigmas, callback=callback,
                     upscaler_context=upscaler_context, tiled=tiled)
    set_phase_status("Decoding Restored Video")
    output = self.vae.decode(result.to(self.vae._model_dtype), "round")
    y, x = (target[0] - visible[0]) // 2, (target[1] - visible[1]) // 2
    return output[0, :, :frames, y:y + visible[0], x:x + visible[1]]
