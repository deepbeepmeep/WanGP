# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Bounded file and camera editing with the two Loxi-Edit noise stages."""
import json
import weakref
from contextlib import closing

import numpy as np
import torch
from accelerate import init_empty_weights
from mmgp import offload, runtime
from PIL import Image, ImageOps
from tqdm import tqdm

from shared.tinyvae.encoder import EncoderStream
from shared.utils import files_locator as fl, live_edit, live_stream
from shared.utils.media_control import checkpoint_modules
from shared.utils.phase_progress import check_abort, generation_progress, set_phase_status
from ..modules.streaming_vae import StreamingWan21, decode_chunk, encode_chunk
from . import CONTEXT, TINY, VAE
from .transformer import Expert, TIMES, WINDOW

ACTION = "Replacing Character"
SIGMAS = tuple(float(np.float32(t) / np.float32(1000)) for t in TIMES)


def load(filenames, model_type, model_def, save_quantized, profile, vram_preload):
    config_path = model_def["config_file"]
    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)
    experts = []
    high, low = filenames
    for stage, filename in enumerate((high, low)):
        with init_empty_weights(include_buffers=True):
            model = Expert(config, stage)
        offload.load_model_data(model, filename, default_dtype=torch.bfloat16, writable_tensors=False)
        model.eval().requires_grad_(False)
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(model, model_type, filename, torch.bfloat16, config_path,
                                 submodel_no=stage + 1, convrot_prefixes=("blocks.",))
        experts.append(model)
    with np.load(fl.locate_file("loxi_edit/" + CONTEXT), allow_pickle=False) as archive:
        context = torch.from_numpy(archive["context"]).bfloat16()
    if context.shape != (1, 28, 4096):
        raise ValueError("Invalid Loxi-Edit character replacement context.")
    vae = StreamingWan21(fl.locate_file(VAE), TINY if model_def["video_decoder"] == "tiny" else None,
                         tiny_encoder=TINY if model_def.get("video_encoder") == "tiny" else None)
    pipe = {"transformer": experts[0], "transformer2": experts[1], "vae": vae.model}
    # The complete Wan 2.1 codec is only 242 MiB. Keep it alongside the stages when preload is active.
    tenants = live_edit.edit_co_tenants(pipe, True, profile, vram_preload)
    return LoxiEdit(*experts, vae, context, "vae" in tenants), {"pipe": pipe, "coTenantsMap": tenants}


def advance(latent, velocity, noise, index):
    clean = latent - velocity * SIGMAS[index]
    sigma = SIGMAS[index + 1]
    return (1 - sigma) * clean + noise * sigma if sigma else clean


class LoxiEdit:
    def __init__(self, high, low, vae, context, vae_co_tenant=False):
        self.transformer, self.transformer2 = high, low
        self.vae, self.context = vae, context
        self.vae.stream_graphs = vae_co_tenant
        self._interrupt = self._early_stop = False
        # A parked ring stays attached between jobs. Detach it when the
        # pipeline goes away, before MMGP removes the model's offload hooks.
        for expert in (high, low):
            weakref.finalize(self, expert.release_cache).atexit = False

    def _encode(self, pixels, encoder):
        return encode_chunk(self.vae, encoder, pixels, self.vae.device, ACTION)

    def _decode(self, clean, decoder, count):
        return decode_chunk(self.vae, decoder, clean[0], count, 8, ACTION)

    def _denoise(self, chunk, sources, ref, rng, joint):
        # Pre-draw in release order, including the zero-weight terminal draw.
        # Pairing consecutive file chunks must not change the noise of either.
        draws = [[torch.randn(source.shape, generator=rng, device=source.device, dtype=source.dtype)
                  for _ in range(5)] for source in sources]
        latents = [samples[0] for samples in draws]
        for stage, model in enumerate((self.transformer, self.transformer2)):
            start = stage * 2
            carried = None
            for i, source in enumerate(sources):
                current = latents[i]
                velocity = model(chunk + i, 0, current, source, ref) if carried is None else carried
                current = advance(current, velocity, draws[i][start + 1], start)
                check_abort()
                if joint[stage] and i + 1 < len(sources):
                    velocity, carried = model(chunk + i, 1, current, source,
                                              following=(latents[i + 1], sources[i + 1]))
                else:
                    velocity = model(chunk + i, 1, current, source, ref)
                latents[i] = advance(current, velocity, draws[i][start + 2], start + 1)
                check_abort()
        return latents

    @torch.no_grad()
    @generation_progress
    def generate(self, video_guide=None, input_ref_images=None, original_input_ref_images=None,
                 height=None, width=None, frame_num=None, seed=None, callback=None, set_progress_status=None,
                 VAE_tile_size=None, custom_settings=None, model_upsampling=None, fps=None, **kwargs):
        self._early_stop = False
        refs = original_input_ref_images or input_ref_images
        if not refs or len(refs) != 1 or video_guide is None:
            raise ValueError("Loxi-Edit needs a video or camera and one character photo.")
        if height % 16 or width % 16:
            raise ValueError("Loxi-Edit width and height must be multiples of 16.")
        settings = custom_settings or {}
        history = str(settings.get("edit_history", WINDOW))
        if history not in ("4", "3", "2"):
            raise ValueError("Loxi-Edit history must contain 4, 3 or 2 prior updates.")
        device = runtime.execution_device(self.transformer)
        self.vae.device = runtime.execution_device(self.vae.model)
        tile = VAE_tile_size or 0
        rng = torch.Generator(device=device).manual_seed(max(0, int(seed or 0)))
        camera = live_stream.camera_address(video_guide)
        try:
            set_phase_status("Encoding Character Reference")
            photo = ImageOps.pad(refs[0].convert("RGB"), (width, height), method=Image.Resampling.BICUBIC, color="white")
            ref = self.vae.encode([live_edit.video_tensor(np.array(photo)[None], self.vae.device)], tile_size=tile)[0]
            ref = ref[None].to(device, torch.bfloat16)
            check_abort()
            set_phase_status("Preparing Character Replacement")
            context = self.context.to(device)
            for model in (self.transformer, self.transformer2):
                model.open_cache(height, width, context, settings.get("kv_cache", "bf16"), device, int(history))
                check_abort()
            if hasattr(self.vae.model, "tiny_encoder"):
                encoder = self.vae.tiny_encode_stream(tile, provisional=camera is not None)
            else:
                encoder = self.vae.stream((height, width), tile)
            decoder = self.vae.stream((height, width), tile, decode=True)
            set_phase_status("Reading Video Input")
            with closing(live_edit.open_source(camera or video_guide, fps, frame_num, settings)) as source:
                with checkpoint_modules(m for m in self.vae.model.modules() if not m._modules):
                    return self._edit(source, width, height, ref, encoder, decoder, rng, settings, callback, model_upsampling)
        finally:
            self.transformer.close_cache()
            self.transformer2.close_cache()
            self.vae.model.clear_cache()

    def _edit(self, source, width, height, ref, encoder, decoder, rng, settings, callback, upsampling):
        total = live_edit.chunks_for(source.frame_count or 1, 4)
        tokens = (width // 16) * (height // 16) * 2
        with closing(live_edit.EditOutput(source, width, height, upsampling, settings, callback, total)) as output:
            chunk = 0
            with closing(live_edit.chunks(source, width, height, 4)) as raw, tqdm(total=total, desc=ACTION, unit="chunks") as bar:
                tiny_file = isinstance(encoder, EncoderStream) and not source.live
                reader = live_edit.tiny_chunks(raw) if tiny_file else raw
                for batch in reader:
                    if self._early_stop:
                        break
                    batches = [batch]
                    joint = (False, False)
                    if chunk and not source.live:
                        joint = tuple(runtime.joint_pass_useful(m, tokens, m.dim) for m in (self.transformer, self.transformer2))
                        if any(joint):
                            ahead = next(reader, None)
                            if ahead is not None:
                                batches.append(ahead)
                    sources = []
                    for pixels, times, _ in batches:
                        if not chunk and len(times) == 1:
                            # The first edit expects two latent frames even for a one-frame file.
                            pixels = np.repeat(pixels[:1], 8 if tiny_file else 5, axis=0)
                        sources.append(self._encode(pixels, encoder))
                    if not chunk:
                        set_phase_status(ACTION)
                        output.start()
                        check_abort()
                    results = self._denoise(chunk, sources, ref, rng, joint)
                    ref = None
                    if source.live:
                        output.mark_edited(results[0].device)
                    for latent, (_, times, captures) in zip(results, batches):
                        output.write(self._decode(latent, decoder, len(times)), times, captures)
                        chunk += 1
                        completed = min(total, live_edit.chunks_for(round(times[-1] * source.fps) + 1, 4)) if source.live else chunk
                        bar.update(max(0, completed - bar.n))
                        output.progress(completed - 1)
                        check_abort()
                        if self._early_stop:
                            break
            result = output.finish()
            if result is None and not self._early_stop:
                raise ValueError("The video or camera returned no frames.")
            return result
