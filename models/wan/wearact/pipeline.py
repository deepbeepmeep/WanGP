# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Streaming virtual try-on for a single video or live camera and one garment image."""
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
from shared.utils.live_edit import chunks, chunks_for, tiny_chunks
from shared.utils.media_control import checkpoint_modules
from shared.utils.phase_progress import check_abort, generation_progress, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache
from ..modules.t5 import T5EncoderModel
from ..modules.streaming_vae import StreamingVAE, decode_chunk, encode_chunk
from .transformer import WearActTransformer

# Shift 5 on the released 1000, 750, 500, 250 grid. Keep the FP32 scheduler
# values for flow conversion even though the network takes truncated integers.
SIGMAS = (0., 1., .9375, float(np.float32(5 / 6)), .625)


def load(filename, model_type, model_def, text_filename, vae_dtype, save_quantized, *, profile=None, vram_preload=False):
    filename = filename[0] if isinstance(filename, (tuple, list)) else filename
    config_path = model_def["config_file"]
    with open(config_path, encoding="utf-8") as file, init_empty_weights(include_buffers=True):
        transformer = WearActTransformer(**json.load(file))
    offload.load_model_data(transformer, filename, modelPrefix="model", default_dtype=torch.bfloat16, writable_tensors=False)
    transformer.eval().requires_grad_(False)
    if save_quantized:
        from wgp import save_quantized_model
        save_quantized_model(transformer, model_type, filename, torch.bfloat16, config_path, convrot_prefixes=("model.blocks.",))
    text = T5EncoderModel(transformer.text_len, torch.bfloat16, torch.device("cpu"), text_filename, fl.locate_folder("umt5-xxl"))
    light = model_def.get("video_decoder", "light") == "light"
    vae = StreamingVAE(model_def, torch.bfloat16 if vae_dtype == torch.bfloat16 else torch.float16)
    pipe = {"transformer": transformer, "text_encoder": text.model, "vae": vae.model}
    co_tenants = live_edit.edit_co_tenants(pipe, light or vae.tiny_decoder, profile, vram_preload)
    return WearAct(transformer, text, vae, light, "vae" in co_tenants), {"pipe": pipe, "coTenantsMap": co_tenants}


class WearAct:
    def __init__(self, transformer, text_encoder, vae, light, vae_co_tenant=False):
        self.transformer, self.text_encoder, self.vae = transformer, text_encoder, vae
        weakref.finalize(self, transformer.release_cache).atexit = False
        self.light = light
        self.vae_co_tenant = vae_co_tenant
        self.vae.stream_graphs = vae_co_tenant
        self.text_cache = TextEncoderCache()
        self._interrupt = self._early_stop = False

    def _condition(self, prompt, photo, size, tile, device, precision, step):
        def encode(prompts):
            return self.text_encoder(prompts, runtime.execution_device(self.text_encoder.model), padding="longest")

        set_phase_status("Encoding Text Prompt")
        text = self.text_cache.encode(encode, [prompt], device=device)[0]
        check_abort()
        # The bias of the projection of each padded row is part of the text context.
        text_tokens = len(text)
        text = torch.nn.functional.pad(text, (0, 0, 0, self.transformer.text_len - len(text)))
        garment = ImageOps.pad(photo.convert("RGB"), size, method=Image.Resampling.BILINEAR, color=0)
        ref = self.vae.encode([live_edit.video_tensor(np.array(garment)[None], self.vae.device)], tile_size=tile)[0]
        check_abort()
        set_phase_status("Preparing Garment Reference")
        self.transformer.open_cache(size[1], size[0], device, torch.bfloat16, precision, latents_per_update=step // 4, text_tokens=text_tokens)
        self.transformer(ref[None].to(device, torch.bfloat16), -1, text=text[None].to(torch.bfloat16))

    def _denoise(self, source, chunk, noise_rng, step_rng, previous=None):
        def noise(generator):
            # WearAct draws random samples in B,T,C,H,W order.
            return torch.randn(source.transpose(1, 2).shape, generator=generator, device=source.device,
                               dtype=source.dtype).transpose(1, 2)

        steps = (1, 2, 3, 4) if chunk == 0 else (1, 3)
        x = noise(noise_rng)
        for index, step in enumerate(steps):
            velocity = self.transformer(x, chunk, step, source, previous=previous if index == 0 else None)
            clean = (x.double() - SIGMAS[step] * velocity.double()).to(source.dtype)
            if index + 1 < len(steps):
                sigma = SIGMAS[steps[index + 1]]
                x = ((1 - sigma) * clean.float() + sigma * noise(step_rng).float()).to(source.dtype)
        return clean

    def _encode(self, pixels, encoder, device):
        return encode_chunk(self.vae, encoder, pixels, device, "Virtual Try-On")

    def _decode(self, clean, decoder, count):
        return decode_chunk(self.vae, decoder, clean, count, 16, "Virtual Try-On")

    @torch.no_grad()
    @generation_progress
    def generate(self, input_prompt, video_guide=None, input_ref_images=None, original_input_ref_images=None,
                 height=None, width=None, frame_num=None, seed=None, callback=None, set_progress_status=None,
                 VAE_tile_size=None, custom_settings=None, model_upsampling=None, fps=None, **kwargs):
        self._early_stop = False
        refs = original_input_ref_images or input_ref_images
        if not refs or len(refs) != 1 or video_guide is None:
            raise ValueError("WearAct needs a video or camera and one garment photo.")
        if not input_prompt.strip():
            raise ValueError("Describe the clothing change and refer to the photo as [image1].")
        if height % 32 or width % 32:
            raise ValueError("WearAct width and height must be multiples of 32.")
        settings = custom_settings or {}
        camera = live_stream.camera_address(video_guide)
        step = settings.get("frames_per_update", "auto")
        if step == "auto":
            step = "4" if camera is not None else "8"
        if step not in ("4", "8"):
            raise ValueError("WearAct needs 4 or 8 frames per update.")
        step = int(step)
        device = runtime.execution_device(self.transformer)
        self.vae.device = runtime.execution_device(self.vae.model)
        tile = VAE_tile_size or 0
        seed = max(0, int(seed or 0))
        noise_rng = torch.Generator(device=device).manual_seed(seed)
        step_rng = torch.Generator(device=device).manual_seed(seed + 1)
        try:
            self._condition(input_prompt, refs[0], (width, height), tile, device, settings.get("kv_cache", "bf16"), step)
            if hasattr(self.vae.model, "tiny_encoder"):
                encoder = self.vae.tiny_encode_stream(tile, provisional=camera is not None)
            else:
                encoder = self.vae.encode_stream((height, width), tile_size=tile)
            decoder = self.vae.decode_stream((height, width), tile_size=0 if self.light else tile)
            check_abort()
            set_phase_status("Reading Video Input")
            with closing(live_edit.open_source(camera or video_guide, fps, frame_num, settings)) as source:
                with checkpoint_modules(m for m in self.vae.model.modules() if not m._modules):
                    return self._edit(source, width, height, step, encoder, decoder, noise_rng, step_rng,
                                      settings, callback, model_upsampling)
        finally:
            self.transformer.close_cache()
            self.vae.model.clear_cache()

    def _edit(self, source, width, height, step, encoder, decoder, noise_rng, step_rng, settings, callback, upsampling):
        total = chunks_for(source.frame_count or 1, step)
        tokens = (width // 32) * (height // 32) * (step // 4)
        previous = None
        with closing(live_edit.EditOutput(source, width, height, upsampling, settings, callback, total)) as output:
            with closing(chunks(source, width, height, step)) as reader, tqdm(total=total, desc="Virtual Try-On", unit="chunks") as bar:
                batches = tiny_chunks(reader) if isinstance(encoder, EncoderStream) and not encoder.provisional else reader
                for chunk, (pixels, times, captures) in enumerate(batches):
                    if self._early_stop:
                        break
                    control = self._encode(pixels, encoder, noise_rng.device)
                    if chunk == 0:
                        set_phase_status("Virtual Try-On")
                        output.start()
                        check_abort()
                    clean = self._denoise(control, chunk, noise_rng, step_rng, previous)
                    del control
                    # The next chunk needs this write only at its first step.
                    # Combine them if MMGP streams enough weights to benefit.
                    # Keep the five-frame anchor separate (different shape).
                    joint = chunk > 0 and runtime.joint_pass_useful(self.transformer, tokens, self.transformer.dim)
                    previous = clean if joint else None
                    if not joint and not self.vae_co_tenant:
                        self.transformer(clean, chunk)
                    if source.live:
                        output.mark_edited(clean.device)
                    output.write(self._decode(clean[0], decoder, len(times)), times, captures)
                    if not joint and self.vae_co_tenant:
                        # Deliver the frame before updating the next chunk's cache.
                        check_abort()
                        self.transformer(clean, chunk)
                    del clean
                    completed = min(total, chunks_for(round(times[-1] * source.fps) + 1, step)) if source.live else chunk + 1
                    bar.update(max(0, completed - bar.n))
                    output.progress(completed - 1)
                    check_abort()
                    if self._early_stop:
                        break
            result = output.finish()
            if result is None and not self._early_stop:
                raise ValueError("The video or camera returned no frames.")
            return result
