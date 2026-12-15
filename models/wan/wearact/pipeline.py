# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Streaming virtual try-on for a single video or live camera and one garment image."""
import json
from contextlib import closing, contextmanager
from time import monotonic

import numpy as np
import torch
from accelerate import init_empty_weights
from mmgp import offload, runtime, transfer
from PIL import Image, ImageOps
from tqdm import tqdm

from shared.tinyvae.encoder import EncoderStream, load_video_encoder
from shared.utils import files_locator as fl, live_edit, live_stream
from shared.utils.media_control import checkpoint_modules
from shared.utils.phase_progress import PhaseProgress, check_abort, generation_progress, set_phase_status
from shared.utils.text_encoder_cache import TextEncoderCache
from ..modules.t5 import T5EncoderModel
from ..modules.vae2_2 import Wan2_2_VAE
from . import LIGHT_DECODER, TINY_ENCODER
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
    options = dict(decoder_path=fl.locate_file("vidu_s3/" + LIGHT_DECODER), dec_dim=64) if light else {}
    vae = Wan2_2_VAE(vae_pth=fl.locate_file("Wan2.2_VAE.safetensors"), device="cpu",
                      dtype=torch.bfloat16 if vae_dtype == torch.bfloat16 else torch.float16, **options)
    if model_def.get("video_encoder") == "tiny":
        vae.model.tiny_encoder = load_video_encoder(TINY_ENCODER)
    pipe = {"transformer": transformer, "text_encoder": text.model, "vae": vae.model}
    co_tenants = live_edit.edit_co_tenants(pipe, light, profile, vram_preload)
    return WearAct(transformer, text, vae, light, "vae" in co_tenants), {"pipe": pipe, "coTenantsMap": co_tenants}


def chunks_for(count, step=8):
    return 1 + (max(0, count - 5) + step - 1) // step


def chunks(source, width, height, step=8):
    """Read ahead on disk. A clocked source resumes after the whole first
    update. Keep timestamps only for real frames."""
    w, h = source.source_size
    scale = max(width / w, height / h)
    w, h = round(w * scale), round(h * scale)
    source.set_size(w, h)
    x, y = (w - width) // 2, (h - height) // 2
    initial = (5,) if source.live else (1, 4)
    reads = (step,) if source.live else (4,) * (step // 4)
    with closing(live_stream.ReadAhead(source, initial[0], reads[0])) as reader:
        first = True
        while True:
            frames, times = [], []
            captures = [] if source.live else None
            for count in (initial if first else reads):
                check_abort()
                batch = reader.read()
                if batch is None:
                    break
                data, timestamps = batch
                frames.append(data[:, y:y+height, x:x+width])
                times.extend(timestamps)
                if source.live:
                    captures.extend(source.last_captures)
                if len(data) < count:
                    break
            if not frames:
                return
            pixels = np.concatenate(frames)
            if first and len(times) == 1:
                yield pixels, times, captures
                return
            missing = (5 if first else step) - len(times)
            if missing:
                pixels = np.pad(pixels, ((0, missing), (0, 0), (0, 0), (0, 0)), mode="edge")
            yield pixels, times, captures
            if missing:
                return
            first = False


def tiny_chunks(reader):
    """TAE groups start at frame zero. Supply three future frames without shifting output timestamps."""
    first = True
    current = next(reader, None)
    while current is not None:
        pixels, times, captures = current
        following = next(reader, None)
        future = following[0][:3] if following is not None else pixels[-1:].repeat(3, axis=0)
        yield np.concatenate((pixels if first else pixels[3:], future)), times, captures
        first = False
        current = following


@contextmanager
def stream_tiles(net, stream, count, title):
    """Keep the chunk counter visible for fast calls. Give slow VAE passes
    tile progress without holding up live playback for a terminal update."""
    exact = stream.exact
    total = count * (sum(len(tiles) for _, _, _, tiles in exact.work) if exact is not None else 1)
    phase = PhaseProgress(total, title=title)
    show_at = monotonic() + 1 / 3
    with tqdm(total=total, desc=title, unit="tiles", leave=False, delay=1 / 3, mininterval=1 / 3) as bar:
        def completed(*_):
            check_abort()
            bar.update()
            if monotonic() >= show_at:
                phase.advance(bar.n - phase.completed)

        with net.register_forward_hook(completed):
            yield
    if phase.started:
        set_phase_status("Virtual Try-On")


class WearAct:
    def __init__(self, transformer, text_encoder, vae, light, vae_co_tenant=False):
        self.transformer, self.text_encoder, self.vae = transformer, text_encoder, vae
        self.light = light
        self.vae_co_tenant = vae_co_tenant
        self.text_cache = TextEncoderCache()
        self._interrupt = self._early_stop = False

    def _condition(self, prompt, photo, size, tile, device, precision, step):
        def encode(prompts):
            return self.text_encoder(prompts, runtime.execution_device(self.text_encoder.model), padding="longest")

        set_phase_status("Encoding Text Prompt")
        text = self.text_cache.encode(encode, [prompt], device=device)[0]
        check_abort()
        # The bias of the projection of each padded row is part of the text context.
        text = torch.nn.functional.pad(text, (0, 0, 0, self.transformer.text_len - len(text)))
        garment = ImageOps.pad(photo.convert("RGB"), size, method=Image.Resampling.BILINEAR, color=0)
        ref = self.vae.encode([live_edit.video_tensor(np.array(garment)[None], self.vae.device)], tile_size=tile)[0]
        check_abort()
        set_phase_status("Preparing Garment Reference")
        self.transformer.open_cache(size[1], size[0], device, torch.bfloat16, precision, latents_per_update=step // 4)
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
        if isinstance(encoder, EncoderStream):
            runtime.ensure_loaded(self.vae.model)
            net = self.vae.model.tiny_encoder
            frames = transfer.move(torch.from_numpy(pixels), self.vae.device, non_blocking=True).permute(0, 3, 1, 2)
            count = encoder.tile_count(pixels.shape)
            with stream_tiles(net.progress_layer(count), encoder, count, "VAE Encoding"):
                latent = net(frames, encoder)
            check_abort()
            return latent.transpose(0, 1)[None].to(device, torch.bfloat16)
        frames = live_edit.video_tensor(pixels, self.vae.device)
        parts = (frames,) if len(pixels) <= 4 else (frames[:, :-4], frames[:, -4:])
        with stream_tiles(self.vae.model.encoder, encoder, len(parts), "VAE Encoding"):
            latents = [self.vae.stream_encode(part, encoder) for part in parts]
        check_abort()
        return torch.cat(latents, 1)[None].to(device, torch.bfloat16)

    def _decode(self, clean, decoder, count):
        pixels = torch.empty((count, clean.shape[-2] * 16, clean.shape[-1] * 16, 3), dtype=torch.uint8, device=self.vae.device)
        offset = 0
        with stream_tiles(self.vae.model.decoder, decoder, clean.shape[1], "VAE Decoding"):
            for latent in clean.split(1, dim=1):
                decoded = self.vae.stream_decode(latent, decoder)[:, :count - offset]
                check_abort()
                rgb = decoded.float().add_(1).mul_(127.5).round_().clamp_(0, 255)
                pixels[offset:offset + rgb.shape[1]].copy_(rgb.permute(1, 2, 3, 0))
                offset += rgb.shape[1]
                del rgb, decoded
        if offset != count:
            raise RuntimeError(f"WearAct decoded {offset} of {count} requested frames.")
        return pixels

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
                encoder = EncoderStream(tile, provisional=camera is not None, graphs=self.vae_co_tenant)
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
        stats = settings.get("live_stats") == "on"
        with closing(live_edit.EditOutput(source, width, height, upsampling, stats, callback, total)) as output:
            if source.live:
                output.stream.camera_preview = settings.get("live_preview", "smooth")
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
