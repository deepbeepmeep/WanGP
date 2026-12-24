# Copyright (c) 2026 DeepBeepMeep - WanGP Community License 2.0.
"""Decoded-media Kandinsky SR on MMGP profile 0. Accumulate overlapping tiles in RAM."""

import math
import sys
from contextlib import closing
from itertools import product
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from mmgp import offload, runtime, transfer
from tqdm import tqdm

from models.kandinsky6.piflow import DXPolicy, policy_rollout, segment_schedule, shift_timesteps
from postprocessing.memory import minimal_vram
from shared.utils import offload_registry
from shared.utils.media_control import controlled_model_loading, loading_callback
from . import flash
from .transformer import SRTransformer, Interrupted

# Reserved GiB measured on causal 1+4-frame encodes under MMGP profile 0.
# Include 0.25 GiB of headroom above the measured weight slots.
ENCODE_COSTS = {
    True: {"weights": 3.25, "encode": [(0.065536, 0.19), (0.262144, 0.41), (0.589824, 0.66), (1.6384, 1.53)]},
    False: {"weights": 3.25, "encode": [(0.065536, 0.29), (0.262144, 0.63), (0.589824, 1.29), (1.6384, 2.94)]},
}

# The consumer requests one denoised SR tile at a time, up to 512 x 768 pixels.
DECODE_COSTS = {
    True: {"weights": 3.25, "decode": [(0.065536, 0.42), (0.262144, 1.25), (0.393216, 1.78)]},
    False: {"weights": 3.25, "decode": [(0.065536, 0.57), (0.262144, 1.63), (0.393216, 2.40)]},
}

CREATIVITY = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


def video_positions(length, tile):
    span = (length - tile) // 16
    if span == 0:
        return [0]
    intervals = math.ceil(span / max(1, math.floor(tile * 0.8 / 16)))
    return [round(i * span / intervals) * 16 for i in range(intervals + 1)]


class _SRProgress:
    """One console bar and matching postprocessing events for successive SR phases."""

    def __init__(self, report):
        self.report = report
        self.bar = None

    def phase(self, title, total, unit):
        self.title, self.total, self.unit = title, total, unit
        self.completed = 0
        self.next_update = monotonic() + 1 / 3
        if self.bar is None:
            self.bar = tqdm(desc=title, total=total, unit=unit, miniters=1, mininterval=1 / 3)
        else:
            self.bar.set_description_str(title, refresh=False)
            self.bar.unit = unit
            self.bar.reset(total=total)
        if self.report:
            self.report(title, 0, total, unit)

    def advance(self):
        self.completed += 1
        self.bar.update()
        if self.report and (self.completed == self.total or monotonic() >= self.next_update):
            self.next_update = monotonic() + 1 / 3
            self.report(self.title, self.completed, self.total, self.unit)

    def close(self):
        if self.bar is not None:
            self.bar.close()


def denoise_video(model, latent, generator, aborted, progress=None, tile_label=""):
    state = latent.permute(0, 2, 3, 4, 1)
    noise = torch.randn(state.shape, device=state.device, dtype=state.dtype, generator=generator)
    state = state * math.sqrt(1 - 0.7**2) + noise * 0.7
    raw = torch.ones((1, 1, 1, 1, 1), device=state.device, dtype=torch.float32)
    sigma = raw
    schedule = segment_schedule(2, 0.5, 1e-6)
    block_completed = progress.advance if progress is not None else None
    for step, size in enumerate(schedule, 1):
        if progress is not None:
            progress.phase(
                f"{tile_label} - Denoising {step}/{len(schedule)}", len(model.visual_transformer_blocks), "layers"
            )
        segment = torch.full_like(raw, size)
        target = (raw - segment).clamp(min=0)
        model_input = F.pad(state.to(torch.bfloat16), (0, 65))
        prediction = model(model_input, (sigma * 1000).flatten(), aborted, block_completed)
        grid = prediction.unflatten(-1, (10, 64)).movedim(-2, 1)
        policy = DXPolicy(grid, state, sigma, segment, 5, 1e-6)
        state = policy_rollout(state, sigma, raw, target, 128, policy)
        raw = target
        sigma = shift_timesteps(raw, 5)
    return state.permute(0, 4, 1, 2, 3)


class SRRuntime:
    def __init__(self, video, flash=False):
        self.video, self.flash = video, flash
        self.label = "Kandinsky Video SR 2.0" if video else f"Kandinsky ImageSR 2.0{' Flash' if flash else ''}"
        self.manager = self.loaded = None

    @controlled_model_loading
    def load(self, paths, scale, init_pipe):
        if self.loaded == paths:
            return
        self.release()
        with init_empty_weights(include_buffers=True):
            dit = flash.FlashTransformer() if self.flash else SRTransformer(self.video)
            if self.video:
                from .video_vae import VideoKVAE
                from .latent_upscaler import Kandinsky6SRLatentUpscaler

                vae = VideoKVAE()
                up = Kandinsky6SRLatentUpscaler(scale, 64, (2048, 1024, 512), 5, 3, 3, 2)
            else:
                from models.flux.modules.autoencoder import AutoEncoder, AutoEncoderParams

                vae = AutoEncoder(
                    AutoEncoderParams(
                        resolution=256,
                        in_channels=3,
                        ch=128,
                        out_ch=3,
                        ch_mult=[1, 2, 4, 4],
                        num_res_blocks=2,
                        z_channels=16,
                        scale_factor=0.3611,
                        shift_factor=0.0,
                    )
                )
        pipe = {"transformer": dit, "vae": vae}
        if self.video:
            pipe["latent_upscaler"] = up
        for module, filename in zip(pipe.values(), paths, strict=True):
            offload.load_model_data(
                module,
                filename,
                writable_tensors=False,
                default_dtype=None if module is dit else torch.bfloat16,
                fp32_dtype=None,
                verboseLevel=-1,
            )
            module.eval().requires_grad_(False)
        dit._convertWeightsFloatTo = None
        args = getattr(sys.modules.get("wgp"), "args", None)
        source = Path(paths[0])
        if getattr(args, "save_quantized", False) and source.stem.endswith("_bf16"):
            convrot = bool(getattr(args, "convrot", False))
            suffix = "_int8_convrot" if convrot else "_quanto_bf16_int8"
            target = source.with_stem(source.stem.removesuffix("_bf16") + suffix)
            if not target.exists():
                if convrot:
                    from shared.convert.convrot import save_convrot_model

                    save_convrot_model(dit, source, target, verboseLevel=1)
                else:
                    offload.save_model(dit, str(target), do_quantize=True)
                tqdm.write(f"Saved {target.name}")
        kwargs = {}
        profile = init_pipe(pipe, kwargs, 0)
        self.cache_on_cpu = minimal_vram(kwargs)
        self.manager = offload.profile(
            pipe,
            profile_no=profile,
            loading_callback=loading_callback(),
            quantizeTransformer=False,
            convertWeightsFloatTo=torch.bfloat16,
            verboseLevel=-1,
            **kwargs,
        )
        self.dit, self.vae = dit, vae
        self.up = pipe.get("latent_upscaler")
        self.loaded = paths
        offload_registry.register_offloadobj(self.label, self.manager, self.release)

    def release(self):
        if self.manager is not None:
            offload_registry.unregister_offloadobj(self.label, self.manager)
            self.manager.release()
        self.dit = self.vae = self.up = self.manager = self.loaded = None

    def _image(self, sample, scale, creativity, aborted, report):
        from .tiling import TileCanvas, pad_to_min_tile, tile_positions, boundary_aware_window

        device = runtime.execution_device(self.dit)
        low = 1024 // scale
        image, h, w = pad_to_min_tile(sample[:, 0].unsqueeze(0), low)
        ph, pw = image.shape[-2:]
        tops, lefts = [tile_positions(n, low, low * 3 // 4) for n in (ph, pw)]
        direct = len(tops) == len(lefts) == 1
        output_size = (h * scale, w * scale)
        if not direct:
            canvas = TileCanvas(1, 1024, pw * scale, output_size, output_size, image=True)
        time = CREATIVITY[scale][creativity]
        num_tiles = len(tops) * len(lefts)
        with closing(_SRProgress(report)) as progress:
            for row, y in enumerate(tops):
                with transfer.RamWriter() as writer:
                    for col, x in enumerate(lefts):
                        if aborted and aborted():
                            raise Interrupted()
                        tile_label = f"{self.label} - Tile {row * len(lefts) + col + 1}/{num_tiles}"
                        progress.phase(f"{tile_label} - Preparing Image", 1, "tiles")
                        pixels = image[..., y : y + low, x : x + low]
                        pixels = pixels.float().div_(255) if pixels.dtype == torch.uint8 else (pixels.float() + 1) * 0.5
                        pixels = transfer.from_ram(pixels, device)
                        pixels = F.interpolate(pixels, size=(1024, 1024), mode="bicubic", align_corners=False)
                        pixels = (pixels.clamp_(0, 1) * 2 - 1).to(torch.bfloat16)
                        with torch.autocast(device.type, torch.bfloat16):  # FP32 norms, and the kernels of the shared autoencoder
                            latents = self.vae.reg(self.vae.encoder(pixels))
                        latents = latents.float() * self.vae.scale_factor
                        progress.advance()
                        progress.phase(f"{tile_label} - Denoising", len(self.dit.visual_transformer_blocks), "layers")
                        pred = self.dit(latents.permute(0, 2, 3, 1).unsqueeze(1), time, aborted, progress.advance)
                        corrected = latents - time * pred[:, 0].permute(0, 3, 1, 2).float()
                        progress.phase(f"{tile_label} - Decoding Image", 1, "tiles")
                        with torch.autocast(device.type, torch.bfloat16):
                            rgb = self.vae.decoder((corrected / self.vae.scale_factor).to(torch.bfloat16))[0]
                        if direct:
                            pixels = rgb[:, : output_size[0], : output_size[1]].float().add_(1).mul_(0.5).clamp_(0, 1)
                            output = pixels.mul_(255).round_().byte().cpu().unsqueeze(1)
                        else:
                            window = boundary_aware_window(
                                1024,
                                1024,
                                top=y == 0,
                                bottom=y == tops[-1],
                                left=x == 0,
                                right=x == lefts[-1],
                                device="cpu",
                            )
                            canvas.write(writer, rgb.unsqueeze(1), 0, 0, x * scale, window)
                            canvas.weights[:, x * scale : x * scale + 1024].add_(window)
                        progress.advance()
                if not direct:
                    canvas.flush(y * scale, (tops[row + 1] if row + 1 < len(tops) else ph) * scale)
        return output if direct else canvas.finish()

    def _encode_video(self, sample, resized, padded, tile, device, aborted, report=None):
        from .video_vae import cache_policy

        frames = sample.size(0)
        sh, sw = resized
        ph, pw = padded
        # K-VAE has only local spatial operations. In input pixels its maximum
        # receptive-field radius is 1 + 5*(1+2+4+8) + (4+4+1)*16 = 220.
        # Align the halo to its four spatial downsamplers.
        halo = 224

        def regions(length):
            if not tile or length <= tile:
                return [(0, length, 0, length)]
            result = []
            start = 0
            while start < length:
                low = max(0, start - halo)
                high = min(low + tile, length)
                end = high if high == length else high - halo
                result.append((start, end, low, high))
                start = end
            return result

        def prepare(part):
            if part.dtype != torch.uint8:
                part = (part.float() + 1) * 127.5
            if part.shape[-2:] != resized:
                part = (
                    F.interpolate(part.float(), size=resized, mode="bilinear", align_corners=False)
                    .round_()
                    .clamp_(0, 255)
                )
            if padded != resized:
                mode = "reflect" if ph - sh < sh and pw - sw < sw else "replicate"
                part = F.pad(part, (0, pw - sw, 0, ph - sh), mode=mode)
            return part

        ys, xs = regions(ph), regions(pw)
        tiled = len(ys) * len(xs) > 1
        prepare_roi = tiled and (sample.shape[-2:] != resized or resized != padded or sample.dtype != torch.uint8)

        depth = 1 + math.ceil((frames - 1) / 4)
        latents = torch.empty((1, 64, depth, ph // 16, pw // 16), device="cpu", dtype=torch.bfloat16)
        with closing(_SRProgress(report)) as progress, transfer.RamWriter("encoded latents") as writer:
            progress.phase(f"{self.label} - Encoding Source Video", len(ys) * len(xs) * depth, "tiles")
            for (y, end_y, low_y, high_y), (x, end_x, low_x, high_x) in product(ys, xs):
                source = sample[..., low_y:high_y, low_x:high_x] if tiled and not prepare_roi else sample
                cache = self.vae.encoder.make_cache()
                for i in range(depth):
                    if aborted and aborted():
                        raise Interrupted()
                    start, end = (0, 1) if i == 0 else (4 * i - 3, 4 * i + 1)
                    indices = torch.arange(start, end, device=source.device).clamp_max(frames - 1)
                    pixels = source.index_select(0, indices)
                    if prepare_roi:
                        # Resize / pad at most four frames, then upload this region.
                        # Keep the tile's causal history without materializing a second clip in RAM.
                        pixels = prepare(pixels)[..., low_y:high_y, low_x:high_x]
                    pixels = transfer.from_ram(pixels, device)
                    if not tiled:
                        pixels = prepare(pixels)
                    pixels = (pixels.float() / 128 - 1).permute(1, 0, 2, 3)[None].to(torch.bfloat16)
                    cache_policy(cache, i + 1 == depth, self.cache_on_cpu)
                    moments = self.vae.encoder(pixels, cache)
                    center = moments[
                        0, :64, 0, (y - low_y) // 16 : (end_y - low_y) // 16, (x - low_x) // 16 : (end_x - low_x) // 16
                    ]
                    writer.write(
                        latents[0, :, i, y // 16 : end_y // 16, x // 16 : end_x // 16], center.mul(self.vae.scale)
                    )
                    del moments, center
                    progress.advance()
        return latents

    def _video(self, sample, scale, seed, aborted, report, vae_config):
        from .tiling import TileCanvas, resized_regions, write_video_region
        from .video_vae import cache_policy
        from shared.image_vae import tiling

        device = runtime.execution_device(self.dit)
        frames, h, w = sample.shape[1:]
        factor = 2 if scale == 2.25 else int(scale)
        base_h, base_w = min(((512, 512), (512, 768), (768, 512)), key=lambda hw: abs(hw[1] / hw[0] - w / h))
        th, tw = base_h // factor, base_w // factor
        sample = sample.permute(1, 0, 2, 3)
        sh, sw = (max(16, round(h * 1.125 / 16) * 16), max(16, round(w * 1.125 / 16) * 16)) if scale == 2.25 else (h, w)
        ph, pw = max(th, math.ceil(sh / 16) * 16), max(tw, math.ceil(sw / 16) * 16)
        tops, lefts = video_positions(ph, th), video_positions(pw, tw)
        capacity = torch.cuda.get_device_properties(device).total_memory / (1 << 20)
        tile = tiling.largest_tile(vae_config, capacity, ENCODE_COSTS[self.cache_on_cpu], ph, pw, step=16, minimum=576)
        latents = self._encode_video(sample, (sh, sw), (ph, pw), tile, device, aborted, report)
        crop_size, output_size = (sh * factor, sw * factor), (round(h * scale), round(w * scale))
        decode_tile = tiling.largest_tile(
            vae_config, capacity, DECODE_COSTS[self.cache_on_cpu], base_h, base_w, step=16, minimum=256
        )
        direct = len(tops) == len(lefts) == 1
        if direct:
            output = torch.empty((3, frames, *output_size), device="cpu", dtype=torch.uint8)
        else:
            canvas = TileCanvas(frames, base_h, pw * factor, crop_size, output_size)
        side = decode_tile or max(base_h, base_w)
        axes = []
        for base, crop, out in zip((base_h, base_w), crop_size, output_size):
            if direct and decode_tile and crop_size != output_size:
                axes.append(resized_regions(crop, out, side, device))
            else:
                axes.append([((i, min(base, i + side)), i, None) for i in range(0, base, side)])
        boxes = []
        for yr, xr in product(*axes):
            bounds = (yr[0], xr[0])
            plan = self.vae.decoder.spatial_plan((base_h // 16, base_w // 16), bounds) if decode_tile else None
            boxes.append((yr, xr, plan))
        next_top = dict(zip(tops, [*tops[1:], ph]))
        window = (
            torch.hann_window(base_h + 2, device="cpu")[1:-1, None]
            * torch.hann_window(base_w + 2, device="cpu")[None, 1:-1]
        )
        generator = torch.Generator(device=device).manual_seed(seed)
        if direct:
            gpu_window = window.to(device)
        num_tiles = len(tops) * len(lefts)
        with closing(_SRProgress(report)) as progress:
            for row, y in enumerate(tops):
                # All asynchronous blend callbacks for this horizontal band finish before it shifts.
                with transfer.RamWriter(depth=64, max_bytes=64 << 20) as writer:
                    for col, x in enumerate(lefts):
                        if aborted and aborted():
                            raise Interrupted()
                        tile_label = f"{self.label} - Tile {row * len(lefts) + col + 1}/{num_tiles}"
                        progress.phase(f"{tile_label} - Upscaling Latents", 1, "tiles")
                        patch = transfer.from_ram(
                            latents[..., y // 16 : (y + th) // 16, x // 16 : (x + tw) // 16], device
                        )
                        high = self.up(patch)
                        progress.advance()
                        high = denoise_video(self.dit, high, generator, aborted, progress, tile_label)
                        progress.phase(f"{tile_label} - Decoding Video", len(boxes) * high.size(2), "tiles")
                        for yr, xr, plan in boxes:
                            cache = self.vae.decoder.make_cache()
                            offset = 0
                            for z in high.split(1, dim=2):
                                if aborted and aborted():
                                    raise Interrupted()
                                cache_policy(cache, offset + (1 if offset == 0 else 4) >= frames, self.cache_on_cpu)
                                rgb = self.vae.decoder((z / self.vae.scale).to(torch.bfloat16), cache, plan)[0]
                                count = min(rgb.size(1), frames - offset)
                                rgb = rgb[:, :count]
                                if direct:
                                    write_video_region(writer, output, rgb, offset, gpu_window, crop_size, yr, xr)
                                else:
                                    top, bottom = yr[0]
                                    left, right = xr[0]
                                    canvas.write(
                                        writer, rgb, offset, top, x * factor + left, window[top:bottom, left:right]
                                    )
                                offset += count
                                progress.advance()
                            if offset != frames:
                                raise RuntimeError(f"KVAE decoded {offset} frames, expected {frames}")
                        if not direct:
                            canvas.weights[:, x * factor : x * factor + base_w].add_(window)
                        del cache, high
                if not direct:
                    canvas.flush(y * factor, next_top[y] * factor)
        return output if direct else canvas.finish()

    @torch.inference_mode()
    def upscale(
        self, sample, scale, *, seed=0, creativity=4, vae_config=0, abort_callback=None, progress_callback=None
    ):
        try:
            if self.video:
                return self._video(sample, scale, seed, abort_callback, progress_callback, vae_config)
            if self.flash:
                with closing(_SRProgress(progress_callback)) as progress:
                    device, time = runtime.execution_device(self.dit), CREATIVITY[int(scale)][int(creativity)]
                    return flash.upscale(self.dit, self.vae, sample[:, 0], int(scale), time, device, self.label, progress, abort_callback)
            return self._image(sample, int(scale), int(creativity), abort_callback, progress_callback)
        except Interrupted:
            return None
