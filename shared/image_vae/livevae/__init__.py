# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""LiveVAE streaming I/O shared by the H3 and Wan 2.2 adapters."""
from contextlib import closing

import torch
from mmgp import runtime, transfer
from shared.image_vae import output, tiles, tiling
from shared.utils.phase_progress import vae_decoding_progress, vae_encoding_progress
from shared.utils.utils import guide_to_float
from .model import Stream, load_stage


# Peak GiB above the active stage, including the previous latent's K/V.
# H3 and Wan 2.2, including first graph capture and the PyTorch fallback.
# 640x384, 1280x720 and 1920x1088 peaked at 224/696/1577 MiB for encoding
# and 219/660/1495 MiB for decoding. Add 10% and round up to hundredths.
COSTS = {"encode": [(0.246, 0.25), (0.922, 0.75), (2.089, 1.70)],
         "decode": [(0.246, 0.24), (0.922, 0.71), (2.089, 1.61)]}


def tile_budget(config, capacity, height, width, weights):
    costs = {**COSTS, "weights": weights}
    return tiling.largest_tile(config, capacity, costs, height, width, minimum=256, maximum=4096)


def _regions(height, width, tile):
    # Carriers are global. Use the complete grid whenever the area fits.
    if not tile or height * width <= tile * tile:
        yield 0, 0, height, width, 0, 0
        return
    size = max(8, tile // 16)
    rows, cols = tiles.starts(height // 16, size), tiles.starts(width // 16, size)
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            yield (row * 16, col * 16, min(size * 16, height), min(size * 16, width),
                   (rows[i - 1] + size - row) * 16 if i else 0,
                   (cols[j - 1] + size - col) * 16 if j else 0)


def _blend(part, target, top, left):
    for dim, extent in ((-2, top), (-1, left)):
        if extent:
            edge = part.narrow(dim, 0, extent)
            previous = target.narrow(dim, 0, extent).to(device=part.device, dtype=torch.float32)
            # The ramp must stay fractional even when both tiles are already bytes.
            blended = edge.float()
            output.blend_edge_(blended, previous, dim)
            if edge.dtype == torch.uint8:
                edge.copy_(blended.round_())


def _steps(h3, spans, separate_end):
    position = 0
    for i, span in enumerate(spans):
        last = i == len(spans) - 1
        if not i or last and separate_end:
            delta = None
        elif h3:
            delta = spans[i - 1]
        else:
            delta = 1
        yield i, position, span, delta, last or separate_end and i == len(spans) - 2
        position += span


def encode(stage, video, spans, tile, separate_end=False):
    b, _, length, height, width = video.shape
    if not length or height % 16 or width % 16:
        raise ValueError("LiveVAE needs a nonempty video with dimensions divisible by 16")
    device = runtime.execution_device(stage)
    regions = list(_regions(height, width, tile))
    result = torch.empty((b, stage.z_dim, len(spans), height // 16, width // 16), device=device, dtype=torch.float32)
    # One output projection per tile. The block loop checks cancellation itself,
    # so no progress hooks need to run inside a shared block graph.
    with vae_encoding_progress(len(spans) * len(regions), stage.proj_out, enabled=length > 1):
        for y, x, h, w, top, left in regions:
            with closing(Stream()) as stream:
                for i, start, span, delta, last in _steps(stage.h3, spans, separate_end):
                    if separate_end and i == len(spans) - 1:
                        start = length - 1
                    pixels = video[:, :, min(start, length - 1):start + span, y:y + h, x:x + w]
                    if pixels.device.type == "cpu" and device.type == "cuda":
                        pixels = transfer.from_ram(pixels, device)
                    pixels = guide_to_float(pixels).to(device=device, dtype=stage._model_dtype)
                    if pixels.size(2) < span:
                        pixels = torch.cat((pixels, pixels[:, :, -1:].expand(-1, -1, span - pixels.size(2), -1, -1)), 2)
                    part = stage(pixels, stream, delta, span, last).float()
                    target = result[:, :, i:i + 1, y // 16:(y + h) // 16, x // 16:(x + w) // 16]
                    _blend(part, target, top // 16, left // 16)
                    target.copy_(part)
                    del pixels, part
    return result


def decode(stage, z, spans, tile, rounding, *, separate_end=False, frames=None, height=None, width=None, to_cpu=True):
    device = runtime.execution_device(stage)
    full_height, full_width = z.size(3) * 16, z.size(4) * 16
    height = full_height if height is None else min(height, full_height)
    width = full_width if width is None else min(width, full_width)
    frames = sum(spans) if frames is None else min(frames, sum(spans))
    result = torch.empty((len(z), 3, frames, height, width), device="cpu" if to_cpu else device,
                         dtype=torch.uint8 if rounding else torch.float32)
    regions = [region for region in _regions(full_height, full_width, tile) if region[0] < height and region[1] < width]
    steps = [step for step in _steps(stage.h3, spans, separate_end) if step[1] < frames]
    with vae_decoding_progress(len(steps) * len(regions), stage.proj_out):
        for y, x, h, w, top, left in regions:
            with closing(Stream()) as stream, transfer.RamWriter("decoded video", depth=64, max_bytes=256 << 20) as writer:
                for i, start, span, delta, last in steps:
                    latents = z[:, :, i:i + 1, y // 16:(y + h) // 16, x // 16:(x + w) // 16]
                    pixels = stage(latents.to(device=device, dtype=stage._model_dtype), stream, delta, span, last, rounding)
                    target = result[:, :, start:start + span, y:y + h, x:x + w]
                    part = pixels[:, :, :target.size(2), :target.size(3), :target.size(4)]
                    if not rounding:
                        part = part.float().clamp_(-1, 1)
                    _blend(part, target, min(top, target.size(3)), min(left, target.size(4)))
                    if to_cpu and frames > 1 and device.type == "cuda":
                        writer.write(target, part)
                    else:
                        transfer.copy_(target, part)
                    del pixels, part
    return result
