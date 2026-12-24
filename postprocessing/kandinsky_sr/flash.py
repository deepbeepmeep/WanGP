# Inference port of kandinskylab/kandinsky-image-sr (MIT, see LICENSE-ImageSR).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Kandinsky ImageSR 2.0 Flash: a pruned one-step transformer whose tokens attend their 31 x 31 neighborhood. It runs once on the latents
of the whole picture; only the autoencoder works by tiles. A wavelet correction then returns the low frequencies to the source's."""
import math

import torch
import torch.nn.functional as F
from mmgp import offload, transfer
from torch import nn

from models.kandinsky6.transformer import OutLayer, VisualEmbeddings, scale_shift_norm
from shared import attention_kit, neighborhood_core
from shared.kernels import ops

from .tiling import boundary_aware_window
from .transformer import ImageFFN, Interrupted, Modulation, grid_rope

DIM, HEAD_DIM, WINDOW, BRIDGE = 2560, 128, 31, 35
# heads and FFN width of each block
LAYOUT = (
    (12, 1280), (12, 1280), (10, 1280), (12, 1280), (10, 2560), (16, 2560), (16, 3840), (20, 5120), (20, 5120), (18, 5120), (20, 5120), (20, 5120),
    (18, 6400), (20, 5120), (20, 6400), (20, 7680), (20, 8960), (20, 7680), (20, 7680), (20, 7680), (20, 7680), (20, 8960), (20, 8960), (20, 8960),
    (20, 8960), (18, 7680), (20, 7680), (20, 7680), (12, 8960), (18, 7680), (18, 7680), (20, 7680), (12, 6400), (10, 3840), (8, 2560), (4, 1280),
    (6, 1280), (4, 1280), (6, 1280), (8, 1280), (4, 1280), (2, 1280), (2, 1280), (4, 1280), (2, 1280), (4, 1280), (4, 1280),
)
TIMESTEPS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244,
             0.27, 0.278, 0.3, 0.312, 0.346, 0.38)
# Pixels: the smallest grid holding a window, the autoencoder's largest tile and the overlap of its tiles. The released pipeline has tiles of
# 1024 overlapping by 256: at 3072 x 2048 these take 25 % less time for pictures of the same quality, without seams, though not hair for hair
# the released ones (34 dB: each tile has its own GroupNorm statistics). Whatever the VAE Tiling setting: they need about 1 GiB, and larger
# ones save no time.
MIN_SIDE, TILE, OVERLAP = 496, 1152, 128


class FlashAttention(nn.Module):
    def __init__(self, heads):
        super().__init__()
        self.num_heads = heads
        self.to_query, self.to_key, self.to_value = (nn.Linear(DIM, heads * HEAD_DIM) for _ in range(3))
        self.query_norm, self.key_norm = (nn.RMSNorm(HEAD_DIM, eps=torch.finfo(torch.float32).eps) for _ in range(2))
        self.out_layer = nn.Linear(heads * HEAD_DIM, DIM)


class FlashBlock(nn.Module):
    def __init__(self, heads, width):
        super().__init__()
        self.self_attention = FlashAttention(heads)
        self.feed_forward = ImageFFN(DIM, width)
        self.register_buffer("visual_modulation_table", torch.empty(len(TIMESTEPS), 6 * DIM, dtype=torch.bfloat16))
        self.register_buffer("xattn_bias_table", torch.empty(len(TIMESTEPS), DIM, dtype=torch.float32))

    def forward(self, x, rope, index, height, width):
        """x: the FP32 residual (1, tokens, dim), updated in place."""
        shift, scale, gate, ff_shift, ff_scale, ff_gate = self.visual_modulation_table[index : index + 1].float().chunk(6, dim=-1)
        a, tokens = self.self_attention, x.shape[1]
        attention_kit.qkv_attention(
            [scale_shift_norm(x, scale, shift, torch.bfloat16)],
            a.to_query,
            a.to_key,
            a.to_value,
            a.num_heads,
            HEAD_DIM,
            lambda q, k, group: ops.interleaved_norm_rope_(q, k, rope, a.query_norm, a.key_norm),
            out_proj=a.out_layer,
            residual=x[0],
            gate=gate,
            segments=[(0, tokens, 0)],
            attention_fn=lambda qkv, group: neighborhood_core.attention(qkv, height, width, WINDOW),
        )
        x.add_(self.xattn_bias_table[index])
        rows = offload.RowSource(x.shape, torch.bfloat16, x.device, lambda start, stop: scale_shift_norm(x[:, start:stop], ff_scale, ff_shift, torch.bfloat16)[0])
        ops.mlp([rows], self.feed_forward.in_layer, self.feed_forward.out_layer, "gelu_erf", residual=x, segments=[(0, tokens, ff_gate)])
        return x


class FlashTransformer(nn.Module):
    def preprocess_loras(self, model_type, state_dict):
        from shared.utils.lora_mapping import convert_lora_keys

        return convert_lora_keys(state_dict, dict(self.named_modules()))

    def __init__(self):
        super().__init__()
        self.visual_embeddings = VisualEmbeddings(16, DIM, (1, 2, 2))
        self.visual_transformer_blocks = nn.ModuleList(FlashBlock(*block) for block in LAYOUT)
        self.bridge = nn.Linear(DIM, DIM, bias=False)
        self.register_buffer("bridge_bias", torch.empty(DIM, dtype=torch.float32))
        self.out_layer = OutLayer(DIM, 512, 16, (1, 2, 2))
        self.out_layer.modulation = Modulation(DIM, 2)
        self.out_layer._lock_dtype = torch.float32  # reads the FP32 residual and timestep embedding
        self.register_buffer("time_embed_table", torch.empty(len(TIMESTEPS), 512, dtype=torch.float32))

    def forward(self, x, t, aborted=None, block_completed=None):
        """x: latents (1, 1, height, width, 16) of the whole picture. The residual stays in FP32, as released."""
        index = TIMESTEPS.index(t)
        x = self.visual_embeddings(x)
        shape = tuple(x.shape[1:4])
        rope = grid_rope(shape, (32, 48, 48), x.device, False)
        x = x.flatten(1, 3).float()
        for number, block in enumerate(self.visual_transformer_blocks):
            if aborted and aborted():
                raise Interrupted()
            if number == BRIDGE:  # in place of the blocks pruned here
                for rows in x[0].split(32768):
                    rows.add_(self.bridge(rows.bfloat16())).add_(self.bridge_bias)
            x = block(x, rope, index, *shape[1:])
            if block_completed is not None:
                block_completed()
        return self.out_layer(x, shape, self.time_embed_table[index : index + 1])


def tile_grid(length):
    """The first pixels and the common side of the autoencoder's tiles over length pixels (a multiple of 16)."""
    if length <= TILE:
        return [0], length
    count = 1 + math.ceil((length - TILE) / (TILE - OVERLAP))
    side = min(TILE, math.ceil((length + (count - 1) * OVERLAP) / count / 16) * 16)
    return [round(i * (length - side) / (count - 1) / 16) * 16 for i in range(count)], side


class SourcePicture:
    """The source (3, height, width) in RAM, read at the output's size (bicubic) by regions of output pixels, FP32 between 0 and 1."""

    def __init__(self, sample, scale, device):
        self.sample, self.scale, self.device = sample, scale, device
        self.size = tuple(n * scale for n in sample.shape[-2:])

    def region(self, top, bottom, left, right):
        """Pixels past the bottom or right of the picture repeat its last ones."""
        s, taps = self.scale, 2 if self.scale > 1 else 0  # source pixels that the bicubic filter reads on each side
        end_y, end_x = min(bottom, self.size[0]), min(right, self.size[1])
        y, x = max(0, top // s - taps), max(0, left // s - taps)
        pixels = transfer.from_ram(self.sample[:, y : -(-end_y // s) + taps, x : -(-end_x // s) + taps], self.device)
        pixels = pixels.float().div_(255) if pixels.dtype == torch.uint8 else pixels.float().add(1).mul_(0.5)
        if s > 1:
            pixels = F.interpolate(pixels[None], scale_factor=s, mode="bicubic", align_corners=False)[0].clamp_(0, 1)
        pixels = pixels[:, top - y * s : end_y - y * s, left - x * s : end_x - x * s]
        return F.pad(pixels, (0, right - end_x, 0, bottom - end_y), mode="replicate")


class WaveletCorrection:
    """Writes the picture's finished rows, given in order, with the source's low frequencies: five dilated binomial filters of the
    difference, computed by bands with the 31 rows of context they need."""

    RADII = (1, 2, 4, 8, 16)

    def __init__(self, source, writer):
        self.source, self.writer = source, writer
        self.output = torch.empty((3, 1, *source.size), dtype=torch.uint8, device="cpu")
        binomial = torch.tensor([0.25, 0.5, 0.25], device=source.device)
        self.kernel = torch.outer(binomial, binomial)[None, None]
        self.rows, self.first, self.next = None, 0, 0  # rows kept from the previous band, the first of them, the next row to write

    def write(self, rows):
        rows = rows if self.rows is None else torch.cat((self.rows, rows), dim=1)
        (height, width), context = self.source.size, sum(self.RADII)
        stop = self.first + rows.shape[1]
        delta = self.source.region(self.first, stop, 0, width).sub_(rows)[:, None]
        for radius in self.RADII:
            delta = F.conv2d(F.pad(delta, (radius,) * 4, mode="replicate"), self.kernel, dilation=radius)
        end = height if stop == height else stop - context
        done = slice(self.next - self.first, end - self.first)
        self.writer.write(self.output[:, 0, self.next : end], delta[:, 0, done].add_(rows[:, done]).clamp_(0, 1).mul_(255).round_().byte())
        keep = max(self.first, end - context)
        self.rows, self.first, self.next = rows[:, keep - self.first :].clone(), keep, end


def upscale(dit, vae, sample, scale, time, device, label, progress, aborted):
    """sample (3, height, width) in RAM, uint8 or -1..1, to uint8 (3, 1, height * scale, width * scale)."""

    def check():
        if aborted and aborted():
            raise Interrupted()

    source = SourcePicture(sample, scale, device)
    height, width = (max(MIN_SIDE, -(-n // 16) * 16) for n in source.size)
    (tops, tile_h), (lefts, tile_w) = tile_grid(height), tile_grid(width)

    def window(y, x, ratio):
        return boundary_aware_window(tile_h // ratio, tile_w // ratio, top=y == 0, bottom=y == tops[-1], left=x == 0, right=x == lefts[-1], device=device)

    progress.phase(f"{label} - Preparing Image", len(tops) * len(lefts), "tiles")
    latents, weights = torch.zeros((1, 16, height // 8, width // 8), device=device), torch.zeros((height // 8, width // 8), device=device)
    for y in tops:
        for x in lefts:
            check()
            pixels = source.region(y, y + tile_h, x, x + tile_w).mul_(2).sub_(1).to(torch.bfloat16)
            region = (..., slice(y // 8, (y + tile_h) // 8), slice(x // 8, (x + tile_w) // 8))
            part = window(y, x, 8)
            with torch.autocast(device.type, torch.bfloat16):  # FP32 norms, and the kernels of the shared autoencoder
                encoded = vae.reg(vae.encoder(pixels[None]))
            latents[region].addcmul_(encoded.float().mul_(vae.scale_factor), part)
            weights[region].add_(part)
            progress.advance()
    latents.div_(weights.clamp_min_(1e-8))
    progress.phase(f"{label} - Denoising", len(dit.visual_transformer_blocks), "layers")
    prediction = dit(latents.permute(0, 2, 3, 1).unsqueeze(1), time, aborted, progress.advance)
    latents.sub_(prediction[:, 0].permute(0, 3, 1, 2).float(), alpha=time).div_(vae.scale_factor)
    del prediction, weights
    progress.phase(f"{label} - Decoding Image", len(tops) * len(lefts), "tiles")
    band, weights = torch.zeros((3, tile_h, width), device=device), torch.zeros((tile_h, width), device=device)
    with transfer.RamWriter() as writer:
        corrected = WaveletCorrection(source, writer)
        for y, following in zip(tops, [*tops[1:], height]):
            for x in lefts:
                check()
                with torch.autocast(device.type, torch.bfloat16):
                    rgb = vae.decoder(latents[..., y // 8 : (y + tile_h) // 8, x // 8 : (x + tile_w) // 8].to(torch.bfloat16))[0]
                part = window(y, x, 1)
                band[..., x : x + tile_w].addcmul_(rgb.float().clamp_(-1, 1).add_(1).mul_(0.5), part)
                weights[:, x : x + tile_w].add_(part)
                progress.advance()
            rows = following - y
            corrected.write(band[:, :rows].div(weights[:rows].clamp_min(1e-8))[:, : source.size[0] - y, : source.size[1]])
            for tensor in (band, weights):  # the next row of tiles overlaps the rows left
                left = tensor[..., rows:, :].clone()
                tensor.zero_()[..., : tile_h - rows, :] = left
    return corrected.output
