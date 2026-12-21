# Copyright 2025 The Kandinsky Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Causal 3D K-VAE used by the Kandinsky 6 video super-resolution pipeline."""

# Adapted from huggingface/diffusers v0.42.0. WanGP inference and checkpoint layout.
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmgp import transfer
from shared.image_vae.tiles import halo_plan
from shared.utils.media_control import inference_checkpoint
from shared.utils.conv_bands import band_rows


# Number of pixel frames encoded or decoded per causal segment. Segmentation only bounds peak memory: the causal
# convolutions carry their padding state from one segment to the next, so the result matches a single-pass call.
SEGMENT_FRAMES = 16
# Element count above which a convolution input is processed in temporal chunks.
CONV_CHUNK_ELEMENTS = 2 * 10**9


class Kandinsky6SRSafeConv3d(nn.Conv3d):
    """`Conv3d` that splits very large inputs along the time axis and convolves them chunk by chunk.

    Each chunk is padded with the last `kernel_size - 1` frames of the previous chunk before convolving, so the result
    is identical to running the convolution on the whole tensor at once; this only bounds peak memory.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() <= CONV_CHUNK_ELEMENTS:
            return super().forward(x)

        kernel_size = self.kernel_size[0]
        chunks = torch.chunk(x, math.ceil(x.numel() / CONV_CHUNK_ELEMENTS), dim=2)
        if kernel_size > 1 and any(chunk.size(2) < kernel_size for chunk in chunks):
            # Chunks shorter than the kernel: slide one window at a time instead.
            if chunks[0].numel() * (kernel_size / chunks[0].size(2)) >= CONV_CHUNK_ELEMENTS:
                raise ValueError("frames are too big for Conv3d")
            stride = self.stride[0]
            windows = range(0, x.size(2) - kernel_size + 1, stride)
            return torch.cat([nn.Conv3d.forward(self, x[:, :, i : i + kernel_size]) for i in windows], dim=2)

        outputs = []
        for i, chunk in enumerate(chunks):
            if i == 0 or kernel_size == 1:
                carried = chunk
            else:
                carried = torch.cat([carried[:, :, -kernel_size + 1 :], chunk], dim=2)
            outputs.append(super().forward(carried))
        return torch.cat(outputs, dim=2)


class Kandinsky6SRCausalConv3d(nn.Module):
    """Causal 3D convolution whose temporal padding is carried across segments through a `cache` dict.

    Height and width are zero-padded symmetrically. Along time the first segment is padded by repeating its first frame
    `kernel_size - 1` times; later segments are padded with the frames the previous segment left behind in
    `cache["padding"]`, so a video processed segment by segment matches a single pass.

    This caching is not an optional performance knob: it is what lets `Kandinsky6SRVAE.encode`/`decode` process an
    arbitrarily long video in bounded-memory segments (see `SEGMENT_FRAMES`) while reproducing the exact output of a
    single non-causal pass. Without it, each segment would need the raw frames the previous segment already consumed in
    order to rebuild correct padding - a lookback window that grows with network depth, rather than the bounded,
    constant-size cache this class carries instead - which defeats the point of processing the video in segments.

    `cache` is mutated in place: the caller passes the same dict to every segment, and this class writes the padding it
    leaves behind directly into `cache["padding"]` before returning.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        super().__init__()
        if not isinstance(kernel_size, tuple):
            kernel_size = (kernel_size,) * 3
        time_kernel_size, height_kernel_size, width_kernel_size = kernel_size
        if not (height_kernel_size % 2 and width_kernel_size % 2):
            raise ValueError(
                f"height_kernel_size and width_kernel_size must be odd, got {height_kernel_size} and "
                f"{width_kernel_size}"
            )
        self.height_pad = height_kernel_size // 2
        self.width_pad = width_kernel_size // 2
        self.time_pad = time_kernel_size - 1
        self.time_kernel_size = time_kernel_size
        self.time_stride = stride[0]
        self.conv = Kandinsky6SRSafeConv3d(in_channels, out_channels, kernel_size, stride=stride)

    @staticmethod
    def make_cache() -> dict:
        return {"padding": None}

    def forward(self, hidden_states: torch.Tensor, cache: dict) -> torch.Tensor:
        batch, channels, num_frames, height, width = hidden_states.shape
        previous = cache.pop("padding")
        if previous is None:
            previous = hidden_states[:, :, :1].expand(-1, -1, self.time_pad, -1, -1)
        carried = previous.shape[2]
        stride = self.time_stride
        output_frames = (carried + num_frames - self.time_kernel_size) // stride + 1
        row_bytes = (
            batch
            * width
            * max(channels * (num_frames + carried), self.conv.out_channels * output_frames)
            * hidden_states.element_size()
        )
        rows = band_rows(height, row_bytes, halo=self.height_pad)
        output = None
        for y in range(0, height, rows):
            stop = min(y + rows, height)
            lo, hi = max(0, y - self.height_pad), min(height, stop + self.height_pad)
            band = hidden_states[..., lo:hi, :]
            if carried:
                band = torch.cat((transfer.from_ram(previous[..., lo:hi, :], band.device), band), dim=2)
            if self.height_pad or self.width_pad:
                band = F.pad(
                    band, (self.width_pad, self.width_pad, self.height_pad - (y - lo), self.height_pad - (hi - stop))
                )
            convolved = self.conv(band)
            if rows >= height:
                output = convolved
            else:
                if output is None:
                    output = convolved.new_empty((batch, self.conv.out_channels, output_frames, height, width))
                output[..., y:stop, :].copy_(convolved)
            del band, convolved

        if not cache.get("last"):
            # The next causal window starts after the last output's stride.
            offset = output_frames * stride - carried
            tail = hidden_states[:, :, max(offset, 0) :]
            device = "cpu" if cache.get("cpu") else hidden_states.device
            if offset < 0:
                tail = torch.cat((previous[:, :, offset:].to(device), tail.to(device)), dim=2)
            else:
                tail = tail.to(device, copy=True)
            cache["padding"] = tail
        return output


def cache_policy(cache, last, on_cpu):
    """Mark causal history for this segment, retaining it only if another segment will read it."""
    if isinstance(cache, list):
        for child in cache:
            cache_policy(child, last, on_cpu)
    elif isinstance(cache, dict):
        if "padding" in cache:
            cache.update(last=last, cpu=on_cpu)
        else:
            for child in cache.values():
                cache_policy(child, last, on_cpu)


class Kandinsky6VAERMSNorm(nn.Module):
    """RMS normalization over the channel axis of a `(B, C, T, H, W)` tensor, computed in float32.

    Same idea as `WanRMS_norm` (`autoencoder_kl_wan.py`) / `QwenImageRMS_norm` (`autoencoder_kl_qwenimage.py`), but not
    a verbatim copy of either, so it is not marked `# Copied from`: it is hardcoded to the channel-first 5D layout used
    throughout this VAE instead of taking `channel_first`/`images` flags, always upcasts to float32 rather than only
    for fp16/bf16/fp8 inputs, and has no learnable bias term.
    """

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.scale = num_channels**0.5
        self.gamma = nn.Parameter(torch.ones(num_channels, 1, 1, 1))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        height = hidden_states.size(-2)
        rows = band_rows(height, (hidden_states.numel() // height) * 4)
        output = None
        for y in range(0, height, rows):
            part = hidden_states[..., y : y + rows, :]
            result = F.normalize(part.float(), dim=1).to(part.dtype).mul_(self.scale).mul_(self.gamma)
            if rows >= height:
                return result
            if output is None:
                output = torch.empty_like(hidden_states)
            output[..., y : y + rows, :].copy_(result)
        return output


class Kandinsky6SRSpatialNorm3D(nn.Module):
    """Channel RMS normalization modulated by two pointwise projections of the latent.

    Nearest sampling carries these projected values onto each spatial band. The first
    segment keeps its leading frame separate when mapping the temporal coordinates.
    """

    def __init__(self, num_channels: int, zq_channels: int) -> None:
        super().__init__()
        self.norm_layer = Kandinsky6VAERMSNorm(num_channels)
        self.conv_y = Kandinsky6SRSafeConv3d(zq_channels, num_channels, kernel_size=1)
        self.conv_b = Kandinsky6SRSafeConv3d(zq_channels, num_channels, kernel_size=1)

    @staticmethod
    def make_cache() -> dict:
        return {"is_first_segment": True}

    def forward(self, hidden_states, zq, cache, region=None):
        # Resize time on the small latent grid. Spatial nearest samples use their
        # global coordinates even when a decoder region begins between latent pixels.
        time, height, width = hidden_states.shape[-3:]
        scale, top, left = region or (height // zq.size(-2), 0, 0)
        # Both conditioning projections are pointwise. Project only the distinct
        # latent samples, then broadcast their values over the requested feature rows.
        low_y, low_x = top // scale, left // scale
        latent = zq[..., low_y : -(-(top + height) // scale), low_x : -(-(left + width) // scale)]
        first = cache["is_first_segment"]
        cache["is_first_segment"] = False

        def project(layer):
            value = layer(latent)
            if value.size(2) == time:
                return value
            size = value.shape[-2:]
            if first and value.size(2) > 1:
                rest = F.interpolate(value[:, :, 1:], size=(time - 1, *size), mode="nearest")
                return torch.cat((value[:, :, :1], rest), dim=2)
            return F.interpolate(value, size=(time, *size), mode="nearest")

        gain, bias = project(self.conv_y), project(self.conv_b)
        rows = band_rows(height, hidden_states.numel() // height * hidden_states.element_size())
        output = None

        def expand(value, y, end):
            lo, hi = (top + y) // scale, -(-(top + end) // scale)
            part = value[..., lo - low_y : hi - low_y, :]
            if scale != 1:
                part = F.interpolate(part, scale_factor=(1, scale, scale), mode="nearest")
            row, col = (top + y) % scale, left % scale
            return part[..., row : row + end - y, col : col + width]

        for y in range(0, height, rows):
            end = min(height, y + rows)
            value = self.norm_layer(hidden_states[..., y:end, :])
            value.mul_(expand(gain, y, end)).add_(expand(bias, y, end))
            if rows == height:
                return value
            if output is None:
                output = torch.empty_like(hidden_states)
            output[..., y:end, :].copy_(value)
        return output


class Kandinsky6SRResnetBlock3D(nn.Module):
    """Causal residual block; decoder blocks modulate their norms with the latent `zq`.

    `conv1`/`conv2` (`Kandinsky6SRCausalConv3d`) and, for decoder blocks, `norm1`/`norm2` (`Kandinsky6SRSpatialNorm3D`)
    each mutate the matching key of the `cache` dict this block is given in place.
    """

    def __init__(self, in_channels: int, out_channels: int, zq_channels: int | None = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if zq_channels is None:
            self.norm1 = Kandinsky6VAERMSNorm(in_channels)
            self.norm2 = Kandinsky6VAERMSNorm(out_channels)
        else:
            self.norm1 = Kandinsky6SRSpatialNorm3D(in_channels, zq_channels)
            self.norm2 = Kandinsky6SRSpatialNorm3D(out_channels, zq_channels)
        self.conv1 = Kandinsky6SRCausalConv3d(in_channels, out_channels, kernel_size=3)
        self.conv2 = Kandinsky6SRCausalConv3d(out_channels, out_channels, kernel_size=3)
        if in_channels != out_channels:
            self.nin_shortcut = Kandinsky6SRSafeConv3d(in_channels, out_channels, kernel_size=1)

    def make_cache(self) -> dict:
        cache = {"conv1": self.conv1.make_cache(), "conv2": self.conv2.make_cache()}
        if isinstance(self.norm1, Kandinsky6SRSpatialNorm3D):
            cache["norm1"] = self.norm1.make_cache()
            cache["norm2"] = self.norm2.make_cache()
        return cache

    def forward(
        self, hidden_states: torch.Tensor, cache: dict, zq: torch.Tensor | None = None, region=None
    ) -> torch.Tensor:
        inference_checkpoint()
        residual = hidden_states
        if zq is None:
            hidden_states = self.norm1(hidden_states)
        else:
            hidden_states = self.norm1(hidden_states, zq, cache["norm1"], region)
        hidden_states = self.conv1(F.silu(hidden_states, inplace=True), cache["conv1"])
        if zq is None:
            hidden_states = self.norm2(hidden_states)
        else:
            hidden_states = self.norm2(hidden_states, zq, cache["norm2"], region)
        hidden_states = self.conv2(F.silu(hidden_states, inplace=True), cache["conv2"])
        if self.in_channels != self.out_channels:
            residual = self.nin_shortcut(residual)
        return hidden_states.add_(residual)


class Kandinsky6SRDownsample(nn.Module):
    """Spatial 2x downsample (strided conv plus pixel-unshuffle average) with an optional causal temporal 2x.

    See `Kandinsky6SRUpsample` for the upsampling counterpart.
    """

    def __init__(self, in_channels: int, compress_time: bool) -> None:
        super().__init__()
        out_channels = 2 * in_channels
        self.compress_time = compress_time
        self.unshuffle = nn.PixelUnshuffle(2)
        self.spatial_conv = Kandinsky6SRSafeConv3d(
            in_channels, out_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)
        )
        if compress_time:
            self.temporal_conv = nn.ModuleList(
                [
                    Kandinsky6SRCausalConv3d(out_channels, out_channels, kernel_size=(2, 1, 1), stride=(1, 1, 1)),
                    Kandinsky6SRCausalConv3d(out_channels, out_channels, kernel_size=(2, 1, 1), stride=(2, 1, 1)),
                ]
            )
        self.linear = Kandinsky6SRSafeConv3d(out_channels, out_channels, kernel_size=1)

    def make_cache(self) -> dict:
        if not self.compress_time:
            return {}
        return {"temporal_conv": [conv.make_cache() for conv in self.temporal_conv]}

    def forward(self, hidden_states: torch.Tensor, cache: dict) -> torch.Tensor:
        batch_size, channels, num_frames, height, width = hidden_states.shape

        out_height = height // 2
        rows = band_rows(out_height, 2 * hidden_states.numel() // height * hidden_states.element_size(), halo=1)
        spatial = None
        for y in range(0, out_height, rows):
            end = min(y + rows, out_height)
            band = hidden_states[..., 2 * y : 2 * end, :]
            frames = band.transpose(1, 2).reshape(batch_size * num_frames, channels, 2 * (end - y), width)
            pooled = self.unshuffle(frames).view(batch_size, num_frames, channels * 2, 2, end - y, width // 2)
            pooled = pooled.mean(dim=3).transpose(1, 2)
            # Start the strided kernel on the same even row as the full convolution.
            lo = max(0, 2 * y - 2)
            value = self.spatial_conv(hidden_states[..., lo : 2 * end, :])[..., y - lo // 2 :, :].add_(pooled)
            if rows == out_height:
                spatial = value
            else:
                if spatial is None:
                    spatial = value.new_empty((batch_size, channels * 2, num_frames, out_height, width // 2))
                spatial[..., y:end, :].copy_(value)
        hidden_states = spatial

        if not self.compress_time:
            return self.linear(hidden_states)

        # Temporal: average pairs of frames (the first segment keeps its first frame), add the causal convolutions.
        batch_size, channels, num_frames, height, width = hidden_states.shape
        sequence = hidden_states.permute(0, 3, 4, 1, 2).reshape(-1, channels, num_frames)
        if cache["temporal_conv"][0]["padding"] is None:
            first, rest = sequence[..., :1], sequence[..., 1:]
            pooled = torch.cat([first, F.avg_pool1d(rest, kernel_size=2, stride=2)], dim=-1) if rest.size(-1) else first
        else:
            pooled = F.avg_pool1d(sequence, kernel_size=2, stride=2)
        pooled = pooled.reshape(batch_size, height, width, channels, -1).permute(0, 3, 4, 1, 2)

        conv_out = self.temporal_conv[0](hidden_states, cache["temporal_conv"][0])
        conv_out = self.temporal_conv[1](conv_out, cache["temporal_conv"][1])
        return self.linear(conv_out + pooled)


class Kandinsky6SRUpsample(nn.Module):
    """Spatial 2x nearest upsample with a convolutional residual, preceded by an optional causal temporal 2x.

    See `Kandinsky6SRDownsample` for the downsampling counterpart.
    """

    def __init__(self, channels: int, compress_time: bool) -> None:
        super().__init__()
        self.compress_time = compress_time
        self.spatial_conv = Kandinsky6SRSafeConv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        if compress_time:
            self.temporal_conv = Kandinsky6SRCausalConv3d(channels, channels, kernel_size=(3, 1, 1))
        self.linear = Kandinsky6SRSafeConv3d(channels, channels, kernel_size=1)

    def make_cache(self) -> dict:
        return {"temporal_conv": self.temporal_conv.make_cache()} if self.compress_time else {}

    def forward(self, hidden_states: torch.Tensor, cache: dict) -> torch.Tensor:
        if self.compress_time:
            # `T + 1` frames become `2T + 1`: every frame is repeated and the first segment drops the extra copy of
            # its first frame.
            repeated = hidden_states.repeat_interleave(2, dim=2)
            if cache["temporal_conv"]["padding"] is None:
                repeated = repeated[:, :, 1:]
            conv_out = self.temporal_conv(repeated, cache["temporal_conv"])
            hidden_states = conv_out + repeated

        height, width = hidden_states.shape[-2:]
        rows = band_rows(height, 4 * hidden_states.numel() // height * hidden_states.element_size(), halo=1)
        output = None
        for y in range(0, height, rows):
            end = min(y + rows, height)
            lo, hi = max(0, y - 1), min(height, end + 1)
            band = F.interpolate(hidden_states[..., lo:hi, :], scale_factor=(1, 2, 2), mode="nearest")
            first = 2 * (y - lo)
            center = slice(first, first + 2 * (end - y))
            value = self.linear(self.spatial_conv(band)[..., center, :].add_(band[..., center, :]))
            if rows == height:
                return value
            if output is None:
                output = value.new_empty((*value.shape[:-2], 2 * height, 2 * width))
            output[..., 2 * y : 2 * end, :].copy_(value)
        return output


class Kandinsky6SREncoder3D(nn.Module):
    """Causal encoder: `conv_in`, downsampling resnet levels, a resnet bottleneck, then `norm_out`/`conv_out`.

    Each submodule mutates the matching key of the `cache` dict it is given in place. Because the caller
    (`Kandinsky6SRVAE.encode`) passes the same `cache` dict to every segment, that in-place mutation is what carries
    the padding state from one segment to the next.
    """

    def __init__(
        self,
        in_channels: int,
        latent_channels: int,
        block_out_channels: tuple[int, ...],
        layers_per_block: int,
        temporal_compression_ratio: int,
        temporal_compression_start_level: int,
    ) -> None:
        super().__init__()
        num_levels = len(block_out_channels)
        temporal_compression_end_level = int(math.log2(temporal_compression_ratio)) + temporal_compression_start_level

        self.conv_in = Kandinsky6SRCausalConv3d(in_channels, block_out_channels[0], kernel_size=3)
        self.down = nn.ModuleList()
        for level in range(num_levels):
            # Every downsample doubles the channel count, so the next level starts at twice the previous width.
            block_in = block_out_channels[0] if level == 0 else 2 * block_out_channels[level - 1]
            block_out = block_out_channels[level]
            blocks = nn.ModuleList()
            for _ in range(layers_per_block):
                blocks.append(Kandinsky6SRResnetBlock3D(block_in, block_out))
                block_in = block_out
            down = nn.Module()
            down.block = blocks
            if level != num_levels - 1:
                compress_time = temporal_compression_start_level <= level < temporal_compression_end_level
                down.downsample = Kandinsky6SRDownsample(block_in, compress_time=compress_time)
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = Kandinsky6SRResnetBlock3D(block_in, block_in)
        self.mid.block_2 = Kandinsky6SRResnetBlock3D(block_in, block_in)
        self.norm_out = Kandinsky6VAERMSNorm(block_in)
        self.conv_out = Kandinsky6SRCausalConv3d(block_in, 2 * latent_channels, kernel_size=3)

    def make_cache(self) -> dict:
        return {
            "conv_in": self.conv_in.make_cache(),
            "down": [
                {
                    "block": [block.make_cache() for block in down.block],
                    "downsample": down.downsample.make_cache() if hasattr(down, "downsample") else {},
                }
                for down in self.down
            ],
            "mid_1": self.mid.block_1.make_cache(),
            "mid_2": self.mid.block_2.make_cache(),
            "conv_out": self.conv_out.make_cache(),
        }

    def forward(self, hidden_states: torch.Tensor, cache: dict) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states, cache["conv_in"])
        for down, level_cache in zip(self.down, cache["down"]):
            for i, block in enumerate(down.block):
                hidden_states = block(hidden_states, level_cache["block"][i])
            if hasattr(down, "downsample"):
                hidden_states = down.downsample(hidden_states, level_cache["downsample"])

        hidden_states = self.mid.block_1(hidden_states, cache["mid_1"])
        hidden_states = self.mid.block_2(hidden_states, cache["mid_2"])

        hidden_states = F.silu(self.norm_out(hidden_states))
        hidden_states = self.conv_out(hidden_states, cache["conv_out"])
        return hidden_states


class Kandinsky6SRDecoder3D(nn.Module):
    """Causal decoder: `conv_in`, a `zq`-conditioned resnet bottleneck, upsampling resnet levels, then
    `norm_out`/`conv_out`.

    Like `Kandinsky6SREncoder3D`, each submodule mutates the matching key of the `cache` dict it is given in place,
    which is what carries the padding state across the segments `Kandinsky6SRVAE.decode` passes it.
    """

    def __init__(
        self,
        out_channels: int,
        latent_channels: int,
        block_out_channels: tuple[int, ...],
        layers_per_block: int,
        temporal_compression_ratio: int,
        temporal_compression_start_level: int,
    ) -> None:
        super().__init__()
        num_levels = len(block_out_channels)
        temporal_compression_end_level = int(math.log2(temporal_compression_ratio)) + temporal_compression_start_level

        block_in = block_out_channels[-1]
        self.conv_in = Kandinsky6SRCausalConv3d(latent_channels, block_in, kernel_size=3)
        self.mid = nn.Module()
        self.mid.block_1 = Kandinsky6SRResnetBlock3D(block_in, block_in, zq_channels=latent_channels)
        self.mid.block_2 = Kandinsky6SRResnetBlock3D(block_in, block_in, zq_channels=latent_channels)

        self.up = nn.ModuleList()
        for level in reversed(range(num_levels)):
            block_out = block_out_channels[level]
            blocks = nn.ModuleList()
            for _ in range(layers_per_block + 1):
                blocks.append(Kandinsky6SRResnetBlock3D(block_in, block_out, zq_channels=latent_channels))
                block_in = block_out
            up = nn.Module()
            up.block = blocks
            if level != 0:
                compress_time = (
                    num_levels - temporal_compression_start_level > level >= num_levels - temporal_compression_end_level
                )
                up.upsample = Kandinsky6SRUpsample(block_in, compress_time=compress_time)
            self.up.insert(0, up)

        self.norm_out = Kandinsky6SRSpatialNorm3D(block_in, latent_channels)
        self.conv_out = Kandinsky6SRCausalConv3d(block_in, out_channels, kernel_size=3)

    def make_cache(self) -> dict:
        return {
            "conv_in": self.conv_in.make_cache(),
            "mid_1": self.mid.block_1.make_cache(),
            "mid_2": self.mid.block_2.make_cache(),
            "up": [
                {
                    "block": [block.make_cache() for block in up.block],
                    "upsample": up.upsample.make_cache() if hasattr(up, "upsample") else {},
                }
                for up in self.up
            ],
            "norm_out": self.norm_out.make_cache(),
            "conv_out": self.conv_out.make_cache(),
        }

    def spatial_plan(self, shape, box):
        # Keep coordinates at each level so conditioning samples the original latent grid.
        steps = [("same", 1), ("same", 2), ("same", 2)]
        for up in reversed(self.up):
            steps.extend([("same", 2)] * len(up.block))
            if hasattr(up, "upsample"):
                steps.append(("nearest2",))
        steps.extend([("same", 0), ("same", 1)])
        axes = [halo_plan(steps, *bounds, length) for bounds, length in zip(box, shape)]
        (y, y1), (x, x1) = (axis[0] for axis in axes)
        initial = (slice(y, y1), slice(x, x1))
        scale, stages = 1, []
        for step, (dy, ey), (dx, ex) in zip(steps, axes[0][1], axes[1][1]):
            stages.append(((scale, y, x), (slice(dy, ey), slice(dx, ex))))
            factor = 2 if step[0] == "nearest2" else 1
            scale, y, x = scale * factor, y * factor + dy, x * factor + dx
        return initial, stages

    def forward(self, latents, cache, plan=None):
        hidden_states = latents
        if plan is not None:
            initial, stages = plan
            hidden_states = latents[..., initial[0], initial[1]]
            stages = iter(stages)

        def apply(module, x, state, conditioned=False):
            region, crop = next(stages) if plan is not None else (None, None)
            if conditioned:
                if module is self.norm_out:
                    x = module(x, latents, state, region)
                else:
                    x = module(x, state, latents, region)
            else:
                x = module(x, state)
            return x[..., crop[0], crop[1]] if crop else x

        hidden_states = apply(self.conv_in, hidden_states, cache["conv_in"])
        hidden_states = apply(self.mid.block_1, hidden_states, cache["mid_1"], True)
        hidden_states = apply(self.mid.block_2, hidden_states, cache["mid_2"], True)
        for up, level_cache in zip(reversed(self.up), reversed(cache["up"])):
            for block, state in zip(up.block, level_cache["block"]):
                hidden_states = apply(block, hidden_states, state, True)
            if hasattr(up, "upsample"):
                hidden_states = apply(up.upsample, hidden_states, level_cache["upsample"])
        hidden_states = apply(self.norm_out, hidden_states, cache["norm_out"], True)
        return apply(self.conv_out, F.silu(hidden_states, inplace=True), cache["conv_out"])


class VideoKVAE(nn.Module):
    scale = 0.910344004631042

    def __init__(self):
        super().__init__()
        self.encoder = Kandinsky6SREncoder3D(3, 64, (16, 128, 256, 512, 1024), 2, 4, 1)
        self.decoder = Kandinsky6SRDecoder3D(3, 64, (16, 256, 512, 1024, 2048), 2, 4, 1)
