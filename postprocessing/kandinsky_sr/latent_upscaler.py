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

"""Latent upscalers used by the Kandinsky 6 video super-resolution pipeline."""

# Adapted from huggingface/diffusers v0.42.0. WanGP inference and checkpoint layout.
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional
from shared.utils.media_control import inference_checkpoint


class Kandinsky6SRLatentUpscalerConv3d(nn.Conv3d):
    """`Conv3d` that replicates the edge frame along time and zero-pads height and width, matching the K-VAE
    latents this model operates on: repeating the boundary frame avoids a zero "hole" next to frame 0, which already
    encodes a single pixel frame while every later latent frame aggregates several.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__(in_channels, out_channels, kernel_size, padding=(0, kernel_size // 2, kernel_size // 2))
        self.temporal_pad = kernel_size // 2

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = functional.pad(
            hidden_states, (0, 0, 0, 0, self.temporal_pad, self.temporal_pad), mode="replicate"
        )
        return super().forward(hidden_states)


class Kandinsky6SRLatentUpscalerRMSNorm(nn.Module):
    """Channel-first RMS normalization with a learnable gain, computed in float32."""

    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.scale = num_channels**0.5
        self.gamma = nn.Parameter(torch.ones(num_channels, 1, 1, 1))

    def forward(self, hidden_states: Tensor) -> Tensor:
        normalized = functional.normalize(hidden_states.float(), dim=1).to(hidden_states.dtype)
        return normalized * self.scale * self.gamma


class Kandinsky6SRLatentUpscalerModulatedNorm(nn.Module):
    """RMS norm followed by a FiLM modulation computed from the input latent `zq`, nearest-upsampled to the feature
    grid so the same conditioning serves every resolution of the cascade."""

    def __init__(self, num_channels: int, zq_channels: int) -> None:
        super().__init__()
        self.norm = Kandinsky6SRLatentUpscalerRMSNorm(num_channels)
        self.conv_y = nn.Conv3d(zq_channels, num_channels, kernel_size=1)
        self.conv_b = nn.Conv3d(zq_channels, num_channels, kernel_size=1)

    def forward(self, hidden_states: Tensor, zq: Tensor) -> Tensor:
        if zq.shape[2:] != hidden_states.shape[2:]:
            zq = functional.interpolate(zq, size=hidden_states.shape[2:], mode="nearest")
        return self.norm(hidden_states) * self.conv_y(zq) + self.conv_b(zq)


class Kandinsky6SRLatentUpscalerResidualBlock(nn.Module):
    """Pre-activation residual block: `norm -> SiLU -> conv3x3x3 -> norm -> SiLU -> conv3x3x3`, with a 1x1 shortcut
    when the width changes."""

    def __init__(self, in_channels: int, out_channels: int, zq_channels: int) -> None:
        super().__init__()
        self.norm1 = Kandinsky6SRLatentUpscalerModulatedNorm(in_channels, zq_channels)
        self.conv1 = Kandinsky6SRLatentUpscalerConv3d(in_channels, out_channels, kernel_size=3)
        self.norm2 = Kandinsky6SRLatentUpscalerModulatedNorm(out_channels, zq_channels)
        self.conv2 = Kandinsky6SRLatentUpscalerConv3d(out_channels, out_channels, kernel_size=3)
        self.shortcut = (
            nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, hidden_states: Tensor, zq: Tensor) -> Tensor:
        inference_checkpoint()
        residual = self.conv1(functional.silu(self.norm1(hidden_states, zq)))
        residual = self.conv2(functional.silu(self.norm2(residual, zq)))
        return self.shortcut(hidden_states) + residual


class Kandinsky6SRLatentUpscalerUpsample(nn.Module):
    """Spatial 2x: nearest upsample plus a per-frame convolutional residual, mixed by a pointwise convolution."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial_conv = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.linear = nn.Conv3d(channels, channels, kernel_size=1)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = functional.interpolate(hidden_states, scale_factor=(1, 2, 2), mode="nearest")
        return self.linear(hidden_states + self.spatial_conv(hidden_states))


class Kandinsky6SRLatentUpscalerOutputHead(nn.Module):
    """`modulated norm -> SiLU -> conv3x3x3` projection back to the latent channels, threading `zq` into the norm."""

    def __init__(self, in_channels: int, out_channels: int, zq_channels: int) -> None:
        super().__init__()
        self.norm = Kandinsky6SRLatentUpscalerModulatedNorm(in_channels, zq_channels)
        self.activation = nn.SiLU()
        self.conv = Kandinsky6SRLatentUpscalerConv3d(in_channels, out_channels, kernel_size=3)

    def forward(self, hidden_states: Tensor, zq: Tensor) -> Tensor:
        return self.conv(self.activation(self.norm(hidden_states, zq)))


class Kandinsky6SRLatentUpscalerX2Branch(nn.Module):
    """The x2 upscaler tail: adapter blocks and a finisher on the input grid, then one 2x stage."""

    def __init__(
        self,
        in_channels: int,
        stage_channels: tuple[int, int, int],
        num_adapter_blocks: int,
        num_mid_blocks: int,
        num_post_blocks: int,
    ) -> None:
        super().__init__()
        width_1, width_2, width_3 = stage_channels
        self.adapter = nn.ModuleList(
            [Kandinsky6SRLatentUpscalerResidualBlock(width_1, width_1, in_channels) for _ in range(num_adapter_blocks)]
        )
        self.finisher = nn.Module()
        self.finisher.spatial_conv = nn.Conv3d(width_1, width_1, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.finisher.linear = nn.Conv3d(width_1, width_1, kernel_size=1)
        mid_widths = [width_1] + [width_2] * num_mid_blocks
        self.mid_blocks = nn.ModuleList(
            [
                Kandinsky6SRLatentUpscalerResidualBlock(mid_widths[index], mid_widths[index + 1], in_channels)
                for index in range(num_mid_blocks)
            ]
        )
        self.upsample = Kandinsky6SRLatentUpscalerUpsample(width_2)
        post_widths = [width_2] + [width_3] * num_post_blocks
        self.blocks = nn.ModuleList(
            [
                Kandinsky6SRLatentUpscalerResidualBlock(post_widths[index], post_widths[index + 1], in_channels)
                for index in range(num_post_blocks)
            ]
        )
        self.output_proj = Kandinsky6SRLatentUpscalerOutputHead(width_3, in_channels, in_channels)

    def forward(self, hidden_states: Tensor, zq: Tensor) -> Tensor:
        for block in self.adapter:
            hidden_states = block(hidden_states, zq)
        hidden_states = self.finisher.linear(hidden_states + self.finisher.spatial_conv(hidden_states))
        for block in self.mid_blocks:
            hidden_states = block(hidden_states, zq)
        hidden_states = self.upsample(hidden_states)
        for block in self.blocks:
            hidden_states = block(hidden_states, zq)
        return self.output_proj(hidden_states, zq)


class Kandinsky6SRLatentUpscaler(nn.Module):
    """Only the trained branch selected for inference is resident."""

    def __init__(
        self,
        scale: int,
        in_channels: int,
        stage_channels: tuple[int, int, int],
        num_pre_blocks: int,
        num_mid_blocks: int,
        num_post_blocks: int,
        num_x2_adapter_blocks: int,
    ) -> None:
        super().__init__()
        if scale not in (2, 4):
            raise ValueError(f"`scale` must be 2 or 4, got {scale}")
        self.scale = scale
        width_1, width_2, width_3 = stage_channels

        if scale == 2:
            self.mid_input_proj = nn.Sequential(Kandinsky6SRLatentUpscalerConv3d(in_channels, width_1, kernel_size=3))
            self.x2_branch = Kandinsky6SRLatentUpscalerX2Branch(
                in_channels, stage_channels, num_x2_adapter_blocks, num_mid_blocks, num_post_blocks
            )
            return
        self.input_proj = nn.Sequential(Kandinsky6SRLatentUpscalerConv3d(in_channels, width_1, kernel_size=3))
        self.pre_blocks = nn.ModuleList(
            [Kandinsky6SRLatentUpscalerResidualBlock(width_1, width_1, in_channels) for _ in range(num_pre_blocks)]
        )
        self.upsample_1 = Kandinsky6SRLatentUpscalerUpsample(width_1)
        mid_widths = [width_1] + [width_2] * num_mid_blocks
        self.mid_blocks = nn.ModuleList(
            [
                Kandinsky6SRLatentUpscalerResidualBlock(mid_widths[index], mid_widths[index + 1], in_channels)
                for index in range(num_mid_blocks)
            ]
        )
        self.upsample_2 = Kandinsky6SRLatentUpscalerUpsample(width_2)
        post_widths = [width_2] + [width_3] * num_post_blocks
        self.post_blocks = nn.ModuleList(
            [
                Kandinsky6SRLatentUpscalerResidualBlock(post_widths[index], post_widths[index + 1], in_channels)
                for index in range(num_post_blocks)
            ]
        )
        self.output_proj = Kandinsky6SRLatentUpscalerOutputHead(width_3, in_channels, in_channels)

    def forward(self, latents: Tensor) -> Tensor:
        zq = latents
        if self.scale == 2:
            return self.x2_branch(self.mid_input_proj(latents), zq)

        hidden_states = self.input_proj(latents)
        for block in self.pre_blocks:
            hidden_states = block(hidden_states, zq)
        hidden_states = self.upsample_1(hidden_states)
        for block in self.mid_blocks:
            hidden_states = block(hidden_states, zq)
        hidden_states = self.upsample_2(hidden_states)
        for block in self.post_blocks:
            hidden_states = block(hidden_states, zq)
        return self.output_proj(hidden_states, zq)
