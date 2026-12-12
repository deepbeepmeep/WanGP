# Adapted from ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash, Apache-2.0, see LICENSE-APACHE-2.0.txt).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Spectral decoder adapted from EAR_VAE2 (Apache-2.0, see NOTICE)."""
import torch
from torch import nn
from torch.nn import functional as F
from shared.utils.phase_progress import GenerationAborted

SAMPLES = 1920


def tiles(length, size):
    last = max(0, length - size)
    overlap = size // 4
    first = 0
    for start in [*range(0, last, size - overlap), last]:
        end = min(start + size, length)
        stop = end if start == last else end - overlap // 2
        yield start, end, first - start, stop - start
        first = stop


class FoldedSnake(nn.Module):
    """Stored inverse beta and frequency-wise factors require the folded arithmetic."""
    def __init__(self, width):
        super().__init__()
        self.register_buffer("alpha", torch.empty(width, dtype=torch.bfloat16))
        self.register_buffer("inverse_beta", torch.empty(width, dtype=torch.bfloat16))

    def forward(self, x):
        shape = (1, -1, 1) if x.ndim == 3 else (1, 1, 1, -1)
        wave = x * self.alpha.view(shape)
        return wave.sin_().square_().mul_(self.inverse_beta.view(shape)).add_(x)


class Bottleneck(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = FoldedSnake(128)
        self.conv1 = nn.Conv1d(128, 8192, 1)
        self.act2 = FoldedSnake(8192)
        self.conv2 = nn.Conv1d(8192, 8192, 1)
        self.shortcut = nn.Conv1d(128, 8192, 1)

    def forward(self, x):
        return self.conv2(self.act2(self.conv1(self.act(x)))) + self.shortcut(x)


class DecoderBlock(nn.Module):
    def __init__(self, inputs, outputs, bins, stride):
        super().__init__()
        self.act = FoldedSnake(bins)
        self.stride = stride
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        kernel = tuple(max(3, 2 * s) for s in stride)
        padding = tuple((k - s) // 2 for k, s in zip(kernel, stride))
        self.transposed_conv = nn.ConvTranspose2d(outputs, outputs, kernel, stride=stride, padding=padding)
        self.projection = nn.Conv2d(inputs, outputs, 1)

    def forward(self, x):
        residual = self.projection(x)
        if self.stride != (1, 1):
            residual = F.interpolate(residual, scale_factor=self.stride, mode="nearest")
        return self.transposed_conv(self.act(self.conv1(self.act(x)))).add_(residual)


class Decoder(nn.Module):
    _convertWeightsFloatTo = None

    def __init__(self):
        super().__init__()
        self.bottleneck_block = Bottleneck()
        self.pre_split_block = DecoderBlock(1024, 2048, 8, (1, 1))
        self.decoder_stream = nn.ModuleList([
            DecoderBlock(1024, 1024, 8, (2, 2)),
            DecoderBlock(1024, 512, 16, (2, 2)),
            DecoderBlock(512, 512, 32, (1, 2)),
            DecoderBlock(512, 512, 64, (1, 2)),
            DecoderBlock(512, 256, 128, (1, 4)),
            DecoderBlock(256, 256, 512, (1, 2)),
            DecoderBlock(256, 128, 1024, (1, 2)),
        ])
        self.output_conv = nn.Conv2d(128, 2, 7, padding=3)

    def forward(self, latent, abort):
        features = latent.T.unsqueeze(0).to(self.bottleneck_block.act.alpha.dtype)
        z = self.bottleneck_block(features).reshape(1, 1024, 8, -1).transpose(2, 3)
        if abort():
            raise GenerationAborted
        stereo = self.pre_split_block(z)
        window = torch.hann_window(4096, device=z.device, dtype=torch.float32)
        length = len(latent) * SAMPLES
        channels = []
        for x in stereo.chunk(2, dim=1):
            for block in self.decoder_stream:
                if abort():
                    raise GenerationAborted
                x = block(x)
            if abort():
                raise GenerationAborted
            real, imag = self.output_conv(x).float().unbind(1)
            spectrum = F.pad(torch.complex(real, imag).transpose(1, 2), (0, 0, 0, 1))
            pcm = torch.istft(spectrum, 4096, hop_length=480, window=window, center=True, length=length + 240)
            channels.append(pcm[:, :length])
        return torch.cat(channels, 0)
