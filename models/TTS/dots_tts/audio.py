# Adapted from studio-dots-ai/dots.tts, dots.tts Team, Apache-2.0 (see LICENSE).
# BigVGAN, Copyright (c) 2022 NVIDIA CORPORATION. MIT license (see NOTICE).
# Alias-free filters adapted from junjun3518/alias-free-torch (Apache-2.0).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Inference-only 48 kHz AudioVAE and CAM++ conditioning."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.compliance import kaldi
from torchaudio.functional import resample

from models.TTS.index_tts2.s2mel.modules.campplus.DTDNN import CAMPPlus
from shared.kernels import vae_ops
from shared.utils.phase_progress import PhaseProgress

RATE = 48000
HOP = 1920
PATCH = HOP * 4


class Speaker(CAMPPlus):
    def __init__(self):
        super().__init__(embedding_size=512, memory_efficient=False)

    def forward(self, audio, check):
        # One unpadded example. Reproduce the released length-aware stats pool, including its variance floor.
        mono = resample(audio.float(), RATE, 16000)
        features = kaldi.fbank(mono, num_mel_bins=80, sample_frequency=16000, dither=0.)
        x = self.head((features - features.mean(0)).T[None].to(self.head.conv1.weight.dtype))
        for name, layer in self.xvector.named_children():
            check()
            if name == "stats":
                var, mean = torch.var_mean(x.float(), dim=-1)
                x = torch.cat((mean, var.clamp_min_(.01).sqrt_()), dim=-1).to(x.dtype)
            else:
                x = layer(x)
        return x


class CausalConv(nn.Conv1d):
    def forward(self, x):
        return super().forward(F.pad(x, ((self.kernel_size[0] - 1) * self.dilation[0], 0)))


class Projection(nn.Module):
    def __init__(self, cin, cout, kernel, stride=1, lookahead=False):
        super().__init__()
        self.layer = (nn.Conv1d(cin, cout, kernel, padding=kernel // 2) if lookahead
                      else CausalConv(cin, cout, kernel, stride))

    def forward(self, x):
        return self.layer(x)


class ResidualStack(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.LeakyReLU(), nn.ConstantPad1d((2 * d, 0), 0), nn.Conv1d(width, width, 3, dilation=d),
                          nn.LeakyReLU(), nn.ConstantPad1d((2, 0), 0), nn.Conv1d(width, width, 3))
            for d in (1, 2, 4, 8, 16, 32)
        )

    def forward(self, x, check):
        for layer in self.layers:
            check()
            x = x + layer(x)
        return x


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(512, 512, num_layers=4, batch_first=True)

    def forward(self, x):
        return x + self.lstm(x)[0]


def recurrent_projection():
    return nn.Sequential(nn.Linear(128, 512), Recurrent(), nn.Linear(512, 128))


class SnakeBeta(nn.Module):
    """Causal filters, including independently learned filters in the very last stage."""
    def __init__(self, channels, learned=False):
        super().__init__()
        self.act = nn.Module()
        self.act.alpha = nn.Parameter(torch.empty(channels))
        self.act.beta = nn.Parameter(torch.empty(channels))
        self.upsample = nn.Module()
        self.downsample = nn.Module()
        self.downsample.lowpass = nn.Module()
        for module in (self.upsample, self.downsample.lowpass):
            module.filter = nn.Parameter(torch.empty(channels if learned else 1, 1, 12))

    def forward(self, x):
        c = x.size(1)
        up = self.upsample.filter.expand(c, -1, -1)
        down = self.downsample.lowpass.filter.expand(c, -1, -1)
        x = F.conv_transpose1d(x, up, stride=2, groups=c)[..., :-10].mul_(2)
        x = vae_ops.snake_(x, self.act.alpha, self.act.beta)
        return F.conv1d(F.pad(x, (11, 0), mode="replicate"), down, stride=2, groups=c)


class AMPBlock(nn.Module):
    def __init__(self, channels, kernel):
        super().__init__()
        self.convs1 = nn.ModuleList(CausalConv(channels, channels, kernel, dilation=d) for d in (1, 3, 5))
        self.convs2 = nn.ModuleList(CausalConv(channels, channels, kernel) for _ in range(3))
        self.activations = nn.ModuleList(SnakeBeta(channels) for _ in range(6))

    def forward(self, x, check):
        for i, (first, second) in enumerate(zip(self.convs1, self.convs2)):
            check()
            h = first(self.activations[2 * i](x))
            x = x + second(self.activations[2 * i + 1](h))
        return x


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        channels = 1536
        self.conv_pre = nn.Conv1d(128, channels, 5, padding=2)
        self.ups, self.resblocks = nn.ModuleList(), nn.ModuleList()
        for rate in (10, 6, 4, 2, 2, 2):
            self.ups.append(nn.ModuleList([nn.ConvTranspose1d(channels, channels // 2, rate * 2, stride=rate)]))
            channels //= 2
            self.resblocks.extend(AMPBlock(channels, k) for k in (3, 7, 11))
        self.activation_post = SnakeBeta(channels, learned=True)
        self.conv_post = CausalConv(channels, 1, 7, bias=False)

    def forward(self, x, check):
        x = self.conv_pre(x)
        for i, stage in enumerate(self.ups):
            check()
            up = stage[0]
            x = up(x)[..., :-up.stride[0]]
            total = self.resblocks[3 * i](x, check)
            for j in (1, 2):
                total.add_(self.resblocks[3 * i + j](x, check))
            x = total.div_(3)
        return self.conv_post(self.activation_post(x)).float()


class AudioVAE(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [Projection(1, 12, 3), nn.LeakyReLU(.2)]
        width = 12
        for stride in (2, 2, 2, 4, 6, 10):
            layers.extend((Projection(width, 2 * width, stride * 2, stride), ResidualStack(width * 2), nn.LeakyReLU(.2)))
            width *= 2
        layers.append(Projection(width, 128, 5, lookahead=True))
        self.audio_encoder = nn.Module()
        self.audio_encoder.generator = nn.Sequential(*layers)
        self.enc_mi_layer = recurrent_projection()
        self.pre_proj = nn.Conv1d(128, 256, 1)
        self.post_proj = nn.Conv1d(128, 128, 1)
        self.dec_mi_layer = recurrent_projection()
        self.decoder = Decoder()

    @staticmethod
    def get_VAE_tile_size(vae_config, device_mem_capacity, mixed_precision, output_height=None, output_width=None):
        return {0: 256 if device_mem_capacity >= 12000 else 128, 1: 0, 2: 256, 3: 128}[vae_config]

    def forward(self, x, check, encode=False, tile=0):
        x = x.to(self.pre_proj.weight.dtype)
        if encode:
            for layer in self.audio_encoder.generator:
                check()
                x = layer(x, check) if isinstance(layer, ResidualStack) else layer(x)
            return self.pre_proj(self.enc_mi_layer(x.transpose(1, 2)).transpose(1, 2)).float()
        # The recurrent layer needs the entire prefix. Tile only the finite-context convolutional decoder.
        x = self.dec_mi_layer(self.post_proj(x.transpose(1, 2)).transpose(1, 2)).transpose(1, 2)
        count = x.shape[2]
        tile = int(tile or count)
        chunks = []
        with PhaseProgress(math.ceil(count / tile), title="Decoding Speech") as progress:
            for first in range(0, count, tile):
                begin, end = max(0, first - 40), min(count, first + tile)
                part = self.decoder(x[..., begin:end + 2], check)
                chunks.append(part[0, :, (first - begin) * HOP:(end - begin) * HOP].cpu())
                progress.advance()
        return torch.cat(chunks, -1)
