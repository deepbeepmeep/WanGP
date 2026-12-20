# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Convolutional student for the three new frames in a Vidu S3 Avatar window."""

import torch
from torch import nn
from torch.nn import functional as F


def features(lr, up, prefix, dac):
    # Three new frames (as the batch), a low resolution and a learned estimate, together with the preceding frame.
    a = lr.float()[0].transpose(0, 1)
    x = F.interpolate(a, size=up.shape[-2:], mode="bilinear", align_corners=False)
    high = up.float()[0].transpose(0, 1)
    prev = prefix[0].reshape(1, 48, *x.shape[-2:]).expand(3, -1, -1, -1)
    speech = F.adaptive_avg_pool1d(dac.float()[-25:].T[None], 3)[0].T
    return torch.cat([high[1:], x[1:], x[:-1], prev, speech[:, :, None, None].expand(-1, -1, *x.shape[2:])], dim=1)


class Student(nn.Module):
    def __init__(self, width=128, depth=6):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, 256, 1, 1))
        self.register_buffer("scale", torch.ones(1, 256, 1, 1))
        self.skip = nn.Conv2d(256, 48, 1)
        self.start = nn.Conv2d(256, width, 1)
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.GroupNorm(8, width),
                nn.SiLU(),
                nn.Conv2d(width, width, 3, padding=1),
                nn.GroupNorm(8, width),
                nn.SiLU(),
                nn.Conv2d(width, width, 3, padding=1),
            )
            for _ in range(depth)
        )
        self.end = nn.Conv2d(width, 48, 1)

    def forward(self, x, interrupted=None):
        z = ((x - self.center) * self.scale).clamp(-8, 8)
        y = self.start(z)
        for block in self.layers:
            y = y + block(y)
            if interrupted is not None and interrupted():
                return None
        return self.skip(z) + self.end(y)


class AvatarLightRefiner(nn.Module):
    """The released FP32 latent upscaler followed by the distilled BF16 refinement network."""

    _lock_dtype = torch.float32

    def __init__(self, config):
        super().__init__()
        from .editing_refiner import LatentUpscaler

        self.upscaler = LatentUpscaler(config["video_channels"], config["upscaler_channels"], config["upscaler_blocks"]).float()
        for module in self.upscaler.modules():
            module._lock_dtype = torch.float32
        self.student = Student().bfloat16()
        self._interrupt_check = None

    def forward(self, window, reference, audio, timing=None):
        if timing is not None:
            timing.mark("refinerLoad")
        with torch.autocast(window.device.type, enabled=False):
            upscaled = self.upscaler(window.float())
            if self._interrupt_check is not None and self._interrupt_check():
                return None
            x = features(window, upscaled, reference, audio)
            y = self.student(x.bfloat16().contiguous(memory_format=torch.channels_last), self._interrupt_check)
            if y is None:
                return None
            return y.transpose(0, 1).unsqueeze(0).float()
