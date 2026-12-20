# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""What each source point carries into the splat.

- payload P_t = conv head(Y_t) with ``payload_ch`` channels (16 for L/B, 8 for S), followed by the
  raw LR RGB (3 channels, not learned; the classical shift-and-add base);
- LR context features (``context_ch`` = 32), splatted to the LR grid only.

Heads run in BF16 under autocast; the splat accumulates in FP32.
"""

from __future__ import annotations

import torch
from torch import nn


class PayloadHead(nn.Module):
    def __init__(self, feat_ch: int = 64, payload_ch: int = 16, context_ch: int = 32):
        super().__init__()
        self.payload_ch, self.context_ch = payload_ch, context_ch
        self.payload = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, 3, padding=1), nn.LeakyReLU(0.1), nn.Conv2d(feat_ch, payload_ch, 1)
        )
        self.context = nn.Conv2d(feat_ch, context_ch, 1) if context_ch else None

    @property
    def channels(self) -> int:
        """Splatted HR payload channels: learned payload + RGB."""
        return self.payload_ch + 3

    def forward(self, feats: torch.Tensor, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``feats [N, C, H, W]``, ``rgb [N, 3, H, W]`` in [0, 1] → payload ``[N, C_p + 3, H, W]``, context."""
        payload = torch.cat([self.payload(feats), rgb.to(feats.dtype)], dim=1)
        return payload, (self.context(feats) if self.context is not None else None)
