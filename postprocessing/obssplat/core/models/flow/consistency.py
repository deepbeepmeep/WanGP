# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Flow reliability maps.

- Forward–backward consistency error ``e_t(u) = |f_t(u) + f^b_{t+1}(u + f_t(u))|`` (LR px): zero
  where the two flows agree, large at occlusions and flow errors.
- Local flow variance: per-pixel variance of the flow in a k × k window, summed over x and y.

Both feed the motion head and the consistency weight ``c`` of the visibility; FP32.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from postprocessing.obssplat.core.models.motion.trajectory import pixel_grid, sample


def fb_error(flow: torch.Tensor, flow_back: torch.Tensor) -> torch.Tensor:
    """``[B, 1, H, W]``: |flow(u) + flow_back(u + flow(u))|, flow_back sampled with border padding.

    ``flow`` goes from frame a to b and is defined on a; ``flow_back`` goes from b to a, on b.
    """
    with torch.autocast(flow.device.type, enabled=False):
        flow, flow_back = flow.float(), flow_back.float()
        batch, _, height, width = flow.shape
        landing = pixel_grid(batch, height, width, flow.dtype, flow.device) + flow
        d = flow + sample(flow_back, landing)
        # |d| over (x, y), written out: the generic norm reduction over a 2-long dim is very slow on the CPU
        return (d[:, 0:1] * d[:, 0:1] + d[:, 1:2] * d[:, 1:2]).sqrt()


def local_variance(flow: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """``[B, 1, H, W]``: Σ over (x, y) of the flow variance in a ``kernel × kernel`` window."""
    with torch.autocast(flow.device.type, enabled=False):
        flow = flow.float()
        pad = kernel // 2
        padded = F.pad(flow, (pad, pad, pad, pad), mode="replicate")
        mean = F.avg_pool2d(padded, kernel, stride=1)
        mean_sq = F.avg_pool2d(padded**2, kernel, stride=1)
        return (mean_sq - mean**2).clamp(min=0).sum(1, keepdim=True)
