# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Motion head: trajectory and visibility parameters per source frame and direction.

Inputs of the forward direction of frame t (``direction_inputs``):
- Y_t and Y_{t+1} aligned to t along f_t (bilinear, border padding);
- f_t, the opposite flow f_t^b and the next flow f_{t+1} read at the landing point u + f_t(u)
  (acceleration cue);
- the fb-consistency error of f_t and its local variance.
Missing neighbours at clip ends are zero. The backward direction is the forward direction of
the time-reversed clip (``backward_inputs``), so one network serves both.

Outputs (FP32): residual spline coefficients ``[N, 2, H, W, K]`` (LR px), visibility logit
coefficients ``[N, H, W, K_v]`` and importance ``z [N, H, W]``. Both output convs are
zero-initialised: at the start the trajectory is the flow base (linear / QVI) and the weights
are uniform up to the consistency term.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from postprocessing.obssplat.core.models.flow.consistency import fb_error, local_variance
from postprocessing.obssplat.core.models.motion.trajectory import pixel_grid, sample


@dataclass
class MotionInputs:
    feat: torch.Tensor  # [N, C, H, W]
    aligned: torch.Tensor  # [N, C, H, W]
    flow: torch.Tensor  # [N, 2, H, W] towards the next frame of this direction
    flow_other: torch.Tensor  # [N, 2, H, W] towards the previous frame of this direction
    flow_next: torch.Tensor  # [N, 2, H, W] the next frame's flow at the landing point
    err: torch.Tensor  # [N, 1, H, W]
    var: torch.Tensor  # [N, 1, H, W]


def direction_inputs(feats: torch.Tensor, fwd: torch.Tensor, bwd: torch.Tensor) -> MotionInputs:
    """Forward-direction inputs for every frame of ``feats [B, T, C, H, W]``.

    ``fwd[:, i]``: i → i+1 on i; ``bwd[:, i]``: i+1 → i on i+1 (``ClipFlows``); flows FP32.
    """
    b, t, _, h, w = feats.shape
    with torch.autocast(feats.device.type, enabled=False):
        fwd, bwd = fwd.float(), bwd.float()
        zero = fwd.new_zeros(b, 1, 2, h, w)
        flow = torch.cat([fwd, zero], 1).flatten(0, 1)  # f_t (zero for the last frame)
        flow_other = torch.cat([zero, bwd], 1).flatten(0, 1)  # f_t^b (zero for the first frame)
        next_flow = torch.cat([fwd[:, 1:], zero, zero], 1).flatten(0, 1)  # f_{t+1}
        next_back = torch.cat([bwd, zero], 1).flatten(0, 1)  # f_{t+1}^b, on frame t+1
        landing = pixel_grid(b * t, h, w, flow.dtype, flow.device) + flow
        flow_next = sample(next_flow, landing)
        err = fb_error(flow, next_back)
        var = local_variance(flow)
        next_feat = torch.cat([feats[:, 1:], feats[:, -1:]], 1).flatten(0, 1)
        aligned = sample(next_feat.float(), landing).to(feats.dtype)
    return MotionInputs(feats.flatten(0, 1), aligned, flow, flow_other, flow_next, err, var)


def backward_inputs(feats: torch.Tensor, fwd: torch.Tensor, bwd: torch.Tensor) -> MotionInputs:
    """Backward-direction inputs (towards t − 1) for every frame, in the original frame order."""
    b, t = feats.shape[:2]
    rev = direction_inputs(feats.flip(1), bwd.flip(1), fwd.flip(1))

    def unflip(x):
        return x.unflatten(0, (b, t)).flip(1).flatten(0, 1)

    return MotionInputs(*(unflip(getattr(rev, f)) for f in MotionInputs.__dataclass_fields__))


class MotionHead(nn.Module):
    # CPU inference only: transformed weights of the hidden 3x3 convolutions.

    def __init__(
        self,
        feat_ch: int = 64,
        width: int = 64,
        depth: int = 4,
        num_knots: int = 16,
        vis_knots: int = 4,
        flow_scale: float = 1 / 16,
    ):
        super().__init__()
        self.num_knots, self.vis_knots, self.flow_scale = num_knots, vis_knots, flow_scale
        layers: list[nn.Module] = [nn.Conv2d(2 * feat_ch + 8, width, 3, padding=1), nn.LeakyReLU(0.1)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.1)]
        self.trunk = nn.Sequential(*layers)
        self.coeff = nn.Conv2d(width, 2 * num_knots, 3, padding=1)
        self.vis = nn.Conv2d(width, vis_knots + 1, 3, padding=1)
        for conv in (self.coeff, self.vis):
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(self, inp: MotionInputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = inp.feat.dtype
        flows = [f * self.flow_scale for f in (inp.flow, inp.flow_other, inp.flow_next)]
        stats = [torch.log1p(inp.err), torch.log1p(inp.var)]
        parts = [inp.feat, inp.aligned.to(dtype), *(t.to(dtype) for t in flows + stats)]
        return self.from_packed(torch.cat(parts, dim=1))

    def from_packed(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._heads(self.trunk(x))

    def _heads(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n, _, height, width = h.shape
        coeffs = self.coeff(h).float().view(n, 2, self.num_knots, height, width).permute(0, 1, 3, 4, 2)
        vis = self.vis(h).float()
        return coeffs, vis[:, : self.vis_knots].permute(0, 2, 3, 1), vis[:, self.vis_knots]
