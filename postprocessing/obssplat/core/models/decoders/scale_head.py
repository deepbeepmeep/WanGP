# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Learned continuous scale head for s > 4.

The core grid is ×4. For an output scale s > 4 the ×4 frame is resized bicubically to s and a
light local-implicit head (LIIF-style) adds a residual: each output pixel takes the decoder
feature of its nearest LR token (after a 1×1 projection), its offset from that token's centre
(in LR px, ∈ [−½, ½]²) and the cell size 1/s, through a small MLP. The last layer starts at zero,
so the head starts as the bicubic resize. Continuous in s: trained at ×8, usable at ×6 or ×12.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

class ScaleHead(nn.Module):
    def __init__(self, feat_ch: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Conv2d(feat_ch, hidden, 1)
        self.pos = nn.Linear(3, hidden)  # (δx, δy, cell)
        self.mlp = nn.Sequential(nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, features: torch.Tensor, core: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """``features [N, C, H, W]`` (LR token grid), ``core [N, 3, 4H, 4W]`` (the ×4 frame, FP32),
        ``size`` = (sH, sW) → ``[N, 3, sH, sW]`` FP32."""
        h, w = features.shape[-2:]
        out_h, out_w = size
        up = F.interpolate(core.float(), size=size, mode="bicubic", align_corners=False)
        from postprocessing.obssplat.core.utils.triton_compat import gluon_supported, triton_enabled

        fast = (
            not torch.is_grad_enabled()
            and features.is_cuda
            and triton_enabled()
            and features.dtype == core.dtype == torch.float32
            and not torch.is_autocast_enabled("cuda")
            and self.proj.out_channels == 64
            and self.proj.weight.dtype == torch.float32
            and features.shape[0] > 0
        )
        if fast:
            f = F.linear(features.permute(0, 2, 3, 1), self.proj.weight[:, :, 0, 0], self.proj.bias).permute(
                0, 3, 1, 2
            )
            params = (
                self.pos.weight,
                self.pos.bias,
                self.mlp[1].weight,
                self.mlp[1].bias,
                self.mlp[3].weight,
                self.mlp[3].bias,
            )
            if (
                size == (8 * h, 8 * w)
                and max(h, w) <= 8192
                and gluon_supported()
                and torch.cuda.get_device_capability(f.device) in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0))
            ):
                try:
                    from postprocessing.obssplat.core.models.decoders.affine_scale import affine_scale8
                except (ImportError, AttributeError):  # Triton versions without Gluon
                    pass
                else:
                    return affine_scale8(f, up, *params)
        # continuous LR coordinate of each output pixel centre (pixel-centre convention)
        ys = (torch.arange(out_h, device=core.device, dtype=torch.float32) + 0.5) * h / out_h - 0.5
        xs = (torch.arange(out_w, device=core.device, dtype=torch.float32) + 0.5) * w / out_w - 0.5
        if fast:
            from postprocessing.obssplat.core.models.decoders.implicit_scale import implicit_scale

            return implicit_scale(f, up, ys, xs, *params)
        iy, ix = ys.round().clamp(0, h - 1), xs.round().clamp(0, w - 1)
        dy, dx = ys - iy, xs - ix
        if not torch.is_grad_enabled() and features.is_cuda and features.shape[0] * out_h * out_w > 131072:
            # Row-chunked Pure PyTorch CUDA evaluation: keeps [N, 64, sH, sW] MLP scratch under ~64 MiB
            # instead of spiking to multiple GiB on x6/x8 outputs without Triton.
            f = self.proj(features)  # [N, hidden, H, W]
            n = features.shape[0]
            hidden_dim = f.shape[1]
            iy_l, ix_l = iy.long(), ix.long()
            out = up.clone()
            max_strip_px = max(out_w, (64 << 20) // max(hidden_dim * 4 * 2, 1))
            row_chunk = max(16, min(out_h, max_strip_px // max(out_w, 1)))
            cell_val = h / out_h
            for b_idx in range(n):
                fb = f[b_idx : b_idx + 1]
                for y0 in range(0, out_h, row_chunk):
                    y1 = min(out_h, y0 + row_chunk)
                    rows = y1 - y0
                    cell = torch.full((rows, out_w), cell_val, device=core.device, dtype=torch.float32)
                    rel = torch.stack(
                        [dx[None, :].expand(rows, -1), dy[y0:y1, None].expand(-1, out_w), cell], dim=-1
                    )
                    fs = fb[:, :, iy_l[y0:y1]][:, :, :, ix_l]
                    hid = fs.permute(0, 2, 3, 1) + self.pos(rel.to(fb.dtype))
                    out[b_idx : b_idx + 1, :, y0:y1, :] += self.mlp(hid).permute(0, 3, 1, 2).float()
            return out
        cell = torch.full((out_h, out_w), h / out_h, device=core.device)
        rel = torch.stack([dx[None, :].expand(out_h, -1), dy[:, None].expand(-1, out_w), cell], dim=-1)
        f = self.proj(features)  # [N, hidden, H, W]
        f = f[:, :, iy.long()][:, :, :, ix.long()]  # nearest token per output pixel [N, hidden, sH, sW]
        hidden = f.permute(0, 2, 3, 1) + self.pos(rel.to(f.dtype))
        return up + self.mlp(hidden).permute(0, 3, 1, 2).float()
