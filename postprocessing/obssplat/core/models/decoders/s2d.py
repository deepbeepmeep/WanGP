# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""S2D decoder.

Works on the LR token grid: the fused splat tokens (pixel-unshuffled ×4) go through a 1×1 conv to
``width`` channels and ``blocks`` dense 3×3 residual blocks modulated by τ (FiLM, γ and β from an MLP
of a sinusoidal τ embedding, plus the exposure of the target's keyframes); the head (3×3 conv →
3·s² channels → pixel-shuffle ×s) gives the RGB residual R in FP32. The output frame is base RGB + R.

Initialisation: FiLM is the identity and the head conv is zero, so the decoder starts from the
RGB base. Convolutions run in BF16 under autocast; R is cast to FP32 before the addition.
"""

from __future__ import annotations

from postprocessing.obssplat.core import check_abort

import math

import torch
import torch.nn.functional as F
from torch import nn


def tau_embedding(tau: torch.Tensor, dim: int = 16) -> torch.Tensor:
    """Sinusoidal embedding ``[N, dim]`` of τ ∈ [0, 1]."""
    freqs = torch.exp(
        torch.arange(dim // 2, device=tau.device, dtype=torch.float32) * (math.log(64.0) / (dim // 2))
    )
    angles = tau.float().view(-1, 1) * freqs * math.pi
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class FiLMResBlock(nn.Module):
    def __init__(self, width: int, cond: int):
        super().__init__()
        self.conv1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1)
        self.film = nn.Linear(cond, 2 * width)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        film = self.film(cond)
        from postprocessing.obssplat.core.utils.triton_compat import gluon_supported, triton_enabled

        if (
            not torch.is_grad_enabled()
            and x.is_cuda
            and triton_enabled()
            and x.dtype == film.dtype == torch.bfloat16
            and x.is_contiguous(memory_format=torch.channels_last)
            and self.conv1.weight.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            from postprocessing.obssplat.core.models.decoders.film import film_epilogue_, get_film_ops

            film_conv, _ = get_film_ops()
            if (
                film_conv is not None
                and gluon_supported()
                and x.shape[1] == 192
                and torch.cuda.get_device_capability(x.device) in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0))
            ):
                h = film_conv(x, self.conv1.weight, self.conv1.bias, film, True)
                return film_conv(h, self.conv2.weight, self.conv2.bias, x, False)

            h = F.conv2d(x, self.conv1.weight, padding=1)
            film_epilogue_(h, self.conv1.bias, film, True)
            out = F.conv2d(h, self.conv2.weight, padding=1)
            film_epilogue_(out, self.conv2.bias, x, False)
            return out
        gamma, beta = film.unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = self.conv1(x) * (1 + gamma) + beta
        return x + self.conv2(F.relu(h))


class S2DDecoder(nn.Module):
    def __init__(
        self,
        in_ch: int,
        width: int = 192,
        blocks: int = 6,
        scale: int = 4,
        cond: int = 64,
        exposure_dim: int = 0,
    ):
        super().__init__()
        self.scale = scale
        self.inp = nn.Conv2d(in_ch, width, 1)
        self.tau_mlp = nn.Sequential(nn.Linear(16, cond), nn.SiLU(), nn.Linear(cond, cond))
        # exposure of the target's two keyframes: added to the FiLM condition; zero output
        # layer, so the decoder starts as without it
        self.exposure_mlp = None
        if exposure_dim:
            self.exposure_mlp = nn.Sequential(nn.Linear(exposure_dim, cond), nn.SiLU(), nn.Linear(cond, cond))
            nn.init.zeros_(self.exposure_mlp[2].weight)
            nn.init.zeros_(self.exposure_mlp[2].bias)
        self.blocks = nn.ModuleList(FiLMResBlock(width, cond) for _ in range(blocks))
        self.head = nn.Conv2d(width, 3 * scale * scale, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        tau: torch.Tensor,
        return_features: bool = False,
        exposure: torch.Tensor | None = None,
    ):
        """``tokens [N, in_ch, H, W]``, ``tau [N]`` → RGB residual ``[N, 3, sH, sW]`` (FP32); with
        ``return_features`` also the last feature map ``[N, width, H, W]`` (scale head).
        ``exposure [N, exposure_dim]``: the targets' exposure inputs (with ``exposure_dim``)."""
        return self._decode([self.inp(tokens)], tau, return_features, exposure, tokens.dtype)

    def _decode(
        self,
        x_list: list[torch.Tensor],
        tau: torch.Tensor,
        return_features: bool,
        exposure: torch.Tensor | None,
        cond_dtype: torch.dtype,
        base: torch.Tensor | None = None,
    ):
        """Modulated residual stack after the decoder input projection."""
        x = x_list.pop()
        cond = self.tau_mlp(tau_embedding(tau).to(cond_dtype))
        if self.exposure_mlp is not None:
            if exposure is None:
                raise ValueError("this decoder takes the targets' exposure")
            cond = cond + self.exposure_mlp(exposure.to(cond_dtype))
        from postprocessing.obssplat.core.utils.triton_compat import gluon_supported, triton_enabled

        stack = None
        if (
            not torch.is_grad_enabled()
            and x.is_cuda
            and gluon_supported()
            and x.dtype == cond.dtype == torch.bfloat16
            and x.shape[1] == 192
            and self.blocks
            and self.blocks[0].conv1.weight.dtype == torch.float32
            and x.is_contiguous(memory_format=torch.channels_last)
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and torch.cuda.get_device_capability(x.device) in ((8, 0), (8, 6), (8, 9), (9, 0), (12, 0))
        ):
            from postprocessing.obssplat.core.models.decoders.film import get_film_ops

            _, stack = get_film_ops()
        if stack is None:
            for block in self.blocks:
                x = block(x, cond)
                check_abort()
        else:
            layers = [layer for block in self.blocks for layer in (block.conv1, block.conv2)]
            x = stack(
                x,
                cond,
                [layer.weight for layer in layers],
                [layer.bias for layer in layers],
                [block.film.weight for block in self.blocks],
                [block.film.bias for block in self.blocks],
            )
        if base is not None:
            if (
                stack is not None
                and gluon_supported()
                and self.scale == 4
                and torch.cuda.get_device_capability(x.device) in ((8, 0), (8, 6), (8, 9))
            ):
                try:
                    from postprocessing.obssplat.core.models.decoders.film_ada import rgb_head
                except (ImportError, AttributeError):  # Triton versions without Gluon Ampere MMA
                    pass
                else:
                    rgb = rgb_head(x, self.head.weight, self.head.bias, base)
                    return (rgb, x) if return_features else rgb
            if triton_enabled():
                from postprocessing.obssplat.core.models.decoders.rgb_output import finish_rgb

                head = F.conv2d(x, self.head.weight, padding=1)
                rgb = finish_rgb(head.contiguous(memory_format=torch.channels_last), self.head.bias, base)
                return (rgb, x) if return_features else rgb
            head = self.head(x)
            rgb = (
                F.pixel_shuffle(base.flatten(3).permute(0, 3, 1, 2), self.scale) if base.ndim == 5 else base
            ) + F.pixel_shuffle(head, self.scale).float()
            return (rgb, x) if return_features else rgb
        head = self.head(x)
        if head.device.type == "cpu":
            # CPU pixel_shuffle rejects channels-last inputs (the CPU BF16 convolutions return them)
            head = head.contiguous()
        residual = F.pixel_shuffle(head, self.scale).float()
        return (residual, x) if return_features else residual
