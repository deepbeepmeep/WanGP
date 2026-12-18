# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# The DWD tail, its schedule and its colour decoding follow Pruna AI's P-Q-Image-2.1-DWD (pq_image_dwd, Apache License 2.0); the
# normalized Oklab encoding is AsymFlow's (LakonLab, Apache License 2.0), its matrices Bjorn Ottosson's (public domain).
"""P-Q-Image-2.1-DWD (Decoding Without a Decoder) on Qwen Image 2.1 Turbo.

The first 7 steps are the stock Turbo steps. At the 8th (sigma 0.414568) the stock blocks before the tail run on the whole joint
sequence (text, condition images and target, no KV cache), then a trained copy of the last blocks with its own time embedding, shared
modulation and norm_out, and a linear head that turns each target token into a 16 x 16 tile of normalized Oklab pixels: no Euler step
to zero and no VAE decode."""
import torch
import torch.nn as nn

OKLAB_MEAN, OKLAB_STD, PATCH = (0.56, 0.0, 0.01), 0.16, 16
_M2I = ((1.0, 0.3963377774, 0.2158037573), (1.0, -0.1055613458, -0.0638541728), (1.0, -0.0894841775, -1.2914855480))
_M1I = ((4.0767416621, -3.3077115913, 0.2309699292), (-1.2684380046, 2.6097574011, -0.3413193965), (-0.0041960863, -0.7034186147, 1.7076147010))


class QwenImage21DWDTail(nn.Module):
    """The trained copy of the transformer's last blocks, its time embedding, shared modulation and norm_out, and the pixel head."""

    def __init__(self, blocks, dim, make_block, make_time_embed, make_norm_out):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([make_block() for _ in range(blocks)])
        self.time_text_embed = make_time_embed()
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 4 * dim, bias=False))
        self.norm_out = make_norm_out()
        self.head = nn.Linear(dim, 3 * PATCH * PATCH)


def head_to_bytes(tiles, height, width):
    """Head output (B, tokens, 768): a (channel, row, column) 16 x 16 tile of normalized Oklab per token, tokens row-major -> sRGB bytes
    (B, 3, 16 height, 16 width), with the reference's arithmetic in FP32 (its sRGB in [-1, 1], then rounded to bytes)."""
    batch = tiles.shape[0]
    lab = tiles.float().view(batch, height, width, 3, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5).reshape(batch, 3, height * PATCH, width * PATCH)
    lab = lab.mul_(OKLAB_STD).add_(torch.tensor(OKLAB_MEAN, device=lab.device).view(1, 3, 1, 1))
    mix = lambda matrix, x: torch.einsum("ij,bjhw->bihw", torch.tensor(matrix, device=x.device), x)
    linear = mix(_M1I, mix(_M2I, lab).pow_(3)).clamp_(0, 1)
    del lab
    srgb = torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear.clamp_min(1e-12) ** (1 / 2.4) - 0.055).mul_(2).sub_(1).clamp_(-1, 1)
    return srgb.div_(2).add_(0.5).clamp_(0, 1).mul_(255).round_().to(torch.uint8)
