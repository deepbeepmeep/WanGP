# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 rotary embeddings: tables for video grids (time, row, column bands of the head) and one-row segment tables, and the rotation, which
pairs each channel with the one half a band away. PyTorch version of the upstream Triton kernels, with the same FP32 operation order."""
import math
from functools import lru_cache
from typing import NamedTuple

import torch


# The WanGP checkpoints store each head's q / k channels in this order (released: time, row and column bands of 32 / 48 / 48 channels,
# each rotating its own halves): channel j < 64 pairs with j + 64, so that the video rotation is one split-half rotation whose table columns
# are the bands' pairs in order (time, row, column). Channel j of the WanGP order is channel ROPE_ORDER[j] of the released one.
ROPE_ORDER = (*range(0, 16), *range(32, 56), *range(80, 104), *range(16, 32), *range(56, 80), *range(104, 128))


class RotaryPhases(NamedTuple):
    cos: torch.Tensor
    sin: torch.Tensor
    widths: tuple


def _frequencies(widths, mode, device):
    parts = []
    for width in widths:
        index = torch.arange(width // 2, device=device, dtype=torch.float32)
        inverse = 1.0 / width  # Python numbers, applied in FP32 (no copy to the device, which would wait for the GPU)
        if mode == "exp2":
            parts.append(torch.exp2((-16.0 * index) * inverse))
        elif mode == "pow":
            parts.append(1.0 / torch.pow(256.0, (2.0 * index) * inverse))
        else:
            parts.append(torch.exp(((-2.0 * index) * inverse) * math.log(256)))
    return parts


def video_rotary(grids, start, head_dim, device, *, mode, pinned=False):
    """Tables of the tokens of grids [(frames, height, width), ...] in raster order; the first grid's frames start at start (all at 0 when
    pinned)."""
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    positions, frame_start = [], start
    for frames, height, width in grids:
        t = torch.arange(frames, device=device) + frame_start if not pinned else torch.zeros(frames, device=device, dtype=torch.long)
        grid = torch.stack(torch.meshgrid(t, torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"), -1)
        positions.append(grid.reshape(-1, 3))
        frame_start += frames
    positions = torch.cat(positions).to(torch.float32) if positions else torch.zeros((0, 3), device=device)
    angles = torch.cat([positions[:, axis, None] * frequency[None] for axis, frequency in enumerate(_frequencies(widths, mode, device))], dim=1)
    return RotaryPhases(angles.cos(), angles.sin(), widths)


def temporal_rotary(start, length, dim, device, *, mode, dtype=torch.float32, interpolation=1.0):
    """A one-dimensional table over the whole width dim (segment rotations, audio tokens: positions divided by interpolation)."""
    position = torch.arange(start, start + length, device=device, dtype=torch.float32)
    if interpolation != 1.0:
        position = position * (1.0 / interpolation)
    angles = position[:, None] * _frequencies((dim,), mode, device)[0][None]
    return RotaryPhases(angles.cos().to(dtype), angles.sin().to(dtype), (dim,))


@lru_cache(maxsize=None)
def _layout(widths, device, order=None):
    """(partner, sign, table column) per channel of the bands of widths (each rotating its halves), in the released channel order, or for
    order (channel j holds released channel order[j]) in that order."""
    partner, sign, column, start = [], [], [], 0
    for width in widths:
        half = width // 2
        for local in range(width):
            first = local < half
            partner.append(start + local + half if first else start + local - half)
            sign.append(-1.0 if first else 1.0)
            column.append(start // 2 + local % half)
        start += width
    if order is not None:
        position = {channel: index for index, channel in enumerate(order)}
        partner, sign, column = [position[partner[c]] for c in order], [sign[c] for c in order], [column[c] for c in order]
    as_tensor = lambda values, dtype: torch.tensor(values, device=device, dtype=dtype)
    tensors = as_tensor(partner, torch.long), as_tensor(sign, torch.float32), as_tensor(column, torch.long)
    if torch.device(device).type == "cuda":  # read by CUDA graphed blocks: process-wide constants
        from mmgp import cuda_graphs
        tensors = tuple(cuda_graphs.register_constant(tensor) for tensor in tensors)
    return tensors


def apply_rotary(x, phases, *, low_precision=False, output_dtype=None, order=None):
    """Rotates x [tokens, heads, dim] or [batch, heads, tokens, dim] (tables of one row apply to every token), whose channels follow order
    (None: the released order). low_precision: both products and their sum rounded to x's dtype (segment rotations); else FP32."""
    cos, sin, widths = phases
    rotary = sum(widths)
    partner, sign, column = _layout(widths, x.device, order)
    value = x[..., :rotary].float()
    other = value.index_select(-1, partner) * sign
    cos, sin = cos.float().index_select(-1, column), sin.float().index_select(-1, column)
    cos, sin = (cos[:, None], sin[:, None]) if x.ndim == 3 else (cos[None, None], sin[None, None])
    if low_precision:
        value = ((value * cos).to(x.dtype).float() + (other * sin).to(x.dtype).float()).to(x.dtype)
    else:
        value = value * cos + other * sin
    value = value.to(output_dtype or x.dtype)
    return value if rotary == x.shape[-1] else torch.cat((value, x[..., rotary:].to(value.dtype)), dim=-1)


def split_half_table(phases):
    """A video table as the shared split-half kernels read it in the WanGP channel order: (1, tokens, 1, pairs, 2) cos / sin, FP32."""
    return torch.stack((phases.cos, phases.sin), dim=-1)[None, :, None].contiguous()
