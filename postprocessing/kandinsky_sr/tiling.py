# Adapted from kandinskylab/kandinsky-image-sr, distributed under LICENSE-ImageSR.
"""Boundary-aware Hanning tiling used by the ImageSR pipeline."""

from __future__ import annotations

import math

import numpy as np
from mmgp import transfer

import torch
import torch.nn.functional as F


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image: torch.Tensor, tile: int) -> tuple[torch.Tensor, int, int]:
    _, _, height, width = image.shape
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image, height, width
    return F.pad(image, (0, pad_w, 0, pad_h), mode="replicate"), height, width


def boundary_aware_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    device: torch.device,
) -> torch.Tensor:
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height, device=device) / height)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width, device=device) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


def resize_axis(source, target):
    pos = ((torch.arange(target, device="cpu", dtype=torch.float32) + 0.5) * (source / target) - 0.5).clamp_(
        0, source - 1
    )
    lower = pos.long()
    return lower, pos.ceil().long(), pos - lower


def resized_regions(source, target, tile, device):
    """Partition output coordinates and include both bilinear input taps across every split."""
    low, high, weight = resize_axis(source, target)
    # Leave a tap on each side within the decoder's spatial budget.
    width = max(1, (tile - 2) * target // source)
    regions = []
    for first in range(0, target, width):
        end = min(first + width, target)
        start, stop = int(low[first]), int(high[end - 1]) + 1
        taps = ((low[first:end] - start).to(device), (high[first:end] - start).to(device), weight[first:end].to(device))
        regions.append(((start, stop), first, taps))
    return regions


def write_video_region(writer, output, rgb, offset, window, crop_size, y_region, x_region):
    (top, bottom), dy, ry = y_region
    (left, right), dx, rx = x_region
    h, w = min(bottom, crop_size[0]) - top, min(right, crop_size[1]) - left
    if h <= 0 or w <= 0:
        return
    weight = window[top : top + h, left : left + w]
    pixels = rgb[..., :h, :w].float().add_(1).mul_(128).clamp_(0, 255)
    # Preserve the released Hann multiply/divide before rounding half-integer pixels.
    pixels.mul_(weight).div_(weight)
    if ry is not None:
        # Interpolate global taps even where they straddle two VAE regions.
        pixels = torch.lerp(pixels.index_select(-1, rx[0]), pixels.index_select(-1, rx[1]), rx[2])
        pixels = torch.lerp(pixels.index_select(-2, ry[0]), pixels.index_select(-2, ry[1]), ry[2][:, None])
    elif crop_size != output.shape[-2:]:
        pixels = F.interpolate(pixels, size=output.shape[-2:], mode="bilinear", align_corners=False)
    dst = output[:, offset : offset + rgb.size(1), dy : dy + pixels.size(-2), dx : dx + pixels.size(-1)]
    writer.write(dst, pixels.round_().byte())


class TileCanvas:
    """Blend one horizontal band at a time. Finalized pixel rows leave the FP32 accumulator."""

    def __init__(self, frames, band_height, padded_width, crop_size, output_size, *, image=False):
        self.image = image
        self.crop_size = crop_size
        self.output = torch.empty((3, frames, *output_size), device="cpu", dtype=torch.uint8)
        self.band = torch.zeros((3, frames, band_height, padded_width), device="cpu")
        self.weights = torch.zeros((band_height, padded_width), device="cpu")
        self.next_row = 0
        self.previous = None
        if crop_size != output_size:
            # Global align_corners=False coordinates. A stripe keeps its last source
            # row because the next output row can interpolate across the boundary.
            self.lower, self.upper, frac = resize_axis(crop_size[0], output_size[0])
            self.frac = frac.view(1, -1, 1)

    def write(self, writer, rgb, offset, top, left, window):
        # Keep BF16 over PCIe. One host thread blends pieces, in tile order, in FP32.
        raw = torch.empty(rgb.shape, dtype=rgb.dtype, device="cpu")
        dst = self.band[:, offset : offset + rgb.size(1), top : top + rgb.size(2), left : left + rgb.size(3)].numpy()
        weights = window.numpy()

        def blend():
            if raw.dtype == torch.bfloat16:
                bits = raw.view(torch.uint16).numpy().astype(np.uint32)
                pixels = (bits << np.uint32(16)).view(np.float32)
            else:
                pixels = raw.numpy().astype(np.float32)
            if self.image:
                np.clip((pixels + 1) * 0.5, 0, 1, out=pixels)
            else:
                np.clip((pixels + 1) * 128, 0, 255, out=pixels)
            dst[:] += pixels * weights

        writer.write(raw, rgb, done=blend)

    def _resize_rows(self, values, first):
        stop = first + values.size(-2)
        end = int(torch.searchsorted(self.upper, stop))
        start = self.next_row
        oy = slice(start, end)
        base = first - int(self.previous is not None)
        width = self.output.size(-1)
        last_rows = torch.empty((*values.shape[:2], 1, width), device="cpu")
        for i in range(values.size(1)):
            rows = values[:, i]
            if rows.size(-1) != width:
                rows = F.interpolate(rows[None], size=(rows.size(-2), width), mode="bilinear", align_corners=False)[0]
            transfer.ram_copy_(last_rows[:, i], rows[:, -1:])
            if self.previous is not None:
                rows = torch.cat((self.previous[:, i], rows), dim=1)
            low, high = rows[:, self.lower[oy] - base], rows[:, self.upper[oy] - base]
            result = torch.lerp(low, high, self.frac[:, oy]).round_().clamp_(0, 255).byte()
            transfer.ram_copy_(self.output[:, i, oy], result)
        self.previous, self.next_row = last_rows, end

    def flush(self, first, stop):
        n = stop - first
        h, w = self.crop_size
        valid = min(n, h - first)
        if valid > 0:
            values = self.band[..., :valid, :w].div_(self.weights[:valid, :w])
            if self.image:
                values.mul_(255)
            if self.crop_size == self.output.shape[-2:]:
                transfer.ram_copy_(self.output[..., first : first + valid, :], values.round_().clamp_(0, 255).byte())
            else:
                self._resize_rows(values, first)
        keep = self.band.shape[-2] - n
        for tensor in (self.band, self.weights):
            if keep:
                # Forward copies between disjoint slices avoid an overlap-sized clone.
                for start in range(0, keep, n):
                    end = min(start + n, keep)
                    transfer.ram_copy_(tensor[..., start:end, :], tensor[..., n + start : n + end, :])
            tensor[..., keep:, :].zero_()

    def finish(self):
        return self.output
