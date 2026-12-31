# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Resizing panoramas exactly: by area when they shrink, around the sphere when they grow."""

from concurrent.futures import ThreadPoolExecutor
from typing import Literal, overload

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .area import THREADS, AreaResampler, Pixels
from .errors import InvalidDifixInputError

Transfer = Literal["encoded", "linear_srgb"]


@overload
def downsample_erp(
    image: np.ndarray,
    size: tuple[int, int],
    *,
    transfer: Transfer,
    coverage: None = None,
) -> Pixels: ...


@overload
def downsample_erp(
    image: np.ndarray,
    size: tuple[int, int],
    *,
    transfer: Transfer,
    coverage: np.ndarray,
) -> tuple[Pixels, Pixels]: ...


def downsample_erp(
    image: np.ndarray,
    size: tuple[int, int],
    *,
    transfer: Transfer,
    coverage: np.ndarray | None = None,
) -> Pixels | tuple[Pixels, Pixels]:
    """Reduce a panorama by the area of its pixels on the sphere.

    Args:
        image: The panorama.
        size: Its new height and width.
        transfer: ``"linear_srgb"`` averages light, ``"encoded"`` the values as they are.
        coverage: Where the panorama is known; unknown pixels do not count.

    Returns:
        The panorama, and its coverage when one was given.
    """
    _check_request(size, transfer)
    source = _hwc(image)
    height, width = source.shape[:2]
    if size[0] > height or size[1] > width:
        raise InvalidDifixInputError("Downsample size cannot exceed the source size")
    mask = None if coverage is None else _hwc(coverage)
    if mask is not None and mask.shape != (height, width, 1):
        raise InvalidDifixInputError("Coverage must have shape HxW or HxWx1")
    if size == (height, width):
        output = np.array(image, dtype=np.float32, copy=True)
        if coverage is None:
            return output
        return output, np.array(coverage, dtype=np.float32, copy=True)

    with ThreadPoolExecutor(THREADS) as pool:
        area = AreaResampler((height, width), size, pool)
        working = area.linearize(source) if transfer == "linear_srgb" else source
        support = None
        if mask is None:
            output = area.apply(working)
        else:
            support = area.apply(mask)
            numerator = area.apply(working * mask)
            output = np.zeros_like(numerator)
            np.divide(numerator, support, out=output, where=support > 0.0)

    output = np.clip(output, 0.0, 1.0)
    if transfer == "linear_srgb":
        output = np.where(output <= 0.0031308, 12.92 * output, 1.055 * output ** (1 / 2.4) - 0.055)
    output = np.ascontiguousarray(output, dtype=np.float32)
    if image.ndim == 2:
        output = output[..., 0]
    if support is None or coverage is None:
        return output
    support = np.ascontiguousarray(np.clip(support, 0.0, 1.0))
    return output, support[..., 0] if coverage.ndim == 2 else support


def upsample_erp_bicubic(image: Tensor, size: tuple[int, int], *, transfer: Transfer) -> Tensor:
    """Interpolate a painted panorama to a larger size, across its seam and over its poles."""
    _check_request(size, transfer)
    if image.ndim not in (3, 4) or not image.numel():
        raise InvalidDifixInputError("Image must have shape CxHxW or NxCxHxW")
    if image.dtype != torch.float32:
        raise InvalidDifixInputError("Image must be float32")
    source = image.unsqueeze(0) if image.ndim == 3 else image
    height, width = source.shape[-2:]
    if size[0] < height or size[1] < width:
        raise InvalidDifixInputError("Upsample size cannot be smaller than the source size")
    if height < 2 or width < 4 or width % 2:
        raise InvalidDifixInputError("Pole-aware ERP upsampling requires H >= 2 and even W >= 4")
    if size == (height, width):
        return image.clone()
    if transfer == "linear_srgb":
        source = torch.where(source <= 0.04045, source / 12.92, ((source + 0.055) / 1.055).pow(2.4))

    shifted = torch.roll(source, width // 2, dims=-1)
    vertical = torch.cat((shifted[..., :2, :].flip(-2), source, shifted[..., -2:, :].flip(-2)), dim=-2)
    padded = torch.cat((vertical[..., -2:], vertical, vertical[..., :2]), dim=-1)
    del shifted, vertical

    def axis(length: int, target: int) -> Tensor:
        centers = torch.arange(target, device=source.device, dtype=torch.float32) + 0.5
        pixels = centers * (length / target) - 0.5 + 2
        return 2.0 * (pixels + 0.5) / (length + 4) - 1.0

    latitude, longitude = torch.meshgrid(axis(height, size[0]), axis(width, size[1]), indexing="ij")
    grid = torch.stack((longitude, latitude), dim=-1).expand(source.shape[0], -1, -1, -1)
    output = F.grid_sample(padded, grid, mode="bicubic", padding_mode="zeros", align_corners=False).clamp_(0, 1)
    if transfer == "linear_srgb":
        output = torch.where(output <= 0.0031308, 12.92 * output, 1.055 * output.pow(1.0 / 2.4) - 0.055)
    return output[0] if image.ndim == 3 else output


def _hwc(image: np.ndarray) -> Pixels:
    if image.ndim not in (2, 3) or not image.size:
        raise InvalidDifixInputError("Image must have shape HxW or HxWxC")
    return np.asarray(image[..., None] if image.ndim == 2 else image, dtype=np.float32)


def _check_request(size: tuple[int, int], transfer: str) -> None:
    if transfer not in ("encoded", "linear_srgb"):
        raise InvalidDifixInputError("Transfer must be 'encoded' or 'linear_srgb'")
    if len(size) != 2 or any(not isinstance(side, (int, np.integer)) or side <= 0 for side in size):
        raise InvalidDifixInputError("Size must be a positive (height, width) pair")
