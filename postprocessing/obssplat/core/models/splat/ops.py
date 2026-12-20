# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import importlib.util

import torch

from postprocessing.obssplat.core.models.splat import reference

if importlib.util.find_spec("triton") is not None:
    from postprocessing.obssplat.core.models.splat import kernels
else:  # CPU-only installs without triton: the reference only
    kernels = None

IMPLS = ("reference", "triton")
_impl = "reference"


def set_impl(name: str) -> None:
    global _impl
    if name not in IMPLS:
        raise ValueError(f"splat implementation must be one of {IMPLS}, got {name!r}")
    if name == "triton" and kernels is None:
        raise RuntimeError("splat implementation 'triton' needs the triton package")
    _impl = name


def get_impl() -> str:
    return _impl


def splat(
    payload: torch.Tensor,
    pos: torch.Tensor,
    weight: torch.Tensor,
    hw: tuple[int, int],
    sigma: float = reference.SIGMA,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    from postprocessing.obssplat.core.utils.triton_compat import triton_enabled

    if (
        _impl == "triton"
        and triton_enabled()
        and kernels is not None
        and pos.is_cuda
        and pos.dtype == torch.float32
        and weight.dtype == torch.float32
    ):
        return kernels.splat(payload, pos, weight, hw, sigma, eps)
    return reference.splat(payload, pos, weight, hw, sigma, eps)
