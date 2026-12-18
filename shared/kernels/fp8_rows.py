# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The decoding kernel of row-scaled FP8 linears (WGPKernels' fp8rows library): the few rows of an LM's decoding or verification pass against a scaled FP8 weight
with one scale per output row, FP32 products and sums in one fixed order per row, the weight read once for all the rows. A row of a verification window gets the
bits of that row decoded alone, and the precision is that of FP32 accumulation over exact products (no less than the PyTorch path, which rounds the dequantized
weight to the compute dtype): it runs in every precision mode. Stateless: safe inside CUDA graphs and on a concurrent branch of one.

Where the library is not installed, on other GPUs than those it is built for (RTX 50 so far: kernels are written per architecture) or for other operands,
linear() returns None and the caller keeps its path. Switch: WGP_FN_DISABLE=fp8_rows."""
import os
from functools import cache

import torch

ENABLED = "fp8_rows" not in os.environ.get("WGP_FN_DISABLE", "").split(",")
MAX_ROWS = 16
_ARCHITECTURES = ((12, 0), (12, 1))  # compute capabilities the library's kernels were written and built for


@cache
def _library(device):
    if not ENABLED or device.type != "cuda" or torch.version.hip is not None or torch.cuda.get_device_capability(device) not in _ARCHITECTURES:
        return None
    try:
        from wgpkernels import fp8rows
    except ImportError:
        return None
    return fp8rows if fp8rows.available() else None


def available(device):
    return _library(torch.device(device)) is not None


def _operands(weight, x):
    """(library, rows [tokens, k], codes, scales) when the kernel serves this weight (a ScaledFP8WeightTensor) and input, else None."""
    data, scale = weight._data, weight._scale
    if not (x.is_cuda and data.is_cuda and data.ndim == 2 and x.shape[-1] == data.shape[1] and x.numel() <= MAX_ROWS * data.shape[1] and scale.numel() == data.shape[0]):
        return None
    library = _library(x.device)
    if library is None or torch.compiler.is_compiling() or not torch.is_inference_mode_enabled() and torch.is_grad_enabled():
        return None
    rows, scales = x.reshape(-1, x.shape[-1]), scale.reshape(-1)
    return (library, rows, data, scales) if library.supported(rows, data, scales) else None


def serves(weight, x):
    """Whether linear() computes this weight on x (a stateless kernel: the caller may then put it on a concurrent branch of a CUDA graph)."""
    return _operands(weight, x) is not None


def linear(weight, x, dtype=None):
    """weight (ScaledFP8WeightTensor [n, k], a scale per row) applied to x [..., k] (BF16 or FP32), as [..., n] in dtype (BF16 or FP32; default: x's), or None when the
    kernel does not serve these operands."""
    operands = _operands(weight, x)
    if operands is None:
        return None
    library, rows, data, scales = operands
    return library.rows(rows, data, scales, dtype=dtype or x.dtype).view(*x.shape[:-1], data.shape[0])
