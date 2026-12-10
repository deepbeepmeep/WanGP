# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prompt passes of the row-scaled expert formats (NVFP4 / MXFP8 rows, shared/kernels/expert_rows_triton.py) on Blackwell's block-scaled
tensor cores, with the activation quantization the Inkling 2 checkpoint specifies (hf_quant_config.json "required_activation_quantization":
NVFP4 "fouroversix_mae" per token / per (token, expert) row, MXFP8 per 32 values; gate / up, the activation and each expert's output
rounded to BF16, the top-k outputs summed in float32): LightX2V's moe_ops operators (WGPKernels' nvfp4 library, else torch.ops.lightx2v_moe), for
SwiGLU experts of any widths with routed_prefill (multiples of 64 for NVFP4, of 128 for MXFP8; soft caps optional), Inkling 2's alone with
the operator of earlier builds. Binning, quantizers, both grouped GEMMs and the slot sum stay on the device; a token's result does not
depend on the other rows of the pass. The arithmetic differs from the float-activation path: on for the banks of a model that sets their
native_prefill_rows (Qwen4-35B-A3B NVFP4: ModelOpt W4A4 experts), opt-in elsewhere (WGP_INKLING2_ENABLE=fp4_prefill).
Nemotron Image single-token passes use native FP4 unpacking with floating-point activations and squared ReLU."""
import importlib
import os
from functools import cache

import torch

from shared.kernels import kernel_policy

NVFP4, MXFP8 = 0, 1
ENABLED = "fp4_prefill" in os.environ.get("WGP_INKLING2_ENABLE", "").split(",")
MIN_ROWS = 704  # prompt passes of more tokens than this (measured on Inkling 2, RTX 5090: slower than the Triton grouped pass at 640 rows, faster from 768; decoding and draft verification never reach it)
INKLING_WIDTHS = (2304, 1152)  # the only widths of the operator of earlier builds (inkling2_prefill)
MAX_WIDTH = 16384


class _WGPKernels:
    """WGPKernels' nvfp4 library (1.7.0 and later: the same operators, byte for byte), called as lightx2v's (whose last argument is a debug flag)."""
    def __init__(self, nvfp4):
        self.nvfp4 = nvfp4

    def supported(self, index):
        return self.nvfp4.supported(index)

    def routed_prefill(self, out, x, ids, probs, table, kind, intermediate, cap_gate, cap_up, tile_rows, debug):
        return self.nvfp4.routed_prefill(out, x, ids, probs, table, kind, intermediate, cap_gate, cap_up, tile_rows)

    def inkling2_prefill(self, out, x, ids, probs, table, kind, cap_gate, cap_up, tile_rows, debug):
        return self.nvfp4.inkling2_prefill(out, x, ids, probs, table, kind, cap_gate, cap_up, tile_rows)

    def nvfp4_relu2_decode(self, out, mid, x, ids, probabilities, pointers):
        return self.nvfp4.nvfp4_relu2_decode(out, mid, x, ids, probabilities, pointers)


@cache
def _library():
    """The operators: WGPKernels' nvfp4 library when installed, else lightx2v_kernel.moe_ops when the installed package has it (or already loaded), else None."""
    try:
        from wgpkernels import nvfp4
    except ImportError:
        nvfp4 = None
    if nvfp4 is not None and nvfp4.available():
        return _WGPKernels(nvfp4)
    if not hasattr(torch.ops.lightx2v_moe, "inkling2_prefill"):
        try:
            importlib.import_module("lightx2v_kernel.moe_ops")
        except (ImportError, OSError):
            return None
    return torch.ops.lightx2v_moe if hasattr(torch.ops.lightx2v_moe, "inkling2_prefill") else None


@cache
def supported(device):
    """Compute capability 12.0 / 12.1 (NVIDIA) and a library built with their architecture-specific code."""
    if torch.version.hip is not None or _library() is None:
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_capability(index) in ((12, 0), (12, 1)) and bool(_library().supported(index))


def _widths(kind, hidden, intermediate):
    """Widths the installed operators compute: any multiple of 64 (NVFP4) / 128 (MXFP8) with routed_prefill, Inkling 2's alone before it."""
    if not hasattr(_library(), "routed_prefill"):
        return (hidden, intermediate) == INKLING_WIDTHS
    unit = 64 if kind == NVFP4 else 128
    return all(0 < w <= MAX_WIDTH and w % unit == 0 for w in (hidden, intermediate))


def eligible(bank, x):
    """A prompt pass of a bank these operators compute: its model's row threshold (native_prefill_rows) or the switch, approximate kernels allowed (FP4 / FP8 activations:
    Preserve Precision keeps the float path), BF16 rows beyond the threshold, SwiGLU experts (soft caps or none) of widths the operators take. Graph-safe: a padded prompt pass a
    graph records computes its experts as the same pass run eagerly (Qwen4's short prompt passes)."""
    rows = bank.native_prefill_rows if bank.native_prefill_rows is not None else MIN_ROWS if ENABLED else None
    return (rows is not None and kernel_policy.allow_approximate() and x.is_cuda and x.dtype == torch.bfloat16 and x.shape[0] > rows and bank.gated
            and bank.format.name in ("nvfp4_rows", "mxfp8_rows") and supported(x.device) and _widths(bank.format.kind, bank.hidden, bank.intermediate))


@cache
def _relu2_decode_operator(device):
    if torch.version.hip is None and torch.cuda.get_device_capability(device) in ((12, 0), (12, 1)) and supported(device):
        return getattr(_library(), "nvfp4_relu2_decode", None)
    return None


def relu2_decode(x, ids, probabilities, pointers, intermediate, out, mid):
    """One resident-expert decoding pass with native FP4 unpacking. Older LightX2V installations use the portable kernel."""
    if (x.shape != (1, 2688) or intermediate != 1856 or ids.shape != (1, 6) or x.dtype != torch.bfloat16
            or probabilities.dtype != torch.float32 or ids.dtype not in (torch.int32, torch.int64) or mid.data_ptr() % 16):
        return False
    op = _relu2_decode_operator(x.device)
    if op is None:
        return False
    op(out, mid, x, ids, probabilities, pointers)
    return True


def forward(kind, x, ids, weights, pointers, caps, intermediate):
    """float32 [tokens, hidden]: the sum over the routed experts having an address in pointers (int64 [experts, 6 (NVFP4) or 4 or more], MMGP's slots: 16-byte aligned). caps: the soft caps
    of gate and up, None for plain SwiGLU."""
    out = torch.empty(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    args = (x.contiguous(), (ids if ids.dtype in (torch.int32, torch.int64) else ids.int()).contiguous(), weights.float().contiguous(), pointers, kind)
    cap_gate, cap_up = caps or (0.0, 0.0)
    if hasattr(_library(), "routed_prefill"):
        _library().routed_prefill(out, *args, intermediate, cap_gate, cap_up, 0, False)
    else:
        _library().inkling2_prefill(out, *args, cap_gate, cap_up, 0, False)
    return out
