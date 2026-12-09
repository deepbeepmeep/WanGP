# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Programmatic dependent launch (PDL, compute capability 9.0 and later): a kernel launched with it starts while the kernel before it in the stream is still running. It lets its
own successor start as soon as its programs run (`start`), reads what no earlier kernel writes (its weights), then waits for the results of the kernels before it (`wait`) before
reading any activation or writing anything. Inside a CUDA graph the launches become programmatic edges: the weights of a kernel stream in while the one before it ends, which
matters most to the many small kernels of a decoding pass (a hyper-connection read of Qwen4: 7.7 -> 4.5 us on an RTX 5090). Only when kernels start moves: results are
bit-identical.

Rules of a PDL kernel: nothing before `wait` reads a tensor another kernel of the pass writes (weights only: never data-dependent rows such as routed experts, nor
caches), nothing before `wait` writes. Launch it with `launch_pdl=pdl.enabled(device)` and pass the same flag as its PDL constexpr. A kernel without these calls stays
correct before or after a PDL kernel. Debug comparison: WGP_LLM_DISABLE=pdl (with the LM features' other switches)."""
import os

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
    from triton.backends.nvidia.compiler import CUDAOptions
    _SUPPORTED = "launch_pdl" in CUDAOptions.__dataclass_fields__
except ImportError:  # a Triton without grid dependency control (or without its NVIDIA backend)
    _SUPPORTED = False

if not _SUPPORTED:
    # Triton 3.3 has the grid dependency calls but not the launch_pdl launch option. The call sites pass it unconditionally (with
    # PDL=False), so a launch would otherwise fail with "Keyword argument launch_pdl was specified but unrecognised".
    import triton.runtime.jit as _triton_jit

    _original_jit_run = _triton_jit.JITFunction.run

    def _jit_run_without_launch_pdl(self, *args, **kwargs):
        if "launch_pdl" in kwargs:
            kwargs = dict(kwargs)
            kwargs.pop("launch_pdl", None)
        return _original_jit_run(self, *args, **kwargs)

    _triton_jit.JITFunction.run = _jit_run_without_launch_pdl

_flags = {}
MAX_ROWS = 4  # the widest pass whose kernels launch with it, where a model declares its passes' rows (rows)
_rows = None


class rows:
    """Inside this block the kernels are those of a pass of `count` rows. Above MAX_ROWS they launch without PDL: their grids grow with the rows, and resident ahead of their turn
    they take the place of the programs of the kernel still running (Qwen4 on an RTX 5090, 8 rows: the Gated DeltaNet kernels cost 0.10 ms a pass and the indexed attention's
    0.09 with PDL; up to 4 rows PDL gains, 0.05 ms at one row)."""
    def __init__(self, count):
        self.count = count

    def __enter__(self):
        global _rows
        self.previous, _rows = _rows, self.count

    def __exit__(self, *exception):
        global _rows
        _rows = self.previous


@triton.jit
def start(PDL: tl.constexpr):
    """Lets the next kernel of the stream launch (its programs then wait in its own `wait`)."""
    if PDL:
        gdc_launch_dependents()


@triton.jit
def wait(PDL: tl.constexpr):
    """Waits for the kernels before this one to complete, their writes visible."""
    if PDL:
        gdc_wait()


def enabled(device):
    """Whether kernels on this device launch with PDL: an NVIDIA GPU of compute capability 9.0 or later, a Triton that launches it, not disabled by WGP_LLM_DISABLE=pdl."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    flag = _flags.get(index)
    if flag is None:
        disabled = "pdl" in {name.strip() for name in os.environ.get("WGP_LLM_DISABLE", "").lower().split(",")}
        flag = _flags[index] = bool(_SUPPORTED and not disabled and torch.version.hip is None and torch.cuda.get_device_capability(index)[0] >= 9)
    return flag and (_rows is None or _rows <= MAX_ROWS)
