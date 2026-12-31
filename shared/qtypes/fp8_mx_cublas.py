# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""cuBLASLt MXFP8 with device alpha and fused bias for scalar-scaled FP8 checkpoints."""
import ctypes as ct
import functools
import os
import threading
import weakref
from collections import OrderedDict
from contextlib import ExitStack

import torch


# CUDA 12.8 and 13 cublasLt.h / library_types.h. Opaque handles are pointers, including on Windows.
_PTR, _INT, _SIZE = ct.c_void_p, ct.c_int, ct.c_size_t
_F32, _F16, _BF16, _E4M3 = 0, 2, 14, 28
_COMPUTE_32F = 68
_POINTER_MODE, _TRANSA, _EPILOGUE, _BIAS_POINTER = 2, 3, 7, 8
_A_SCALE_POINTER, _B_SCALE_POINTER, _BIAS_TYPE = 17, 18, 26
_A_SCALE_MODE, _B_SCALE_MODE, _VEC32_UE8M0 = 31, 32, 2
_MAX_WORKSPACE_BYTES = 1


class _Heuristic(ct.Structure):
    _fields_ = [("algo", ct.c_uint64 * 8), ("workspace", _SIZE), ("status", _INT),
                ("waves", ct.c_float), ("reserved", _INT * 4)]


@functools.cache
def library():
    """Use the cuBLASLt already loaded with PyTorch, including a preloaded replacement on SM 121."""
    major = (torch.version.cuda or "").split(".")[0]
    if major not in ("12", "13"):
        return None
    try:
        lib = ct.WinDLL(f"cublasLt64_{major}.dll") if os.name == "nt" else ct.CDLL(f"libcublasLt.so.{major}")
        lib.cublasLtGetVersion.restype = _SIZE
        if lib.cublasLtGetVersion() < 120800:
            return None
        lib.cublasLtCreate.argtypes = [_PTR]
        lib.cublasLtDestroy.argtypes = [_PTR]
        lib.cublasLtMatmulDescCreate.argtypes = [_PTR, _INT, _INT]
        lib.cublasLtMatmulDescDestroy.argtypes = [_PTR]
        lib.cublasLtMatmulDescSetAttribute.argtypes = [_PTR, _INT, _PTR, _SIZE]
        lib.cublasLtMatrixLayoutCreate.argtypes = [_PTR, _INT, ct.c_uint64, ct.c_uint64, ct.c_int64]
        lib.cublasLtMatrixLayoutDestroy.argtypes = [_PTR]
        lib.cublasLtMatmulPreferenceCreate.argtypes = [_PTR]
        lib.cublasLtMatmulPreferenceDestroy.argtypes = [_PTR]
        lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [_PTR, _INT, _PTR, _SIZE]
        lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [_PTR] * 7 + [_INT, _PTR, _PTR]
        lib.cublasLtMatmul.argtypes = [_PTR] * 14 + [_SIZE, _PTR]
    except (OSError, AttributeError):
        return None
    return lib


@functools.cache
def version():
    lib = library()
    return lib.cublasLtGetVersion() if lib is not None else None


def _check(status):
    if status:
        raise RuntimeError(f"cuBLASLt MXFP8 failed with status {status}")


def _create(stack, create, destroy, *args):
    ptr = _PTR()
    _check(create(ct.byref(ptr), *args))
    stack.callback(destroy, ptr)
    return ptr


def _set(desc, attr, value):
    _check(library().cublasLtMatmulDescSetAttribute(desc, attr, ct.byref(value), ct.sizeof(value)))


@functools.cache
def _handle(device):
    lib = library()
    ptr = _PTR()
    _check(lib.cublasLtCreate(ct.byref(ptr)))
    weakref.finalize(ptr, lib.cublasLtDestroy, ptr.value)
    return ptr


class _Plan:
    """Descriptors are thread-local. Refresh all borrowed addresses on every call, including capture."""
    def __init__(self, handle, desc, a, b, c, algo):
        self.handle, self.desc, self.a, self.b, self.c, self.algo = handle, desc, a, b, c, algo

    def __call__(self, q, weight_t, scales, unit, scalars, bias, out):
        _set(self.desc, _A_SCALE_POINTER, _PTR(unit.data_ptr()))
        _set(self.desc, _B_SCALE_POINTER, _PTR(scales.data_ptr()))
        if bias is not None:
            _set(self.desc, _BIAS_POINTER, _PTR(bias.data_ptr()))
        workspace = torch.empty(self.algo.workspace, device=q.device, dtype=torch.uint8) if self.algo.workspace else None
        alpha = scalars.data_ptr()
        beta = alpha + scalars.element_size()
        _check(library().cublasLtMatmul(
            self.handle, self.desc, alpha, weight_t.data_ptr(), self.a, q.data_ptr(), self.b, beta,
            out.data_ptr(), self.c, out.data_ptr(), self.c, ct.byref(self.algo.algo),
            workspace.data_ptr() if workspace is not None else None, self.algo.workspace,
            torch.cuda.current_stream(q.device).cuda_stream))


def _make_plan(device, m, n, k, dtype, bias):
    lib = library()
    handle = _handle(device)
    dt = _BF16 if dtype == torch.bfloat16 else _F16
    with ExitStack() as resources, ExitStack() as temporary:
        desc = _create(resources, lib.cublasLtMatmulDescCreate, lib.cublasLtMatmulDescDestroy, _COMPUTE_32F, _F32)
        _set(desc, _POINTER_MODE, _INT(1))  # device alpha and beta
        _set(desc, _TRANSA, _INT(1))  # column-major Y^T = W X^T
        _set(desc, _A_SCALE_MODE, _INT(_VEC32_UE8M0))
        _set(desc, _B_SCALE_MODE, _INT(_VEC32_UE8M0))
        if bias is not None:
            _set(desc, _EPILOGUE, _INT(4))  # CUBLASLT_EPILOGUE_BIAS
            _set(desc, _BIAS_TYPE, _INT(dt))
            _set(desc, _BIAS_POINTER, _PTR(bias.data_ptr()))
        # The heuristic requires non-null scale pointers but never reads scale data.
        scratch = torch.empty((max(n, (m + 127) // 128 * 128) * (k // 32),), dtype=torch.uint8, device=device)
        _set(desc, _A_SCALE_POINTER, _PTR(scratch.data_ptr()))
        _set(desc, _B_SCALE_POINTER, _PTR(scratch.data_ptr()))

        def layout(data_type, rows, cols):
            return _create(resources, lib.cublasLtMatrixLayoutCreate, lib.cublasLtMatrixLayoutDestroy,
                           data_type, rows, cols, rows)

        a, b, c = layout(_E4M3, k, n), layout(_E4M3, k, m), layout(dt, n, m)
        pref = _create(temporary, lib.cublasLtMatmulPreferenceCreate, lib.cublasLtMatmulPreferenceDestroy)
        limit = _SIZE(1 << 20)
        _check(lib.cublasLtMatmulPreferenceSetAttribute(pref, _MAX_WORKSPACE_BYTES, ct.byref(limit), ct.sizeof(limit)))
        algo, count = _Heuristic(), _INT()
        status = lib.cublasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, c, pref, 1, ct.byref(algo), ct.byref(count))
        if status or not count.value or algo.status:
            return None
        plan = _Plan(handle, desc, a, b, c, algo)
        weakref.finalize(plan, resources.pop_all().close)
        return plan


_local = threading.local()


def plan(x, weight_t, bias, rows, dtype=None):
    """Bound the CPU descriptor cache. A cold capture never creates a handle or queries heuristics."""
    key = x.device, rows, weight_t.shape[1], x.shape[1], x.dtype if dtype is None else dtype, bias is not None
    cache = getattr(_local, "plans", None)
    if cache is None:
        cache = _local.plans = OrderedDict()
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    with torch.cuda.device(x.device):
        result = _make_plan(*key[:-1], bias)
    if len(cache) >= 128:
        cache.popitem(last=False)
    cache[key] = result
    return result
