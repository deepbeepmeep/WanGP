# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Runtime Triton, Gluon, TMA descriptor, and CUDA backend compatibility guards.

Centralizes version and platform checks so ObsSplat runs cleanly across:
- Linux + Triton >= 3.8 (full Triton + Gluon + TMA)
- Linux + Triton 3.x < 3.8 (portable Triton kernels; experimental Gluon & TMA disabled)
- Windows + triton-windows (portable Triton kernels; Gluon and TMA disabled,
  with automatic probe fallback to Pure PyTorch CUDA if compilation fails)
- Any CUDA environment without Triton or with ``backend="pytorch"`` (Pure PyTorch CUDA)
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import warnings

import torch

BACKENDS = ("auto", "triton", "pytorch")
BACKEND_ENV = "OBSSPLAT_BACKEND"
GLUON_ENV = "OBSSPLAT_GLUON"
TMA_ENV = "OBSSPLAT_TMA"

# Gluon async_load / TMA TensorDescriptorIm2Col APIs stabilized in Triton 3.8.0.
# Triton 3.6 / 3.7 expose ``triton.experimental.gluon`` (bypassing ImportError)
# but fail at compile/launch time or hard-crash ``libtriton.pyd`` on Windows.
MIN_GLUON_TRITON = (3, 8, 0)
MIN_TMA_TRITON = (3, 8, 0)

_VERSION_RE = re.compile(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?")

_backend: str | None = None
_triton_probe_ok: bool | None = None
_triton_probe_error: str | None = None


def _parse_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in ("0", "false", "no", "off"):
        return False
    if val in ("1", "true", "yes", "on"):
        return True
    return None


def parse_version(version: str | None) -> tuple[int, int, int] | None:
    """Parse a semantic version string such as ``'3.7.1+git123'`` into ``(3, 7, 1)``."""
    if not version:
        return None
    m = _VERSION_RE.match(str(version))
    if not m:
        return None
    major = int(m.group(1))
    minor = int(m.group(2)) if m.group(2) is not None else 0
    patch = int(m.group(3)) if m.group(3) is not None else 0
    return (major, minor, patch)


def triton_installed() -> bool:
    """Return True if the ``triton`` package is discoverable."""
    try:
        return importlib.util.find_spec("triton") is not None
    except (ImportError, ValueError):
        return False


def triton_version_str() -> str | None:
    """Return ``triton.__version__`` if installed and importable, else ``None``."""
    if not triton_installed():
        return None
    try:
        import triton

        return getattr(triton, "__version__", None)
    except Exception:
        return None


def triton_version() -> tuple[int, int, int] | None:
    """Return parsed ``(major, minor, patch)`` of installed Triton, else ``None``."""
    return parse_version(triton_version_str())


def get_backend() -> str:
    """Return active CUDA backend preference: ``'auto'``, ``'triton'``, or ``'pytorch'``."""
    global _backend
    if _backend is not None:
        return _backend
    env = os.environ.get(BACKEND_ENV, "").strip().lower()
    if env in BACKENDS:
        return env
    return "auto"


def set_backend(backend: str) -> None:
    """Set process-wide CUDA backend preference (``'auto'``, ``'triton'``, or ``'pytorch'``)."""
    global _backend
    name = backend.strip().lower()
    if name not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    _backend = name


def reset_probe_cache() -> None:
    """Clear cached Triton smoke-probe state (primarily for tests)."""
    global _triton_probe_ok, _triton_probe_error
    _triton_probe_ok = None
    _triton_probe_error = None


def probe_triton_cuda(device: torch.device | str = "cuda") -> tuple[bool, str | None]:
    """Run a tiny 16-element Triton add kernel on ``device`` to verify JIT compilation works.

    Result is cached for the process. On failure, ``triton_enabled()`` in ``'auto'`` mode
    cleanly routes inference to the Pure PyTorch CUDA backend instead of crashing mid-video.
    """
    global _triton_probe_ok, _triton_probe_error
    if _triton_probe_ok is not None:
        return _triton_probe_ok, _triton_probe_error
    if not triton_installed():
        _triton_probe_ok = False
        _triton_probe_error = "triton package is not installed"
        return False, _triton_probe_error
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _probe_add(X, Y, N: tl.constexpr):
            i = tl.arange(0, N)
            tl.store(Y + i, tl.load(X + i) + 1.0)

        dev = torch.device(device)
        with torch.cuda.device(dev):
            x = torch.zeros(16, dtype=torch.float32, device=dev)
            y = torch.empty_like(x)
            _probe_add[(1,)](x, y, 16)
            torch.cuda.synchronize(dev)
            if not bool(torch.allclose(y, torch.ones_like(x))):
                raise RuntimeError("Triton probe output mismatch")
    except Exception as exc:
        _triton_probe_ok = False
        _triton_probe_error = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"ObsSplat: Triton CUDA probe failed ({_triton_probe_error}); "
            "falling back to the Pure PyTorch CUDA backend.",
            RuntimeWarning,
            stacklevel=2,
        )
        return False, _triton_probe_error
    _triton_probe_ok = True
    _triton_probe_error = None
    return True, None


def triton_enabled() -> bool:
    """Return True when Triton CUDA kernels should be used for inference."""
    mode = get_backend()
    if mode == "pytorch":
        return False
    if not triton_installed():
        if mode == "triton":
            raise RuntimeError(
                "backend='triton' requested, but the 'triton' package is not installed. "
                "Install Triton or pass backend='pytorch' / 'auto'."
            )
        return False
    if mode == "auto" and _triton_probe_ok is False:
        return False
    return True


def gluon_status() -> tuple[bool, str]:
    """Return ``(enabled, human_readable_reason)`` for experimental Gluon kernels."""
    if not triton_enabled():
        if get_backend() == "pytorch":
            return False, "disabled (backend=pytorch)"
        if _triton_probe_ok is False:
            return False, "disabled (Triton probe failed; PyTorch fallback)"
        return False, "unavailable (triton not installed)"

    flag = _parse_bool_env(GLUON_ENV)
    if flag is False:
        return False, f"disabled via {GLUON_ENV}=0"

    try:
        has_spec = importlib.util.find_spec("triton.experimental.gluon") is not None
    except (ImportError, ValueError):
        has_spec = False
    if not has_spec:
        return False, "unavailable (standard Triton fallback)"

    if flag is True:
        return True, f"forced via {GLUON_ENV}=1"

    if sys.platform == "win32":
        return False, "disabled on Windows (portable Triton fallback)"

    ver = triton_version()
    if ver is None or ver < MIN_GLUON_TRITON:
        ver_label = triton_version_str() or "unknown"
        return False, f"disabled on Triton {ver_label} < 3.8 (portable Triton fallback)"

    return True, "available"


def gluon_supported() -> bool:
    """Return True if ObsSplat's experimental Gluon kernels are safe to import and run."""
    return gluon_status()[0]


def tma_descriptor_supported() -> bool:
    """Return True if Triton's TMA ``TensorDescriptor`` path is safe to use."""
    if not triton_enabled():
        return False
    flag = _parse_bool_env(TMA_ENV)
    if flag is False:
        return False
    if flag is None:
        if sys.platform == "win32":
            return False
        ver = triton_version()
        if ver is None or ver < MIN_TMA_TRITON:
            return False
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401
    except (ImportError, AttributeError):
        return False
    return True


def active_cuda_backend() -> str:
    """Compact label describing the active CUDA execution path."""
    if not triton_enabled():
        return "pytorch"
    if gluon_supported():
        return "triton+gluon"
    return "triton"
