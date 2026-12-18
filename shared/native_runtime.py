# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

_PRELOADED_LIBSTDCXX: str | None = None


def _loaded_libstdcxx_paths() -> list[str]:
    if not sys.platform.startswith("linux"):
        return []
    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return []

    paths: list[str] = []
    try:
        with maps_path.open("r", encoding="utf-8") as reader:
            for line in reader:
                if "libstdc++.so.6" not in line:
                    continue
                path = line.rsplit(None, 1)[-1]
                if path not in paths:
                    paths.append(path)
    except OSError:
        return []
    return paths


def _candidate_libstdcxx_paths() -> list[str]:
    prefixes = [sys.prefix, sys.exec_prefix, os.environ.get("CONDA_PREFIX")]
    paths: list[str] = []
    seen: set[str] = set()
    for prefix in prefixes:
        if not prefix:
            continue
        path = str(Path(prefix) / "lib" / "libstdc++.so.6")
        norm_path = os.path.normcase(os.path.abspath(path))
        if norm_path in seen or not os.path.isfile(path):
            continue
        seen.add(norm_path)
        paths.append(path)
    return paths


def _prepend_library_path(path: str) -> None:
    directory = os.path.dirname(path)
    if not directory:
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [part for part in current.split(os.pathsep) if part]
    if directory in parts:
        return
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([directory, *parts])


def preload_preferred_libstdcxx() -> str | None:
    global _PRELOADED_LIBSTDCXX
    if _PRELOADED_LIBSTDCXX is not None:
        return _PRELOADED_LIBSTDCXX
    if not sys.platform.startswith("linux"):
        return None

    loaded_paths = _loaded_libstdcxx_paths()
    if loaded_paths:
        return None

    for path in _candidate_libstdcxx_paths():
        try:
            mode = getattr(os, "RTLD_GLOBAL", 0) | getattr(os, "RTLD_NOW", 0)
            ctypes.CDLL(path, mode=mode)
        except OSError:
            continue
        _prepend_library_path(path)
        _PRELOADED_LIBSTDCXX = path
        return path
    return None


def _cuda_capabilities() -> list[tuple[int, int]]:
    """Compute capabilities of the visible NVIDIA GPUs, read from the driver before PyTorch loads (none without a CUDA driver)."""
    try:
        driver = ctypes.WinDLL("nvcuda.dll")
    except OSError:
        return []
    count, device, major, minor = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        return []
    capabilities = []
    for index in range(count.value):
        driver.cuDeviceGet(ctypes.byref(device), index)
        driver.cuDeviceGetAttribute(ctypes.byref(major), 75, device)  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
        driver.cuDeviceGetAttribute(ctypes.byref(minor), 76, device)
        capabilities.append((major.value, minor.value))
    return capabilities


def preload_sm121_cublas() -> str | None:
    """RTX Spark (sm_121) on Windows: the cuBLAS 13.0 bundled with PyTorch 2.10 runs large BF16 GEMMs at about half the speed of later
    cuBLAS 13 releases on this GPU. The RTX_50 profile installs a later one (nvidia-cublas wheel, kernel cublas_sm121); loaded before torch,
    it is the one PyTorch uses (Windows reuses a loaded DLL of the same name; cuBLAS 13.x keeps the 13.0 ABI). Only these two DLLs are
    loaded, by full path: their folder is not added to the DLL search path. Other GPUs keep PyTorch's own cuBLAS."""
    if os.name != "nt" or "torch" in sys.modules:
        return None
    spec = importlib.util.find_spec("nvidia")
    folders = [Path(location) / "cu13" / "bin" / "x86_64" for location in (spec.submodule_search_locations or [])] if spec else []
    folder = next((folder for folder in folders if (folder / "cublas64_13.dll").is_file()), None)
    if folder is None or (12, 1) not in _cuda_capabilities():
        return None
    for name in ("cublasLt64_13.dll", "cublas64_13.dll"):
        ctypes.WinDLL(str(folder / name), winmode=0x1100)  # LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
    print(f"[CUDA] sm_121: using cuBLAS from {folder}")
    return str(folder)
