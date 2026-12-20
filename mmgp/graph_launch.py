# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Opt-in CUPTI observation of eager warmups. A launch match is only a comparison candidate."""
import contextlib
import ctypes as c
import functools
from pathlib import Path
import sys
import threading

_lock = threading.Lock()


@functools.lru_cache(maxsize=1)
def _load():
    import torch
    try:
        from . import _graph_trace as native
    except ImportError:
        return None, "native trace extension unavailable"
    if not hasattr(native, "callback") or not torch.version.cuda:
        return None, "native launch observer unavailable"
    root = Path(torch.__file__).resolve().parent
    if sys.platform == "win32":
        paths = sorted((root / "lib").glob("cupti64_*.dll"), reverse=True)
    else:
        major = torch.version.cuda.split(".")[0]
        paths = [root.parent / "nvidia" / folder / "lib" / ("libcupti.so." + major)
                 for folder in ("cuda_cupti", "cu" + major)]
        paths += ["libcupti.so." + major, "libcupti.so"]
    for path in paths:
        try:
            lib = c.CDLL(str(path))
            lib.cuptiSubscribe.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_void_p]
            lib.cuptiEnableCallback.argtypes = [c.c_uint, c.c_void_p, c.c_uint, c.c_uint]
            lib.cuptiUnsubscribe.argtypes = [c.c_void_p]
        except (OSError, AttributeError):
            continue
        return lib, native
    return None, "CUPTI unavailable"


@contextlib.contextmanager
def observe():
    """Subscribe for this warmup only. Never take over an existing profiler."""
    sample = [None]
    lib, native = _load()
    if lib is None:
        sample[0] = native
        yield sample
        return
    if not _lock.acquire(blocking=False):
        sample[0] = "another probe is active"
        yield sample
        return
    try:
        handle = c.c_void_p()
        status = lib.cuptiSubscribe(c.byref(handle), native.callback, None)
        if status:
            sample[0] = f"CUPTI subscription unavailable ({status})"
            yield sample
            return
        try:
            # Driver domain. Also subscribe to cooperative kernels and graph launches so
            # that these unsupported sequences cannot silently join a candidate group.
            for function in (307, 442, 652, 653, 477, 478, 480, 514, 515):
                status = lib.cuptiEnableCallback(1, handle, 1, function)
                if status:
                    sample[0] = f"CUPTI callback {function} unavailable ({status})"
                    yield sample
                    return
            native.begin()
            try:
                yield sample
            finally:
                sample[0] = native.finish() or "no launches or incomplete observation"
        finally:
            result = lib.cuptiUnsubscribe(handle)
            if result:
                sample[0] = f"CUPTI unsubscribe failed ({result})"
    finally:
        _lock.release()

