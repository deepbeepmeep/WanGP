# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Optional read-only Windows checkpoint backend (MMGP_MMAP_BACKEND=cpp).

Use ordinary private pages for a bounded set of live checkpoint views. Reuse an existing
view when a second consumer opens it. PyTorch references must keep their addresses valid,
so a live view is never evicted. Larger files retain the normal lazy mappings and can use
the same native reader for direct staging. Build with python -m mmgp.checkpoint_cache.
"""
import ctypes as C
import os
from pathlib import Path
import sys
import threading
import weakref

from tqdm import tqdm

_dll = Path(__file__).with_name("checkpoint_cache_win_amd64.dll")
_lock = threading.RLock()
_views = weakref.WeakValueDictionary()
_live = 0
_report = True
_lib = None
_sector = 4096


def build():
    import subprocess
    import tempfile
    from .allocator.build import _msvc_environment
    env, cl = _msvc_environment()
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([cl, "/nologo", "/std:c++17", "/O2", "/EHsc", "/MD", "/LD",
                        str(Path(__file__).with_suffix(".cpp")), f"/Fe{_dll}", "/link",
                        "/IMPLIB:checkpoint_cache.lib"], cwd=work, env=env, check=True)
    tqdm.write(f"Built {_dll}")


class _Request(C.Structure):
    _fields_ = [("file", C.c_void_p), ("dst", C.c_void_p), ("offset", C.c_uint64),
                ("required", C.c_uint64), ("capacity", C.c_uint64)]


def _warn(reason):
    global _report
    if _report:
        _report = False
        tqdm.write(f"[MMGP] Native checkpoint storage unavailable, using the standard reader: {reason}")


def _library():
    global _lib
    with _lock:
        if _lib is None:
            try:
                lib = C.CDLL(str(_dll))
                lib.checkpoint_read.argtypes = [C.POINTER(_Request), C.c_size_t, C.c_uint32, C.c_uint32]
                lib.checkpoint_open.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
                lib.checkpoint_view.argtypes = [C.c_void_p, C.c_uint64, C.c_uint64, C.POINTER(C.c_void_p)]
                lib.checkpoint_free.argtypes = lib.checkpoint_close.argtypes = [C.c_void_p]
                _lib = lib
            except (OSError, AttributeError) as error:
                _lib = False
                _warn(error)
        return _lib


def _check(error):
    if error:
        raise C.WinError(error)


def read(reads, plan, handle):
    """Direct reads into MMGP-owned sector-padded destinations, with no intermediate copy."""
    lib = _library()
    if not lib:
        return False
    batch = (_Request * len(reads))()
    for i, (dst, (path, offset), size) in enumerate(reads):
        lead = offset % _sector
        capacity = (lead + size + _sector - 1) // _sector * _sector
        batch[i] = _Request(handle(path, overlapped=True), dst - lead, offset - lead, size + lead, capacity)
    _check(lib.checkpoint_read(batch, len(batch), *plan))
    return True


def _release(lib, ptr, charge):
    global _live
    with _lock:
        if not lib.checkpoint_free(ptr):
            _live -= charge


def live_bytes():
    with _lock:
        return _live


def views(f, spans, *, dense=False):
    """Return read-only byte buffers for all spans of a file, or None before publishing any.
    Never put both eager and lazy views of a file in the same model load."""
    global _live
    if sys.platform != "win32" or not spans:
        return None
    import msvcrt
    import psutil
    from . import pinned, read_ahead
    if read_ahead.direct_mode() == "off":
        return None
    lib = _library()
    if not lib:
        return None
    info = os.fstat(f.fileno())
    if any(start < 0 or start + size > info.st_size or size <= 0 for start, size in spans):
        return None
    # Keep private allocations separate from reserved RAM. Leave room both for promises
    # already made by the planner and for normal system activity.
    ram = psutil.virtual_memory()
    ceiling = ram.total // 8 if dense else min(ram.total // 8, 8 << 30)
    try:
        cap = int(os.environ.get("MMGP_MMAP_CACHE_MB", ceiling >> 20)) << 20
    except ValueError:
        _warn("invalid MMGP_MMAP_CACHE_MB")
        return None
    identity = (os.path.normcase(os.path.abspath(f.name)), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    # Avoid loading the offload module just to open a standalone safetensors file.
    manager = sys.modules.get(__package__ + ".offload")
    pool = getattr(manager, "_pool", None)
    pending = pinned.promised() + (pool.reserved() if pool is not None else 0)
    floor = getattr(manager, "POOL_RAM_FLOOR", max(4 << 30, ram.total // 10))
    with _lock:
        current = [_views.get((identity, start, size)) for start, size in spans]
        if all(buf is not None for buf in current):
            return [memoryview(buf).cast("B").toreadonly() for buf in current]
        charges = [((start % _sector + n + _sector - 1) // _sector) * _sector for start, n in spans]
        needed = sum(n for n, buf in zip(charges, current) if buf is None)
        if needed > min(cap - _live, psutil.virtual_memory().available - floor - pending):
            return None
        file = C.c_void_p()
        try:
            _check(lib.checkpoint_open(msvcrt.get_osfhandle(f.fileno()), C.byref(file)))
            for i, (start, size) in enumerate(spans):
                if current[i] is not None:
                    continue
                lead = start % _sector
                ptr = C.c_void_p()
                _check(lib.checkpoint_view(file, start - lead, size + lead, C.byref(ptr)))
                try:
                    owner = (C.c_ubyte * size).from_address(ptr.value + lead)
                    weakref.finalize(owner, _release, lib, ptr, charges[i]).atexit = False
                except BaseException:
                    lib.checkpoint_free(ptr)
                    raise
                _live += charges[i]
                current[i] = _views[identity, start, size] = owner
            return [memoryview(buf).cast("B").toreadonly() for buf in current]
        except (OSError, MemoryError) as error:
            _warn(error)
            return None
        finally:
            if file:
                lib.checkpoint_close(file)


if __name__ == "__main__":
    build()
