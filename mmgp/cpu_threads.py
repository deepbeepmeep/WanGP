# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""PyTorch's CPU thread pool in a GPU program (a development tool, reported by the offload diagnostics). A CPU operation of POOL_GRAIN
elements or more runs on PyTorch's pool of threads (OpenMP, one per physical core), whose threads then spin a while for the next one
(Intel OpenMP: 200 ms): a small CPU operation repeated while the GPU works (a chunk of audio, a piece copied into RAM) keeps every core
busy for no work. Each thread that starts such an operation gets a pool of its own.

- usage(): the CPU time of the pool's threads since the previous call with the same key. On Windows they are the threads started in an
  OpenMP runtime; elsewhere, every thread Python did not start (OpenMP and BLAS pools, the driver's). MMGP_DIAGNOSTICS=1 reports it.
- MMGP_CPU_OPS=1: what wakes the pool. The importing thread and every thread started afterwards count the PyTorch operations that use the
  pool, by operation, Python call site and thread: CPU operations of POOL_GRAIN elements or more (SMALL_GRAIN for the operations PyTorch
  splits from fewer: indexing, gathers, sorts, scans, ranges and windows; views and random draws excepted), and
  transfers between the CPU and the GPU that PyTorch stages on the CPU first (a CPU side with gaps, another layout, another dtype). Every
  WATCH seconds the pool is busy, the console names that window's causes; the diagnostics report lists them since the previous report.
  A few microseconds per PyTorch operation: a debugging switch. Not seen: operations of threads started before mmgp's import or that
  override Thread.run, and OpenMP loops of compiled extensions (their pool time still shows in usage())."""
import collections
import os
import sys
import threading
import time
import traceback

import psutil
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from tqdm import tqdm

POOL_GRAIN = 32768  # at::internal::GRAIN_SIZE: an elementwise operation or a copy is split across the pool from this many elements
SMALL_GRAIN = 1024  # operations split by rows or with smaller grains (indexing, gathers, sorts, scans, arange and windows: 2048 elements)
SMALL_GRAIN_OPS = ("aten.index", "aten.index_put", "aten._index_put", "aten.nonzero", "aten.masked_select", "aten.masked_scatter", "aten.index_select",
                   "aten.embedding", "aten.gather", "aten.scatter", "aten.take", "aten.sort", "aten.topk", "aten.cumsum", "aten.cumprod", "aten.unique",
                   "aten._unique", "aten.bincount", "aten.histc", "aten.arange", "aten.linspace", "aten.logspace", "aten.hann_window", "aten.hamming_window",
                   "aten.blackman_window", "aten.bartlett_window", "aten.kaiser_window", "aten.cat", "aten.stack")
POOL_MODULES = ("libiomp5", "libgomp", "vcomp")  # the OpenMP runtimes (Intel's in PyTorch's Windows wheels, GNU's, Microsoft's)
WATCH = float(os.environ.get("MMGP_CPU_OPS_WATCH", "2"))  # seconds per console window
BUSY = 1.0  # cores of pool time per second from which a window or a report is flagged
QUIET = ("aten.empty", "aten.randn", "aten.rand", "aten.normal_", "aten.uniform_", "aten.is_pinned", "aten.set_", "aten.lift_fresh",
         "aten._local_scalar_dense", "aten.is_set_to")  # no work for the pool (allocations, serial random draws, queries)
TRANSFERS = ("aten._to_copy", "aten.copy_", "aten.to.")
_process = psutil.Process()
_lock = threading.Lock()
_pool = {}  # thread id -> whether it is a pool thread
_last = {}  # key -> (time, {thread id: CPU seconds}, process CPU seconds)
causes = collections.Counter()  # (cause, call site, thread) -> count since the last report
_window = collections.Counter()  # the same since the last console window
_examples = {}  # (cause, call site, thread) -> the shapes of one call
installed = False

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    _kernel32, _ntdll = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("ntdll")
    _kernel32.OpenThread.restype, _kernel32.OpenThread.argtypes = wintypes.HANDLE, [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.GetModuleHandleExW.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.HMODULE)]
    _kernel32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    _ntdll.NtQueryInformationThread.argtypes = [wintypes.HANDLE, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]

    def _is_pool(tid):
        handle = _kernel32.OpenThread(0x0040, False, tid)  # THREAD_QUERY_INFORMATION
        if not handle:
            return False
        start = ctypes.c_void_p()
        _ntdll.NtQueryInformationThread(handle, 9, ctypes.byref(start), ctypes.sizeof(start), None)  # ThreadQuerySetWin32StartAddress
        _kernel32.CloseHandle(handle)
        module, name = wintypes.HMODULE(), ctypes.create_unicode_buffer(260)
        if not start.value or not _kernel32.GetModuleHandleExW(6, start.value, ctypes.byref(module)):  # FROM_ADDRESS | UNCHANGED_REFCOUNT
            return False
        _kernel32.GetModuleFileNameW(module, name, 260)
        return any(runtime in os.path.basename(name.value).lower() for runtime in POOL_MODULES)
else:
    def _is_pool(tid):
        return tid not in {thread.native_id for thread in threading.enumerate()}


def _snapshot():
    times = _process.cpu_times()
    return time.perf_counter(), {thread.id: thread.user_time + thread.system_time for thread in _process.threads()}, times.user + times.system


_start = _snapshot()


def usage(key="report"):
    """(seconds, pool CPU seconds, pool threads, pool threads busy, process CPU seconds) since the previous call with this key (or mmgp's
    import)."""
    now = _snapshot()
    with _lock:
        then = _last.get(key, _start)
        _last[key] = now
    pool = []
    for tid, seconds in now[1].items():
        if tid not in _pool:
            _pool[tid] = _is_pool(tid)
        if _pool[tid]:
            pool.append(seconds - then[1].get(tid, 0.0))
    return now[0] - then[0], sum(pool), len(pool), sum(1 for seconds in pool if seconds > 0.01), now[2] - then[2]


def _internal(filename):
    return f"{os.sep}torch{os.sep}" in filename or "/torch/" in filename or filename == __file__


def _site():
    frames = [frame for frame in traceback.extract_stack(limit=30) if not _internal(frame.filename)]
    return " <- ".join(f"{os.path.basename(frame.filename)}:{frame.lineno} {frame.name}" for frame in frames[-3:][::-1])


def _cause(func, args, kwargs, out):
    name = str(func)
    if func.is_view or name.startswith(QUIET):
        return None
    tensors = [t for t in tree_leaves((args, kwargs, out)) if isinstance(t, torch.Tensor)]
    cpu = [t for t in tensors if t.device.type == "cpu"]
    if not cpu or max(t.numel() for t in cpu) < (SMALL_GRAIN if name.startswith(SMALL_GRAIN_OPS) else POOL_GRAIN):
        return None
    if len(cpu) == len(tensors):
        return name
    if not name.startswith(TRANSFERS):  # an operation on another device (a CPU scalar or index beside it)
        return None
    from .transfer import _dense
    source, other = max(cpu, key=lambda t: t.numel()), next(t for t in tensors if t.device.type != "cpu")
    if source.stride() == other.stride() and source.dtype == other.dtype and _dense(source):
        return None  # one copy of the whole range
    blocking = not (kwargs or {}).get("non_blocking", False) and not (len(args) > 2 and args[2] is True)
    # PyTorch makes the CPU side contiguous on the CPU, and converts dtypes on the CPU in a blocking copy (on the GPU otherwise)
    reason = "a CPU side with gaps or another layout" if not source.is_contiguous() else "a dtype conversion in a blocking copy" if source.dtype != other.dtype and blocking else None
    return None if reason is None else f"{name} staged on the CPU ({reason})"


class _Counter(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        cause = _cause(func, args, kwargs, out)
        if cause is not None:
            key = (cause, _site(), threading.current_thread().name)
            with _lock:
                causes[key] += 1
                _window[key] += 1
                if key not in _examples:
                    _examples[key] = ", ".join(f"{tuple(t.shape)} {str(t.dtype).replace('torch.', '')} {t.device.type}" for t in tree_leaves((args, out)) if isinstance(t, torch.Tensor))[:160]
        return out


def _text(key, count):
    cause, site, thread = key
    return f"{count}x {cause} [{_examples.get(key, '')}] at {site} (thread '{thread}')"


def _watch():
    usage("watch")
    while True:
        time.sleep(WATCH)
        seconds, pool, threads, busy, _ = usage("watch")
        with _lock:
            window = [_text(key, count) for key, count in _window.most_common(4)]
            _window.clear()
        if pool >= BUSY * seconds:
            tqdm.write(f"[CPU pool] {pool / seconds:.1f} cores in PyTorch's CPU threads over {seconds:.1f} s ({busy} of {threads} busy): " +
                       (" | ".join(window) if window else "no counted cause (a thread started before mmgp's import, or an extension's own OpenMP)"))


def install():
    """Counts the causes from now on (MMGP_CPU_OPS=1 does it at mmgp's import): in this thread and every thread started afterwards."""
    global installed
    if installed:
        return
    installed = True
    run = threading.Thread.run

    def counted_run(self):
        with _Counter():
            run(self)

    threading.Thread.run = counted_run
    _Counter().__enter__()
    threading.Thread(target=_watch, name="mmgp CPU pool watch", daemon=True).start()


def report():
    """Markdown lines and flags of the pool's use since the previous report."""
    seconds, pool, threads, _, process = usage("report")
    kind = "PyTorch's CPU pool" if sys.platform == "win32" else "threads Python did not start (CPU pools)"
    lines, flags = ["## CPU threads", f"- the process used {process / seconds:.2f} cores on average over {seconds:.1f} s, {kind} {pool / seconds:.2f} ({threads} threads)"], []
    with _lock:
        top = [(_text(key, count), count) for key, count in causes.most_common(12)]
        causes.clear()
        _examples.clear()
    if installed:
        lines += [f"  - {text}" for text, _ in top] or ["  - no counted cause"]
    if pool >= BUSY * seconds:
        flags.append(f"{kind} kept {pool / seconds:.1f} cores busy on average ({pool:.0f} CPU seconds in {seconds:.0f} s): " +
                     (top[0][0][:220] if top else "MMGP_CPU_OPS=1 names the causes" if not installed else "no counted cause"))
    lines.append("")
    return lines, flags
