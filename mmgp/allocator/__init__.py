# Copyright (c) 2024-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""MMGP Optimized VRAM Allocator for PyTorch: recycles more efficiently the VRAM no longer used (Windows and Linux, NVIDIA GPUs,
PyTorch 2.3+).

    from mmgp import allocator
    allocator.install()          # before anything initializes CUDA

install(spill=True) places what VRAM has no room for in system RAM instead of raising an out of memory error (slower). torch.cuda memory
statistics and empty_cache are answered by the allocator. set_pressure_callback, mark_reset / mark_peak, room and stats serve the automatic
VRAM preload; probe_reset / probe_peak measure a second phase apart from it, the weights of weight_allocations left out; other_programs tells the VRAM the other programs hold on the GPU; set_vram_limit emulates a smaller GPU for tests."""
import ctypes
import contextlib
import os
import platform
import sys
import threading

import torch

STATS = ("allocated", "reserved", "peak_allocated", "peak_reserved", "chunks", "cached_ranges", "stale_ranges", "live_large", "small_cached", "graph_pools", "spilled", "recoveries", "driver_spilled")
_LIBRARIES = {("win32", "amd64"): "vmm_alloc_win_amd64.dll", ("linux", "x86_64"): "vmm_alloc_linux_x86_64.so", ("linux", "aarch64"): "vmm_alloc_linux_aarch64.so"}
_CHECK_ERRORS = {
    1: "the NVIDIA driver library could not be loaded",
    2: "the NVIDIA driver is too old (CUDA 11.2 or newer is needed)",
    3: "the NVIDIA driver failed to initialize",
    4: "no CUDA device was found",
    5: "the GPU does not support CUDA virtual memory management",
    6: "the GPU does not support CUDA memory pools",
}
_lib = None
active = None  # "vmm" or "expandable" once installed
_PRESSURE_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_size_t, ctypes.c_int)
_OOM_ERROR_LIBRARIES = {("win32", "amd64"): "oom_error_win_amd64.dll", ("linux", "x86_64"): "oom_error_linux_x86_64.so"}
# PyTorch versions whose c10::Error (members, virtual functions, constructors) was checked identical to the headers the companion was built
# with (2.10): 2.6 to 2.14 and the development branch 2.15 of 2026-10. Before using another one, compare its c10/util/Exception.h.
OOM_ERROR_TORCH_VERSIONS = ((2, 6), (2, 15))
_oom_error = None  # the companion library, kept loaded while the allocator may call it
_pressure_callback = None  # the ctypes callback, kept alive while the library may call it
_warmup = threading.local()
_scratch = threading.local()
_warmup_callbacks = []


def library_path():
    name = _LIBRARIES.get((sys.platform, platform.machine().lower()))
    if name is None:
        raise RuntimeError(f"The mmgp VRAM allocator has no library for {sys.platform} {platform.machine()}.")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


def install(mode="vmm", large_mb=256, chunk_mb=32, spill=False):
    """Replaces PyTorch's CUDA allocator. Must run before CUDA is initialized: PyTorch cannot swap an allocator it has started.
    mode "vmm": this allocator (Windows and Linux); "expandable": PyTorch's own expandable segments (Linux only).
    spill (vmm): tensors that VRAM has no room for go to pinned system RAM, mapped into the GPU's address space and read
    over PCIe, instead of raising an out of memory error. Slow, but lets a generation slightly too large for the VRAM finish. When RAM
    is too short to pin them, the driver allocates them as for PyTorch's allocator (on Windows, in shared GPU memory)."""
    global _lib, active
    if active == mode:
        return
    if active is not None:
        raise RuntimeError(f"The {active} VRAM allocator is already installed.")
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("The mmgp VRAM allocator needs an NVIDIA GPU.")
    if torch.cuda.is_initialized():
        raise RuntimeError("The VRAM allocator must be installed before CUDA is initialized.")
    if mode == "expandable":
        if sys.platform == "win32":
            raise RuntimeError("PyTorch's expandable segments are not available on Windows: use mode='vmm'.")
        settings = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments" not in settings:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(filter(None, (settings, "expandable_segments:True")))
        active = mode
        return
    if mode != "vmm":
        raise ValueError(f"Unknown VRAM allocator mode {mode!r}: expected 'vmm' or 'expandable'.")
    path = library_path()
    if not os.path.isfile(path):
        raise RuntimeError(f"{os.path.basename(path)} is missing: build it with python -m mmgp.allocator.build")
    lib = ctypes.CDLL(path)
    lib.vmm_check.argtypes = (ctypes.c_int,)
    status = lib.vmm_check(0)  # driver API only: no CUDA context is created
    if status:
        raise RuntimeError(f"The mmgp VRAM allocator cannot be used: {_CHECK_ERRORS.get(status, f'error {status}')}.")
    allocator = torch.cuda.memory.CUDAPluggableAllocator(path, "vmm_alloc", "vmm_free")
    hooks = allocator._allocator
    address = lambda name: ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
    if not hasattr(hooks, "set_begin_allocate_to_pool"):  # the CUDA graph pool hooks of PyTorch 2.3+
        raise RuntimeError(f"The mmgp VRAM allocator requires PyTorch 2.3 or newer (installed: {torch.__version__}).")
    hooks.set_begin_allocate_to_pool(address("vmm_begin_allocate_to_pool"))
    hooks.set_end_allocate_to_pool_fn(address("vmm_end_allocate_to_pool"))
    hooks.set_release_pool(address("vmm_release_pool"))
    hooks.set_record_stream_fn(address("vmm_record_stream"))
    hooks.set_reset_fn(address("vmm_empty_cache"))  # every entry point (torch.cuda / torch.accelerator empty_cache) releases the cache
    torch.cuda.memory.change_current_allocator(allocator)
    lib.vmm_configure.argtypes = (ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int)
    lib.vmm_stats.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_int64))
    lib.vmm_reset_peaks.argtypes = (ctypes.c_int,)
    lib.vmm_set_pressure_callback.argtypes = (_PRESSURE_CALLBACK,)
    lib.vmm_set_vram_limit.argtypes = (ctypes.c_int64,)
    for name in ("vmm_mark_reset", "vmm_mark_peak", "vmm_probe_reset", "vmm_probe_peak", "vmm_work_reset", "vmm_work_peak", "vmm_probe_now", "vmm_weights", "vmm_room", "vmm_weights_scope"):
        getattr(lib, name).argtypes = (ctypes.c_int,)
    lib.vmm_mark_peak.restype = lib.vmm_probe_peak.restype = lib.vmm_work_peak.restype = lib.vmm_probe_now.restype = lib.vmm_weights.restype = lib.vmm_room.restype = ctypes.c_int64
    lib.vmm_weights_scope.restype = ctypes.c_int
    lib.vmm_gpu_memory.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_int64))
    lib.vmm_configure(large_mb << 20, chunk_mb << 20, 3 if spill else 0)  # spill modes: pinned system RAM, then the driver's allocation
    lib.vmm_set_oom_thrower.argtypes = (ctypes.c_void_p,)
    lib.vmm_set_ram_release.argtypes = (ctypes.c_void_p,)
    lib.vmm_begin_warmup.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_void_p)
    lib.vmm_begin_warmup.restype = ctypes.c_ulonglong
    lib.vmm_end_warmup.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_ulonglong)
    lib.vmm_pause_warmup.argtypes = (ctypes.c_int,)
    lib.vmm_pause_warmup.restype = ctypes.c_int
    lib.vmm_drop_captures.argtypes = (ctypes.c_int, ctypes.c_ulonglong)
    lib.vmm_capture_spill_later.argtypes = (ctypes.c_int,)
    lib.vmm_capture_spill_later.restype = ctypes.c_int
    lib.vmm_capture_running.argtypes = ()
    lib.vmm_capture_running.restype = ctypes.c_int
    lib.vmm_last_oom.argtypes = (ctypes.c_int,)
    lib.vmm_last_oom.restype = ctypes.c_int64
    lib.vmm_prepare_reuse.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
    lib.vmm_prepare_reuse.restype = ctypes.c_int
    lib.vmm_lifetime_wrap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    lib.vmm_lifetime_wrap.restype = ctypes.c_void_p
    lib.vmm_lifetime_end.argtypes = (ctypes.c_void_p,)
    lib.vmm_lifetime_end.restype = ctypes.c_int
    lib.vmm_lifetime_available.argtypes = (ctypes.c_void_p, ctypes.c_int)
    lib.vmm_lifetime_available.restype = ctypes.c_int
    lib.vmm_lifetime_discard.argtypes = (ctypes.c_void_p,)
    lib.vmm_output_plan_begin.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong)
    lib.vmm_output_plan_begin.restype = ctypes.c_void_p
    lib.vmm_output_plan_pause.argtypes = ()
    lib.vmm_output_plan_bind.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    lib.vmm_output_plan_bind_to.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    lib.vmm_output_plan_capture.argtypes = (ctypes.c_void_p,)
    lib.vmm_output_plan_finish.argtypes = (ctypes.c_void_p,)
    lib.vmm_output_plan_finish.restype = ctypes.c_int
    lib.vmm_output_plan_delete.argtypes = (ctypes.c_void_p,)
    lib.vmm_same_graph_storage.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
    lib.vmm_same_graph_storage.restype = ctypes.c_int
    lib.vmm_graph_storage_overlaps.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
    lib.vmm_graph_storage_overlaps.restype = ctypes.c_int
    lib.vmm_pool_live.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong)
    if hasattr(lib, "vmm_scratch_pools"):
        lib.vmm_scratch_pools.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong), ctypes.c_size_t)
        lib.vmm_scratch_pools.restype = None
    lib.vmm_pool_blocks.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_int64), ctypes.c_int64)
    lib.vmm_pool_blocks.restype = ctypes.c_int64
    lib.vmm_held_alloc.argtypes = (ctypes.c_size_t, ctypes.c_int, ctypes.c_int)
    lib.vmm_held_alloc.restype = ctypes.c_void_p
    for name in ("vmm_held_suspend", "vmm_held_resume", "vmm_held_mapped"):
        getattr(lib, name).argtypes = (ctypes.c_void_p, ctypes.c_int)
        getattr(lib, name).restype = ctypes.c_int
    lib.vmm_held_free.argtypes = (ctypes.c_void_p, ctypes.c_int)
    lib.vmm_pool_live.restype = ctypes.c_int64
    lib.vmm_in_pool.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong)
    lib.vmm_in_pool.restype = ctypes.c_int
    if hasattr(lib, "vmm_adopt_input"):
        lib.vmm_adopt_input.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_void_p)
        lib.vmm_adopt_input.restype = ctypes.c_int
    lib.vmm_storage_shared.argtypes = (ctypes.c_void_p, ctypes.c_int)
    lib.vmm_storage_shared.restype = ctypes.c_int
    lib.vmm_long_lived.argtypes = (ctypes.c_int,)
    lib.vmm_long_lived.restype = ctypes.c_int
    lib.vmm_graph_pools.argtypes = (ctypes.c_int,)
    lib.vmm_pool_weights.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong)
    lib.vmm_pool_suspend.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong)
    lib.vmm_pool_suspend.restype = ctypes.c_int
    lib.vmm_pool_resume.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong, ctypes.c_void_p)
    lib.vmm_pool_resume.restype = ctypes.c_int
    lib.vmm_pool_trim.argtypes = (ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong)
    lib.vmm_graph_pools.restype = ctypes.c_int64
    _install_oom_error(lib)
    _lib, active = lib, mode
    _redirect_torch_memory_functions()
    from .. import virtual_gpu
    if virtual_gpu.state:  # an emulated smaller card: what it leaves the process
        set_vram_limit(virtual_gpu.state["limit"])
    from . import ram
    ram._link_vram_allocator()  # the RAM allocator, when installed first, gives its cache back before a spill is refused
    if os.environ.get("MMGP_VRAM_CHUNK_LOG"):
        from . import debug
        debug.start_chunk_log(os.environ["MMGP_VRAM_CHUNK_LOG"], [int(size) for size in os.environ.get("MMGP_VRAM_WATCH_SIZES", "").split(",") if size])


def _install_oom_error(lib):
    """Failed allocations raise PyTorch's own out of memory error when the companion library suits this PyTorch, a RuntimeError with the same
    message otherwise (said once)."""
    global _oom_error
    version = tuple(int(part) for part in torch.__version__.split(".")[:2])
    name = _OOM_ERROR_LIBRARIES.get((sys.platform, platform.machine().lower()))
    path = None if name is None else os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not OOM_ERROR_TORCH_VERSIONS[0] <= version <= OOM_ERROR_TORCH_VERSIONS[1]:
        reason = f"PyTorch {torch.__version__} is not among the versions checked for its companion library (2.6 to 2.15)"
    elif sys.platform.startswith("linux") and not torch.compiled_with_cxx11_abi():
        reason = "this PyTorch build uses the old C++ ABI"
    elif path is None or not os.path.isfile(path):
        reason = f"its companion library {name or ''} is missing"
    else:
        try:
            _oom_error = ctypes.CDLL(path)
        except OSError as error:
            reason = f"its companion library could not be loaded ({error})"
        else:
            lib.vmm_set_oom_thrower(ctypes.cast(_oom_error.mmgp_throw_out_of_memory, ctypes.c_void_p))
            return
    print(f"[mmgp] VRAM allocator: out of memory errors are raised as RuntimeError, not torch.OutOfMemoryError: {reason}")


def _device_index(device=None):
    return torch.cuda.current_device() if device is None else torch.cuda._get_device_index(device, optional=True)


def before_graph_warmup(callback, remove=False):
    """callback() runs before each graph warmup, outside it. The warmup runs eagerly and may make room as any call does (its allocations call
    the pressure callback), its capture cannot: memory the callback makes room for ahead (an expert cache's copies) is not taken from it."""
    _warmup_callbacks.remove(callback) if remove else _warmup_callbacks.append(callback)


@contextlib.contextmanager
def graph_warmup(pool):
    """Run warmup on the graph's storage, including its capture. Native allocation paths outside this scope are unchanged."""
    if active != "vmm":
        yield
        return
    if not getattr(_warmup, "depth", 0):
        for callback in _warmup_callbacks:
            callback()
    device = torch.cuda.current_device()
    stream = torch.cuda.current_stream(device)
    token = _lib.vmm_begin_warmup(device, *pool, stream.cuda_stream)
    _warmup.depth = getattr(_warmup, "depth", 0) + 1
    tokens = _warmup.__dict__.setdefault("tokens", [])
    tokens.append((device, token))
    try:
        yield
    finally:
        tokens.pop()
        _warmup.depth -= 1
        _lib.vmm_end_warmup(device, *pool, token)


@contextlib.contextmanager
def capture_spill_later():
    """This thread's captures do not spill into system RAM (spill mode): one that runs short fails instead, so that memory is freed and it is
    made again; a graph whose scratch lies in system RAM reads it over the bus at every replay, slower than streaming a block of weights."""
    if active != "vmm":
        yield
        return
    previous = _lib.vmm_capture_spill_later(1)
    try:
        yield
    finally:
        _lib.vmm_capture_spill_later(previous)


def capture_running():
    """Whether a CUDA graph capture records on some device: memory can then be neither recovered nor released (a warmup alone runs eagerly)."""
    return active == "vmm" and bool(_lib.vmm_capture_running())


def last_oom(device=None):
    """The size in bytes of the last allocation that failed on the device, 0 if none."""
    return _lib.vmm_last_oom(_device_index(device)) if active == "vmm" else 0


def end_failed_captures():
    """After a capture that failed inside this thread's graph warmup: the allocator forgets what that capture left open (PyTorch does not end its
    allocation to the pool when the capture was invalidated), so that the warmup recovers and releases memory again before its next attempt."""
    tokens = getattr(_warmup, "tokens", None)
    if active == "vmm" and tokens:
        _lib.vmm_drop_captures(*tokens[-1])


_lasting_pools = {}  # device index -> pools of graphs kept for the process that hold no buffer and run no library (lasting_pool)


def no_graphs(device=None):
    """No CUDA graph exists on this device but those kept for the process (lasting_pool): each one holds its pool. Only this allocator
    knows, so False under any other."""
    index = _device_index(device)
    return active == "vmm" and _lib.vmm_graph_pools(index) <= _lasting_pools.get(index, 0)


def lasting_pool(device=None):
    """A graph kept for the whole process that holds no buffer in its pool and runs no library (no workspace at a captured address), e.g.
    cuda_graphs.anchor_generator_state's: no_graphs leaves its pool out, or the releases waiting for no graph would never come."""
    index = _device_index(device)
    _lasting_pools[index] = _lasting_pools.get(index, 0) + 1


def pool_live(pool, device=None):
    """Number of allocations alive in a graph pool."""
    return _lib.vmm_pool_live(_device_index(device), *pool)


@contextlib.contextmanager
def scratch_pools(pools):
    """Offer idle graph arenas to scratch_empty on this thread and stream. The caller serializes their replays with the stage."""
    previous = getattr(_scratch, "targets", None)
    _scratch.targets = None
    try:
        if pools and active == "vmm" and hasattr(_lib, "vmm_scratch_pools"):
            device = torch.cuda.current_device()
            ids = (ctypes.c_ulonglong * (2 * len(pools)))(*(part for pool in pools for part in pool))
            _scratch.targets = device, torch.cuda.current_stream(device).cuda_stream, ids, len(pools)
        yield
    finally:
        _scratch.targets = previous


def scratch_empty(*args, **kwargs):
    """torch.empty for a disposable activation. Only a declared scratch stage can borrow memory. No cache or return value may retain it."""
    targets = getattr(_scratch, "targets", None)
    if targets is None:
        return torch.empty(*args, **kwargs)
    try:
        _lib.vmm_scratch_pools(*targets)
        return torch.empty(*args, **kwargs)
    finally:
        _lib.vmm_scratch_pools(-1, None, None, 0)


@contextlib.contextmanager
def pool_allocations(pool, weights=False):
    """This thread's allocations on the current stream go to a graph pool (one that suspend_pool can make idle, its addresses kept), e.g. the
    buffers of model weights that CUDA graphs kept between generations read (weights: they count as weights, see weight_allocations)."""
    if active != "vmm" or pool is None:
        yield
        return
    device = torch.cuda.current_device()
    if weights:
        _lib.vmm_pool_weights(device, *pool)
    token = _lib.vmm_begin_warmup(device, *pool, torch.cuda.current_stream(device).cuda_stream)
    try:
        yield
    finally:
        _lib.vmm_end_warmup(device, *pool, token)


class _HeldBuffer:
    """The memory of a held buffer, for torch.as_tensor (__cuda_array_interface__): freed with the last tensor that uses it."""

    def __init__(self, pointer, nbytes, device):
        self.pointer, self.device = pointer, device
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (pointer, False), "version": 3, "strides": None, "stream": None}

    def __del__(self):
        if _lib is not None:
            _lib.vmm_held_free(self.pointer, self.device)


def held_empty(nbytes, device=None, weight=False):
    """A uint8 CUDA tensor of nbytes on a held buffer (VMM allocator): its addresses stay for the tensor's life, its VRAM can be given back
    (suspend_held) and mapped again at the same addresses (resume_held), so that CUDA graphs reading it replay. weight: counted in the
    models' weights. None without the VMM allocator."""
    if active != "vmm":
        return None
    device = _device_index(device)
    pointer = _lib.vmm_held_alloc(nbytes, device, int(weight))
    if not pointer:
        raise torch.OutOfMemoryError(f"CUDA out of memory: the VMM allocator found no room for a held buffer of {nbytes / 2**20:.1f} MiB.")
    return torch.as_tensor(_HeldBuffer(pointer, nbytes, device), device=torch.device("cuda", device))


class _DeviceMemory:
    """A CUDA allocation at a raw address, for torch.as_tensor (__cuda_array_interface__); it owns nothing."""

    def __init__(self, pointer, nbytes):
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (pointer, False), "version": 3, "strides": None, "stream": None}


def save_pool(pool, device=None):
    """The contents of the live allocations of a pool, copied to RAM (after the work queued on the current stream), for restore_pool once
    it is suspended and resumed: [(address, RAM copy)]."""
    if active != "vmm" or pool is None:
        return []
    device = _device_index(device)
    count = _lib.vmm_pool_blocks(device, *pool, None, None, 0)
    addresses, sizes = (ctypes.c_ulonglong * count)(), (ctypes.c_int64 * count)()
    count = _lib.vmm_pool_blocks(device, *pool, addresses, sizes, count)
    saved = [(address, torch.empty(size, device="cpu", dtype=torch.uint8)) for address, size in zip(addresses[:count], sizes[:count]) if size > 0]
    _copy_pool(saved, device, to_ram=True)
    return saved


def restore_pool(saved, device=None):
    """Copies the contents save_pool took back to their allocations, on the current stream."""
    _copy_pool(saved, device, to_ram=False)


def _copy_pool(saved, device, to_ram):
    from .. import transfer
    device = torch.device("cuda", _device_index(device))
    pairs = [(torch.as_tensor(_DeviceMemory(address, contents.numel()), device=device), contents) for address, contents in saved]
    transfer.pause_copy(pairs, to_ram=to_ram)


def _held_pointer(tensor):
    return tensor.untyped_storage().data_ptr()


def suspend_held(tensor):
    """The VRAM of the held buffer of tensor goes back to the driver (after the work queued on the device), its addresses kept; its contents
    are lost. False when tensor is not on a held buffer."""
    return active == "vmm" and bool(_lib.vmm_held_suspend(_held_pointer(tensor), tensor.device.index))


def resume_held(tensor):
    """The held buffer of tensor gets VRAM again at its addresses (after the recoveries of an allocation); its contents are undefined. False
    when VRAM has no room for it."""
    return bool(_lib.vmm_held_resume(_held_pointer(tensor), tensor.device.index))


def held_mapped(tensor):
    """True if tensor is on a held buffer that has its VRAM, False if suspended, None if it is not on a held buffer."""
    state = _lib.vmm_held_mapped(_held_pointer(tensor), tensor.device.index) if active == "vmm" else -1
    return None if state < 0 else bool(state)


def suspend_pool(pool, device=None):
    """An idle graph pool gives its VRAM back to the driver and keeps its addresses, so that its graphs can replay later (resume_pool). Waits for
    the work queued on the device. False when the pool cannot be suspended (another allocator, a capture running)."""
    return active == "vmm" and bool(_lib.vmm_pool_suspend(_device_index(device), *pool))


def resume_pool(pool, device=None):
    """A suspended graph pool gets VRAM again at the addresses of its graphs (after the recoveries of an allocation), on the current stream; an
    allocation to the pool resumes it as well. False when VRAM has no room for it, or when the pool was released while suspended (its last
    allocation freed and no graph using it: its addresses are gone, so contents saved before cannot be restored)."""
    device = _device_index(device)
    return active != "vmm" or bool(_lib.vmm_pool_resume(device, *pool, torch.cuda.current_stream(device).cuda_stream))


def alias_capture_stream(body, outer):
    """While a graph loop's body is recorded on stream `body` (mmgp.graph_loop.loop), its allocations in the capture's pool are those of the
    capture stream `outer`: they reuse the memory that stream freed before the loop, and leave theirs to it (the loop's node runs between
    the capture's nodes before and after it). outer None ends it. A no-op with another allocator or an older library."""
    if active == "vmm" and hasattr(_lib, "vmm_alias_capture_stream"):
        _lib.vmm_alias_capture_stream(ctypes.c_void_p(body.cuda_stream), ctypes.c_void_p(None if outer is None else outer.cuda_stream))


def trim_pool(pool, device=None):
    """A pool of weights (pool_allocations(pool, weights=True)) gives the VRAM of its freed buffers back to the driver, after a device
    synchronization when it holds memory (a suspended pool's freed buffers only lose their addresses). Nothing while a capture records."""
    if active == "vmm":
        _lib.vmm_pool_trim(_device_index(device), *pool)


def in_pool(tensor, pool):
    """Whether the storage of tensor is an allocation of this graph pool."""
    return bool(_lib.vmm_in_pool(tensor.untyped_storage().data_ptr(), tensor.device.index, *pool))


def _adopt_input(tensor, pool):
    """Move an exclusive, whole VMM allocation to a new graph input at its original address."""
    adopt = getattr(_lib, "vmm_adopt_input", None)
    if adopt is None:
        return False
    return bool(adopt(tensor.data_ptr(), tensor.numel() * tensor.element_size(), tensor.device.index,
                      *pool, torch.cuda.current_stream(tensor.device).cuda_stream))


def in_graph_warmup():
    return getattr(_warmup, "depth", 0) > 0


def owns_tensor(tensor):
    return active == "vmm" and bool(_lib.vmm_prepare_reuse(tensor.untyped_storage().data_ptr(), None, 0))


def prepare_reuse(tensor):
    """Order reuse of an adopted live buffer after its recorded consumers, without waiting on the CPU."""
    stream = torch.cuda.current_stream(tensor.device)
    if not _lib.vmm_prepare_reuse(tensor.untyped_storage().data_ptr(), stream.cuda_stream, 1):
        raise RuntimeError("CUDA graph tried to reuse a buffer no longer owned by the MMGP allocator")


_capsule_get = ctypes.pythonapi.PyCapsule_GetPointer
_capsule_get.argtypes = (ctypes.py_object, ctypes.c_char_p)
_capsule_get.restype = ctypes.c_void_p
_capsule_name = ctypes.pythonapi.PyCapsule_SetName
_capsule_name.argtypes = (ctypes.py_object, ctypes.c_char_p)
_capsule_name.restype = ctypes.c_int
_capsule_new = ctypes.pythonapi.PyCapsule_New
_capsule_new.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)
_capsule_new.restype = ctypes.py_object
_capsule_valid = ctypes.pythonapi.PyCapsule_IsValid
_capsule_valid.argtypes = (ctypes.py_object, ctypes.c_char_p)
_capsule_valid.restype = ctypes.c_int


def lifetime_available(tensor):
    """Other-stream consumers keep their input protected instead of adding a dependency for memory reuse."""
    return bool(_lib.vmm_lifetime_available(tensor.untyped_storage().data_ptr(), tensor.device.index))


def lifetime_view(tensor):
    """An execution-owned view; native storage destruction detects the last alias without Python dispatch hooks."""
    if active != "vmm":
        return tensor, None
    capsule = torch.utils.dlpack.to_dlpack(tensor)
    token = _lib.vmm_lifetime_wrap(_capsule_get(capsule, b"dltensor"), tensor.numel() * tensor.element_size())
    if token is None:
        return tensor, None
    _capsule_name(capsule, b"used_dltensor")  # ownership passes to the wrapping DLPack storage
    wrapped = _capsule_new(token, b"dltensor", None)
    try:
        with torch.inference_mode(False):
            view = torch.utils.dlpack.from_dlpack(wrapped)
    except BaseException:
        _lib.vmm_lifetime_end(token)
        if _capsule_valid(wrapped, b"dltensor"):
            _lib.vmm_lifetime_discard(token)
        raise
    return view, token


def end_lifetime(token):
    return bool(_lib.vmm_lifetime_end(token))


class OutputPlan:
    """Bind eligible captured outputs to warmup storage at their observed allocation, without a GPU copy."""
    def __init__(self, pool):
        self.token = _lib.vmm_output_plan_begin(torch.cuda.current_device(), *pool) if active == "vmm" else None

    def pause(self):
        if self.token is not None:
            _lib.vmm_output_plan_pause()

    def bind(self, tensor):
        if self.token is not None:
            _lib.vmm_output_plan_bind(self.token, tensor.untyped_storage().data_ptr())

    def bind_to(self, warmup_pointer, target):
        """The capture's allocation of the warmup output that was at warmup_pointer is made on target's memory (a buffer of the pool of
        the same size, that the output goes to)."""
        if self.token is not None:
            _lib.vmm_output_plan_bind_to(self.token, warmup_pointer, target.untyped_storage().data_ptr())

    def capture(self):
        if self.token is not None:
            _lib.vmm_output_plan_capture(self.token)

    def finish(self):
        return self.token is None or bool(_lib.vmm_output_plan_finish(self.token))

    def close(self):
        if self.token is not None:
            self.pause()
            _lib.vmm_output_plan_delete(self.token)
            self.token = None


def graph_storage_overlaps(first, second):
    """Capture planning only: escaped outputs must not alias physical pages loaned by static inputs."""
    return (active == "vmm" and first.is_cuda and first.device == second.device and
            bool(_lib.vmm_graph_storage_overlaps(first.untyped_storage().data_ptr(), second.untyped_storage().data_ptr(), first.device.index)))


def storage_shared(tensor):
    """Whether a chunk this tensor lent during a call (an output plan, a lifetime view) came back with memory allocated meanwhile still on it."""
    return active == "vmm" and tensor.is_cuda and bool(_lib.vmm_storage_shared(tensor.untyped_storage().data_ptr(), tensor.device.index))


def same_graph_storage(first, second):
    return (active == "vmm" and first.is_cuda and first.device == second.device and first.storage_offset() == second.storage_offset() == 0 and
            first.shape == second.shape and first.stride() == second.stride() and first.dtype == second.dtype and
            bool(_lib.vmm_same_graph_storage(first.data_ptr(), second.data_ptr(), first.device.index)))


@contextlib.contextmanager
def normal_allocations():
    """Persistent warmup caches need independent storage: earlier graphs can overwrite their pool's scratch on replay."""
    if not in_graph_warmup():
        yield
        return
    previous = _lib.vmm_pause_warmup(1)
    try:
        yield
    finally:
        _lib.vmm_pause_warmup(previous)


@contextlib.contextmanager
def long_lived_allocations():
    """For a small allocation that stays, whichever stream asks for it (a library's workspace): it goes among the default stream's memory, whose
    chunks other tensors use too, rather than taking a whole chunk in that stream's pool. What it frees must have nothing in flight."""
    if active != "vmm":
        yield
        return
    previous = _lib.vmm_long_lived(1)
    try:
        yield
    finally:
        _lib.vmm_long_lived(previous)


def stats(device=None):
    out = (ctypes.c_int64 * len(STATS))()
    _lib.vmm_stats(_device_index(device), out)
    return dict(zip(STATS, out))


RANGE_STATS = ("created", "created_bytes", "reserve_us", "reused", "released", "unmapped", "unmap_us", "free_ranges", "free_bytes", "unmaps_pending", "budget")


def range_stats(device=None):
    """The address ranges of the tensors of 256 MiB and more since the library loaded: `created` (reserved anew, `created_bytes` of
    addresses, `reserve_us` microseconds spent reserving and mapping them in the allocating threads), `reused` as they were, `released`
    beyond the `budget` of free ranges a pool keeps (-1: none); `unmapped`: the ranges the background thread unmapped, in
    `unmap_us` microseconds; now: `free_ranges` holding `free_bytes` of addresses, `unmaps_pending`. None with another allocator or an
    older library."""
    if active != "vmm" or not hasattr(_lib, "vmm_range_stats"):
        return None
    out = (ctypes.c_int64 * len(RANGE_STATS))()
    _lib.vmm_range_stats(_device_index(device), out)
    return dict(zip(RANGE_STATS, out))


def set_pressure_callback(fn):
    """fn(size, device) -> bytes it freed, None removes it. Called when an allocation finds the VRAM short, before it fails (or spills),
    from the allocating thread without the allocator's lock: fn may free tensors, then the allocation is tried again."""
    global _pressure_callback
    _pressure_callback = None if fn is None else _PRESSURE_CALLBACK(lambda size, device: int(fn(size, device)))
    _lib.vmm_set_pressure_callback(_pressure_callback or _PRESSURE_CALLBACK())  # a prototype called without argument is a null pointer


def set_vram_limit(nbytes):
    """The VRAM this process may reserve on each device (0: no limit but the GPU's): emulates a smaller GPU, for tests. Unlike another process
    holding VRAM, which Windows pages out of the GPU while it is idle, it is a hard limit: allocations beyond it fail as they would on that GPU."""
    _lib.vmm_set_vram_limit(int(nbytes))


def mark_reset(device=None):
    """Starts a phase whose peak of allocated memory mark_peak returns (torch.cuda.reset_peak_memory_stats does not reset it)."""
    _lib.vmm_mark_reset(_device_index(device))


def mark_peak(device=None):
    return _lib.vmm_mark_peak(_device_index(device))


def probe_reset(device=None):
    """Starts a phase whose peak of allocated memory probe_peak returns, the models' weights left out (weight_allocations): a second
    phase, independent of mark_reset's (the automatic preload and the state rings use that one), for code measuring its own phases (the
    attention kit's Head Split) whatever weights are loaded meanwhile."""
    _lib.vmm_probe_reset(_device_index(device))


def probe_peak(device=None):
    return _lib.vmm_probe_peak(_device_index(device))


def work_reset(device=None):
    """Starts a phase whose peak of allocated memory work_peak returns, the weights left out as by probe_peak: a third phase, independent of
    mark_reset's and probe_reset's, the working memory of the model a shared-memory GPU runs (offload._fill_vram's free VRAM)."""
    _lib.vmm_work_reset(_device_index(device))


def work_peak(device=None):
    return _lib.vmm_work_peak(_device_index(device))


def probe_now(device=None):
    """The allocated memory but the weights, as probe_peak counts it."""
    return _lib.vmm_probe_now(_device_index(device))


def weights(device=None):
    """VRAM held by the allocations made in weight_allocations scopes (0 with another allocator)."""
    return _lib.vmm_weights(_device_index(device)) if active == "vmm" else 0


@contextlib.contextmanager
def weight_allocations():
    """For the model weights this thread moves to the GPU (MMGP's loads): counted apart, so that probe_peak / probe_now measure the
    other allocations whatever weights are loaded or released between them. Graph pools' allocations count as weights only in a pool of weights (pool_allocations)."""
    if active != "vmm":
        yield
        return
    previous = _lib.vmm_weights_scope(1)
    try:
        yield
    finally:
        _lib.vmm_weights_scope(previous)


def room(device=None):
    """VRAM the allocator may still take, in bytes: this process' free budget (DXGI on Windows, the driver's free memory elsewhere), or NVML's
    free memory of the whole GPU if smaller."""
    return _lib.vmm_room(_device_index(device))


def other_programs(device=None):
    """VRAM the other programs hold on the GPU (the desktop, browsers, overlays, another WanGP), in bytes, read now: what NVML counts on the
    whole GPU less this process' own (on Windows what DXGI counts for it, its CUDA context included; elsewhere the allocator's reservations,
    so that its CUDA context counts among the others). On an emulated card (virtual_gpu), what they take of that card. None when unknown:
    another allocator, no allocation made on the device yet, or no NVML."""
    if active != "vmm":
        return None
    out = (ctypes.c_int64 * 3)()
    if not _lib.vmm_gpu_memory(_device_index(device), out):
        return None
    total, free, own = out
    return max(0, min(total, torch.cuda.mem_get_info(device)[1]) - free - own)


def _redirect_torch_memory_functions():
    # PyTorch's memory statistics do not reach a pluggable allocator: they are answered by this one
    def memory_allocated(device=None):
        return stats(device)["allocated"]

    def memory_reserved(device=None):
        return stats(device)["reserved"]

    def max_memory_allocated(device=None):
        return stats(device)["peak_allocated"]

    def max_memory_reserved(device=None):
        return stats(device)["peak_reserved"]

    def reset_peak_memory_stats(device=None):
        _lib.vmm_reset_peaks(_device_index(device))

    def memory_stats(device=None):
        s = stats(device)
        return {"allocated_bytes.all.current": s["allocated"], "allocated_bytes.all.peak": s["peak_allocated"],
                "reserved_bytes.all.current": s["reserved"], "reserved_bytes.all.peak": s["peak_reserved"], "num_alloc_retries": 0}

    driver_mem_get_info = torch.cuda.memory.mem_get_info

    def mem_get_info(device=None):  # free: the room of this allocator (the driver's figure misses VRAM on Windows, see room_now), total: the driver's
        return room(device), driver_mem_get_info(device)[1]

    for module in (torch.cuda, torch.cuda.memory):
        for fn in (memory_allocated, memory_reserved, max_memory_allocated, max_memory_reserved, reset_peak_memory_stats, memory_stats, mem_get_info):
            setattr(module, fn.__name__, fn)
