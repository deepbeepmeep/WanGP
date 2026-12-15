"""Automatic CUDA graphs of the blocks of the towers (the repeated layers of a transformer): the host work of a block call (Python,
kernel launches) is recorded once and replayed, for models whose steps are short enough for the host to be the bottleneck.

Inside `scope()` (the denoising loop of a model; elsewhere blocks run as usual), each call of a block is keyed by the tensor objects of
its weights, its active LoRAs and their scalings, the shapes of its tensor arguments and extra inputs, its other arguments and the
registered global keys: the first call of a key runs eagerly (it compiles and tunes the kernels, makes the caches of the weights), then
is captured into a CUDA graph that the next calls replay. Blocks run eagerly, without captures, while the placement of their weights is not
settled (`ready()` False: e.g. an automatic preload measuring a new workload, which keeps other blocks in VRAM at the next step). A block thus has a graph per location of its weights (kept in VRAM, or each
slot of the swapped blocks), and a model loaded again captures its graphs again. The tensor arguments, extra inputs (tensors that come
and go with a block, e.g. its LoRA copies) and outputs go through static buffers shared by the graphs, the arguments a block modifies in
place are copied back when needed, and an output that is an argument is that argument. A block keeps its `MAX_KEYS` most recently used graphs (a new
resolution replaces them); all the graphs go with the model or `invalidate()`, except those of the `GRAPH_CACHE` passes used last, which
stay while the model's blocks are unloaded between generations (their pool's VRAM given back) and replay when the weights come back at the
same addresses. With MMGP's VMM allocator, eager preparation and capture
share a pool. Suitable live arguments and first-call outputs supply the static storage; retained caller outputs are protected before
another call can overwrite them. A large argument that only its caller holds (a tower's hidden state, new at each step) moves into its
static buffer instead of being copied there: the caller's tensor takes the buffer's storage and frees its own, so the graphs keep no
second copy of it and the next blocks copy nothing; while the caller holds it, other calls use another buffer. Eager stages beside the
blocks (input preparation, output head) can run on the pool's idle memory with `pooled()`. Graph warmup is scoped to its manager's pool.
A consumed single-tensor list can transfer its input's execution lifetime: after its last execution view dies, later temporaries may use
its physical pages while every graph address stays fixed. Caller references, storage aliases and recorded stream consumers prevent this
transfer. Large outputs can reuse their warmup storage at the corresponding captured allocation; a changed allocation trace is recaptured
without that output plan. These plans add no replay-time mapping or synchronization, and do not participate in ordinary, non-graph
allocation.

Contract of a block call in a scope: the block reads only its weights, its tensor arguments (in lists, tuples, dicts and dataclasses),
the state registered for its model (register_state) and tensors it creates; its effects are its outputs and in-place updates of its
tensor arguments or of that state (Python side effects are not replayed, and the capture runs the Python of the block once more); no
synchronization or CPU round trip. The capture checks the reads and raises an error naming any other tensor.

A model's own loop over a tower (run_blocks) replays each run of consecutive blocks kept in VRAM as one graph, while the blocks streamed
in between go through the hooks that transfer them.
"""
import contextlib
import ctypes
import dataclasses
import enum
import inspect
import math
import os
import sys
import types
import threading
import time
import traceback
import weakref

import torch
from tqdm import tqdm
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode
from . import diagnostics, graph_loop, memory_pressure, runtime

MAX_KEYS = 8  # graphs kept per block, the least recently used dropped first: weight locations, CFG branches of other lengths, resolutions
# Graphs kept between generations: the number of generation settings whose graphs a model keeps when its blocks unload, the most recently
# used ones (a setting: the passes of the blocks between two loads, each the shape of the largest block argument, e.g. a resolution, a
# stage, a guidance branch); 0 captures them again at each generation. A kept graph replays
# when its block's weights are the same tensor objects at the same addresses: MMGP then keeps, in a pool of the model's weights (see
# offload), the VRAM slots of the streamed blocks with their views, and the buffers and tensors of the blocks kept in VRAM and of the
# model's base, which get the same tensors at its next load (weights dropped under memory pressure or by another preload plan leave, with
# their VRAM, and their graphs never replay again). While the blocks are unloaded, the graph pool and the weights pool give their VRAM back
# to the driver and keep their addresses (allocator.suspend_pool, VMM allocator only), mapped again before their next use; the static
# buffers are then allocated in the graph pool, not taken from the arguments. The caches made on the kept weights (e.g. converted scales)
# stay. All the graphs go when the model is released (another model).
GRAPH_CACHE = 2  # generation settings whose graphs a model keeps while unloaded (0: none); MMGP_GRAPH_CACHE overrides it (comparison switch)
GRAPH_CACHE = int(os.environ.get("MMGP_GRAPH_CACHE", GRAPH_CACHE))
# a block whose weights moved (another slot, a buffer of their own, a reload) replays a graph of the same call moved to their new addresses
# (mmgp.graph_relocate) instead of capturing one again; MMGP_GRAPH_RELOCATE=0: comparison switch
RELOCATE = os.environ.get("MMGP_GRAPH_RELOCATE", "1") != "0"
# development: the first replays of the first N relocated graphs compared with the eager call (MMGP_GRAPH_RELOCATE_CHECK=N)
RELOCATE_CHECK = int(os.environ.get("MMGP_GRAPH_RELOCATE_CHECK", "0"))
_AFTER_CALL = object()  # (BlockGraphs._relocate: the block runs eagerly first)
GRAPH_SIDE_POOL = os.environ.get("MMGP_GRAPH_SIDE_POOL", "1") != "0"  # static buffers made after captures suspended with the graphs (BlockGraphs.clear); 0: comparison switch
MOVE_BYTES = 32 << 20  # arguments from this size move into their static buffer when only their caller holds them
ESCAPE_WARMUP = True  # comparison switch: the result of a key's first call leaves the graph pool (_escape)
RECAPTURE_HELD = True  # comparison switch: a graph whose replay may overwrite a buffer held since a later capture is captured again
_SCALARS = (bool, int, float, str, type(None), torch.dtype, torch.device)
_depth = 0
_recording = 0
_key_providers = []
_scoped_key_providers = []  # provider(graphs) -> hashable: a state of one model, part of its own graphs' keys only (register_key(scoped=True))
_gates = []
_eager_checks = []  # register_eager
_blocked = None  # why the blocks of the scope running are not graphed (a gate's reason), or None; _PENDING until a graphed call asks
_PENDING = object()
_reported = set()
_capture_setups = []
_constants = []  # tensors that blocks may read besides their weights and arguments: kept for the life of the process
_capture_streams = {}
_blas_workspaces = set()
_registered = set()
_managers = []
_capturing = False  # a block's capture is running (its forward is recorded, nothing runs on the GPU)
_capture_pools = []  # the memory pools of the block captures running (the last one: the current one), for the bodies of loop()
_recorded = None  # the module of the stage being recorded (its warmup and its capture), or None
CAPTURE_ATTEMPTS = 8  # captures of a call that ran short of VRAM, each after memory was freed (_capture_room)
# comparison switch, MMGP_LEGACY_GRAPH_SHORTAGES=1 (the allocator reads it too): a capture that ran short is not made again, and a warmup
# releases nothing (it ran short as a capture does)
LEGACY_SHORTAGES = os.environ.get("MMGP_LEGACY_GRAPH_SHORTAGES") == "1"
_autotune_guarded = False
_static_storages = weakref.WeakValueDictionary()  # storage address -> a static buffer of some graph manager (`_mm_graphs`)


_cpu_jobs_supported = None  # device -> whether blocks computing on the CPU may be captured (their linears are host jobs that kernels ask for)


def register_cpu_jobs(supported):
    """A compute backend's check: blocks computing on the CPU (cpuCompute) are graphed where it answers True, otherwise they run eagerly."""
    global _cpu_jobs_supported
    _cpu_jobs_supported = supported


def cpu_jobs_supported():
    return _cpu_jobs_supported is not None and _cpu_jobs_supported(torch.cuda.current_device())


def _guard_triton_autotune():
    """Triton's autotuners (@triton.autotune) benchmark their configurations on a cache miss: inside a capture, the benchmark launches
    would be recorded in the graph and CUDA refuses its timing synchronizations. The eager call that precedes each capture tunes the keys
    a block uses (sizes and dtypes); a miss that still happens in a capture (a key that differs there) raises an error naming the kernel."""
    global _autotune_guarded
    _autotune_guarded = True
    try:
        from triton.runtime import autotuner
    except ImportError:
        return
    bench = autotuner.Autotuner._bench

    def guarded_bench(self, *args, **kwargs):
        if _capturing:
            fn = getattr(self, "base_fn", self.fn)
            raise RuntimeError(f"the Triton kernel {getattr(fn, '__name__', fn)} would tune itself (@triton.autotune) during a CUDA graph capture, "
                               f"for a key the eager call before the capture did not use")
        return bench(self, *args, **kwargs)

    autotuner.Autotuner._bench = guarded_bench


@contextlib.contextmanager
def scope(enabled=True, gated=True):
    """Block calls in this scope use CUDA graphs when the mode is on for their model (a no-op otherwise). gated=False: the registered
    gates do not apply (blocks that never use what they check, e.g. an LLM with its own attention kernels). The gates are read once per
    scope, at its first graphed call (a block's, once MMGP has loaded its weights: a gate may follow a decision taken on them)."""
    global _depth, _blocked
    if enabled and _depth == 0:
        _blocked = _PENDING if gated else None
    _depth += bool(enabled)
    try:
        yield
    finally:
        _depth -= bool(enabled)


def reset_gates():
    """The gates of the current scope are read again at its next graphed call: a decision they follow is taken inside the scope, after
    graphed calls (a model's preparation) that read them before it."""
    global _blocked
    if _depth:
        _blocked = _PENDING


def _gated():
    """The reason the current scope's blocks are not graphed, None if they are: its gates read at the first call that asks."""
    global _blocked
    if _blocked is _PENDING:
        _blocked = next((reason for reason in (gate() for gate in _gates) if reason), None)
        if _blocked is not None and _blocked not in _reported:
            _reported.add(_blocked)
            tqdm.write(f"[MMGP] CUDA graphs are off: {_blocked}.")
    return _blocked


def recording():
    """True while a block of a graphed model runs to be captured (its first, eager call and its capture): a kernel launched outside
    PyTorch's current stream (e.g. on the legacy default stream) would be missing from its graph, so code with such kernels uses others."""
    return _recording > 0


def capturing():
    """True while a block's capture runs (its forward is recorded): nothing may leave the VRAM then. Its warmup, the eager call before it,
    may release memory as any call does, except the weights of the stage being recorded (recorded_blocks)."""
    return _capturing


def recorded_blocks(model, names):
    """Of these submodule names of model (its blocks), those whose weights the stage being recorded reads: the blocks inside the stage's
    module (a block, a span of blocks, a whole decoding step) and those containing it. Empty while no stage is recorded."""
    stage = _recorded
    if stage is None:
        return set()
    inside = {id(module) for module in stage.modules()}
    return {name for name in names if id(block := model.get_submodule(name)) in inside or any(module is stage for module in block.modules())}


def _graphs(module):
    owner = runtime._owner(module)
    if owner is None:
        return None
    manager, model_id = owner
    return manager.cuda_graphs.get(model_id)


def is_enabled(module, stage=None):
    """Whether a managed module can use graphs in the current scope.

    Includes mode selection, registered gates and weight-residency readiness.
    Use only to skip preparation specific to a graph stage; run() also enforces
    these conditions. Unmanaged/released modules return False.
    stage: the stage of the model's base that the caller is about to run() before
    its first block: also True from the model's load until its first pass while a
    graph kept for that stage may replay (its outputs then stay in the graphs'
    memory, as in the later passes, instead of beside it).
    """
    graphs = _graphs(module) if _depth else None
    if graphs is None or _gated() is not None or graphs.disabled is not None:
        return False
    return graphs.ready() or stage is not None and bool(graphs.keys.get(id(stage))) and graphs.resumable(stage)


def free_buffer(owner, shape, dtype, device):
    """Inside scope(): the free static buffer of owner's model that a block call would give a contiguous tensor of this shape and dtype (its
    first argument of that signature), for an eager stage to write its output into, held by the caller from then on. pooled() moves a
    stage's large output into that buffer by a copy, both alive for a moment (a hidden state: twice its size); writing it there directly
    keeps one. None when the model's blocks are not graphed or no such buffer exists yet (before the first capture): the stage then makes
    its own output (pooled())."""
    from . import allocator
    graphs = _graphs(owner) if _depth and not _recording and allocator.active == "vmm" else None
    if graphs is None or _gated() is not None or graphs.disabled is not None or not graphs.ready():
        return None
    if graphs.suspended:
        graphs._resume()
    return graphs.free_buffer(shape, dtype, device)


def run(module, *args, owner=None, method="forward", enabled=True, **kwargs):
    """Execute an extra stage using its owner's existing graph cache and lifetime.

    Call inside scope(). An unregistered stage may supply a managed owner whose
    weights it uses; its parameters need not be registered a second time. The
    selected method must satisfy the same graph contract as a tower block.
    Outside a scope, with enabled=False, or without an active graph manager,
    execute the method normally. Gates/readiness and cache invalidation/release
    remain MMGP-owned. PyTorch compilation does not enable these CUDA graphs.
    A stage may span several blocks of its owner (e.g. a whole decoding step) only while
    runtime.weights_resident(owner): graphed blocks it calls are then captured inline.
    method: the name of a method of module, or a function taking module first (a stage its caller defines over the module's methods).
    """
    forward = types.MethodType(method, module) if callable(method) else getattr(module, method)
    graphs = _graphs(module if owner is None else owner) if enabled and _depth else None
    return forward(*args, **kwargs) if graphs is None else graphs.call(module, forward, args, kwargs)


@contextlib.contextmanager
def scratch(*owners):
    """Between replays on the same stream, lend the owners' idle graph memory to explicit scratch_empty calls, in order.
    No graph calls inside this stage. All borrowed activations must die before the next replay, including on cancellation."""
    from . import allocator
    pools = {}
    if allocator.active == "vmm" and not _recording and not allocator.in_graph_warmup() and not allocator.capture_running():
        for owner in owners:
            graphs = _graphs(owner) if owner is not None else None
            if (graphs is not None and graphs.pool is not None and graphs.entries and not graphs.suspended
                    and not graphs.parked and graphs.disabled is None and graphs.ready()):
                pools[graphs.pool] = allocator.pool_live(graphs.pool)
    with allocator.scratch_pools(pools):
        yield
    for pool, live in pools.items():
        if allocator.pool_live(pool) > live:
            raise RuntimeError("A scratch stage kept an activation that a CUDA graph replay would overwrite")


def pooled(owner, fn, *args, **kwargs):
    """Run an eager stage beside the graphed blocks of `owner`'s model (its input preparation, its output head) on the idle memory of the
    model's graph pool, where its temporaries would otherwise add to the pool's memory.

    Call inside scope(); fn runs normally while the model's graphs are off. The stage keeps nothing but its
    outputs (no cache filled, no tensor stored elsewhere: checked). Its tensor outputs leave the pool before any graph replays: a
    large one (a hidden state) moves into the free static buffer of its signature, which the next block then reads without a copy,
    the others move to ordinary memory.
    """
    from . import allocator
    graphs = _graphs(owner) if _depth and not _recording and allocator.active == "vmm" else None
    if graphs is None or _gated() is not None or graphs.disabled is not None or not graphs.ready():
        return fn(*args, **kwargs)
    return graphs.pooled(fn, args, kwargs)


def register_state(owner, name, tensors, holders=()):
    """Tensors that the graphs of owner's model read or update in place besides its weights and arguments (caches, recurrent states,
    buffers its loop fills before each call), at fixed addresses until release_state: never copied, whatever the allocator, and allowed
    by the read check. holders: objects holding these tensors that blocks take as arguments (e.g. a transformers StaticCache passed to
    every layer), keyed by their identity and passed as they are. A new registration under the same name replaces the previous one and
    drops the model's graphs."""
    graphs = _graphs(owner)
    if graphs is None:
        return
    if _recording:
        raise RuntimeError("CUDA graph state must be registered before its graphs are prepared or captured")
    tensors = tuple(t for t in tensors if type(t) is torch.Tensor and t.is_cuda)  # plain tensors: subclasses (weights) are not state
    holders = tuple(holders)
    previous, previous_holders = graphs.state.get(name), graphs.holders.get(name, ())
    if (previous is not None and len(previous) == len(tensors) and all(a is b for a, b in zip(previous, tensors))
            and len(previous_holders) == len(holders) and all(a is b for a, b in zip(previous_holders, holders))):
        return
    if previous is not None:
        graphs.clear()
    graphs.state[name], graphs.holders[name] = tensors, holders
    graphs.state_ids = {id(t) for state in graphs.state.values() for t in state}
    graphs.holder_ids = {id(h) for state in graphs.holders.values() for h in state}


def release_state(owner, name=None, drop_graphs=True):
    """Forgets the state registered under name (all of owner's when None) and drops the graphs of its model, which read it. drop_graphs=False:
    the caller drops the graphs that read it itself (forget_storage: those whose buffers are these tensors), the others stay."""
    graphs = _graphs(owner)
    if graphs is None or not graphs.state:
        return
    if name is None:
        graphs.state.clear()
        graphs.holders.clear()
    elif graphs.state.pop(name, None) is None:
        return
    graphs.holders.pop(name, None)
    graphs.state_ids = {id(t) for state in graphs.state.values() for t in state}
    graphs.holder_ids = {id(h) for state in graphs.holders.values() for h in state}
    if drop_graphs:
        graphs.clear()


def held_like(shape, dtype, device):
    """An empty tensor on a held buffer of the VMM allocator (its VRAM can be given back between generations, its addresses kept: graphs
    reading it replay), a plain one with another allocator."""
    from . import allocator
    nbytes = math.prod(shape) * dtype.itemsize
    held = allocator.held_empty(max(nbytes, 1), device) if nbytes else None
    return torch.empty(shape, dtype=dtype, device=device) if held is None else held[:nbytes].view(dtype).view(shape)


def state_tensors(owner, name, shapes, device):
    """Tensors of shapes [(shape, dtype)] registered as owner's graph state under name: on held buffers (VMM allocator), the same tensors as
    the previous call under this name when the shapes are the same (their VRAM mapped again by this call, their contents undefined), so that
    the graphs reading them replay from one generation to the next; new tensors otherwise (the graphs of owner's model dropped, as a new
    registration does). park_state() gives their VRAM back at the end of a generation, the graphs kept."""
    from . import allocator
    shapes = [(tuple(shape), dtype) for shape, dtype in shapes]
    kept = _kept_state.get((id(owner), name))
    if kept is not None and kept[0] == shapes and all(tensor.numel() == 0 or allocator.held_mapped(tensor) is not False or allocator.resume_held(tensor) for tensor in kept[1]):
        register_state(owner, name, kept[1])  # (the same tensors: nothing dropped)
        return list(kept[1])
    tensors = [held_like(shape, dtype, device) for shape, dtype in shapes]
    _kept_state[(id(owner), name)] = (shapes, tensors)
    register_state(owner, name, tensors)
    return list(tensors)


def park_state(owner, name=None):
    """End of a generation: the VRAM of owner's state tensors made by state_tensors (under name, all of them when None) goes back to the driver
    (after the work queued), their addresses and registration kept for the next generation; tensors not on held buffers are released (their
    graphs dropped, release_state)."""
    from . import allocator
    for (key, kept_name), (_, tensors) in list(_kept_state.items()):
        if key != id(owner) or name is not None and kept_name != name:
            continue
        if all(tensor.numel() == 0 or allocator.held_mapped(tensor) is not None for tensor in tensors):  # (empty tensors: no memory)
            for tensor in tensors:
                if tensor.numel():
                    allocator.suspend_held(tensor)
        else:
            del _kept_state[(key, kept_name)]
            release_state(owner, kept_name)


def forget_state(owner, name=None):
    """Releases the state tensors made by state_tensors (under name, all of owner's when None) and the graphs of owner's model."""
    for (key, kept_name) in [k for k in _kept_state if k[0] == id(owner) and (name is None or k[1] == name)]:
        del _kept_state[(key, kept_name)]
        release_state(owner, kept_name)


_kept_state = {}  # (id(owner), name) -> (shapes, tensors) of state_tensors


def _object_tensors(obj, seen=None):
    """The CUDA tensors an object holds (attributes, lists, tuples, dicts, recursively), in a fixed order."""
    seen = set() if seen is None else seen
    if id(obj) in seen:
        return []
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return [obj] if obj.is_cuda else []
    if isinstance(obj, dict):
        items = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        items = list(obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, (type, types.ModuleType, torch.nn.Module)):
        items = list(vars(obj).values())
    else:
        return []
    return [tensor for item in items for tensor in _object_tensors(item, seen)]


def hold_object(obj):
    """Moves the CUDA tensors an object holds (a graph holder: a token layout, its tables) onto held buffers in place: one held buffer per
    storage, every tensor of the object on that storage pointed at it (tensor.set_: the same tensor objects, views included), so that
    park_object() can give their VRAM back between generations while the CUDA graphs reading them stay. Without the VMM allocator: unchanged."""
    from . import allocator
    if allocator.active != "vmm":
        return obj
    by_storage = {}
    for tensor in _object_tensors(obj):
        if tensor.numel() and allocator.held_mapped(tensor) is None:
            by_storage.setdefault(tensor.untyped_storage().data_ptr(), []).append(tensor)
    for tensors in by_storage.values():
        storage = tensors[0].untyped_storage()
        held = allocator.held_empty(storage.nbytes(), tensors[0].device)
        held.copy_(torch.empty(0, dtype=torch.uint8, device=held.device).set_(storage, 0, (storage.nbytes(),), (1,)))
        for tensor in tensors:
            tensor.set_(held.untyped_storage(), tensor.storage_offset(), tensor.shape, tensor.stride())
    return obj


def _held_storages(obj):
    from . import allocator
    storages = {}
    for tensor in _object_tensors(obj):
        if tensor.numel() and allocator.held_mapped(tensor) is not None:
            storages.setdefault(tensor.untyped_storage().data_ptr(), tensor)
    return list(storages.values())


def park_object(obj):
    """End of a generation: the VRAM of an object's held tensors (hold_object) goes back to the driver, their addresses kept (contents lost)."""
    from . import allocator
    for tensor in _held_storages(obj):
        allocator.suspend_held(tensor)


def unpark_object(obj, source):
    """An object parked by park_object mapped again and refilled with the values of source, an object built the same way (the same tensors in
    the same order); False when the VRAM has no room for it or source differs (the caller then uses source)."""
    from . import allocator
    if not all(allocator.held_mapped(tensor) is not False or allocator.resume_held(tensor) for tensor in _held_storages(obj)):
        return False
    targets, values = _object_tensors(obj), _object_tensors(source)
    if len(targets) != len(values) or any(t.shape != v.shape or t.dtype != v.dtype for t, v in zip(targets, values)):
        return False
    for target, value in zip(targets, values):
        target.copy_(value)
    return True


def run_blocks(owner, blocks, step, carry, *shared):
    """Runs the blocks of a tower of owner's model (a ModuleList) in order, carry = step(index, block, carry, *shared), and returns the last
    carry: a list of tensors that each step takes over (it may empty it to free them early) and returns anew. Inside scope(), each run of
    consecutive blocks kept in VRAM is one graph, the others go through MMGP's hooks (transfers, block graphs); the first block of a tower
    whose automatic preload starts its cycles there runs through its hooks. The step of a run follows the contract of a block call (no
    Python side effect)."""
    graphs = _graphs(owner) if _depth and not _recording else None
    if graphs is None or _gated() is not None or graphs.disabled is not None or not graphs.ready():
        for index, block in enumerate(blocks):
            carry = step(index, block, carry, *shared)
        return carry
    index, runs, current = 0, runtime.resident_runs(owner, blocks), True
    while index < len(blocks):
        _, stop, resident = next(run for run in runs if run[0] <= index < run[1])
        if resident and stop - index > 1 and not current:
            # The hooks of the blocks run since may have changed the preload plan or released blocks under memory pressure: a span is
            # chosen from the residency after them, once per span rather than once per block
            runs, current = runtime.resident_runs(owner, blocks), True
            continue
        if resident and stop - index > 1:
            span = graphs.span(blocks, index, stop, step, runs)
            releases = memory_pressure.releases
            carry = graphs.call(span, span.forward, (carry, shared), {})
            index, current = stop, current and memory_pressure.releases == releases  # its warmup may have released blocks of later runs
        else:
            carry = step(index, blocks[index], carry, *shared)
            index, current = index + 1, False
    return carry


class _Span(torch.nn.Module):
    """Consecutive blocks of a tower kept in VRAM: one graph stage of run_blocks, keyed and read-checked by their weights."""

    def __init__(self, blocks, start, stop, step, max_keys):
        super().__init__()
        self.blocks, self.start, self._mm_graph_keys = torch.nn.ModuleList(list(blocks)[start:stop]), start, max_keys
        self.__dict__["step"] = step  # a bound method of the model: not one of its modules

    def forward(self, carry, shared):
        for offset, block in enumerate(self.blocks):
            carry = self.step(self.start + offset, block, carry, *shared)
        return carry


def register_key(provider, scoped=False):
    """provider() -> hashable: a global state that changes what blocks compute (attention mode, kernel options), part of every key.
    scoped: provider(graphs) -> hashable, a state that changes what the blocks of one model compute (its experts' placement), part of the
    keys of that model's graphs only (graphs: its BlockGraphs, .name its model id, .manager its offload object): another model's graphs
    keep theirs when it changes."""
    providers = _scoped_key_providers if scoped else _key_providers
    if provider not in providers:
        providers.append(provider)


def register_eager(check):
    """check() -> True when the current block calls must run eagerly, neither captured nor replayed (e.g. a denoising step that uses a
    kernel option once): checked at each block call, so keep it cheap."""
    if check not in _eager_checks:
        _eager_checks.append(check)


def register_gate(gate):
    """gate() -> None, or the reason why the blocks must run eagerly (e.g. a kernel that cannot be captured): checked when a scope starts."""
    if gate not in _gates:
        _gates.append(gate)


def register_constant(tensor):
    """A tensor that blocks may read and that is never freed nor replaced (a process-wide cache, e.g. a rotation matrix): graphs read it
    at its address."""
    from . import allocator
    if allocator.in_graph_warmup():
        if _capturing:
            raise RuntimeError("A persistent CUDA graph constant must be prepared during warmup, before capture")
        with allocator.normal_allocations():
            tensor = tensor.clone()
    _constants.append(tensor)
    return tensor


def register_capture_setup(setup):
    """setup(stream) is called before each capture on the capture stream, the one stream of the captures of a device: it prepares what a
    library would allocate there on first use, which a capture cannot do (per-stream workspaces), and returns at once when it is ready."""
    if setup not in _capture_setups:
        _capture_setups.append(setup)


def _prepare_blas_stream(stream):
    # PyTorch owns these workspaces per handle/stream, beyond the life of a model's graphs. Initialize both cuBLAS and cuBLASLt
    # before warmup/capture can put them in graph scratch (which would also pin that entire pool after the model is released).
    from . import allocator
    with allocator.normal_allocations(), allocator.long_lived_allocations(), torch.cuda.stream(stream), torch.inference_mode():
        key = (torch.cuda.current_blas_handle(), stream.cuda_stream)
        if key not in _blas_workspaces:
            matrix = torch.zeros((16, 16), dtype=torch.float16, device=stream.device)
            torch.addmm(matrix[0], matrix, matrix)
            stream.synchronize()  # what this allocated on another stream's behalf is free with nothing in flight
            _blas_workspaces.add(key)


def capture_stream(device, blas=True):
    """The one stream of a device's graph captures, with what libraries allocate per stream on first use (which a capture cannot do) ready:
    the cuBLAS workspaces for a capture that uses cuBLAS. Taking a new stream from PyTorch's pool for each capture would leave these
    workspaces on all its streams."""
    stream = _capture_streams.get(device, None)
    if stream is None:
        stream = _capture_streams[device] = torch.cuda.Stream(device)
    if blas:
        _prepare_blas_stream(stream)
    loop_stream = graph_loop.stream(device) if loop_available(device) else None  # the bodies of graph loops (loop())
    if loop_stream is not None:
        graph_loop.pause_us(device)  # measured here, outside any recording, the first time on a GPU
        if blas:  # a body may run cuBLAS (a LoRA's products)
            _prepare_blas_stream(loop_stream)
    for setup in _capture_setups:
        setup(stream)
        if loop_stream is not None:
            setup(loop_stream)
    return stream


GRAPH_LOOPS = True  # switch: False, callers of loop() record every turn as plain nodes (part of the graph key)
register_key(lambda: GRAPH_LOOPS)


def loop_available(device):
    """Whether loop() can record loops in this device's graphs: GRAPH_LOOPS on and an NVIDIA driver of CUDA 12.3 or later."""
    return GRAPH_LOOPS and graph_loop.available(device)


_turn_events = weakref.WeakKeyDictionary()  # owner (a module) -> {key: (start, end)} of a turn timed in a block's eager warmup
_turn_times = weakref.WeakKeyDictionary()  # owner -> {key: ms}, read from those events before the capture


def loop_turn_begin(owner, key):
    """In a block's eager warmup (recording(), before its capture), the GPU time of one turn's worth of work begins: returns end(), to call
    once that work is queued (None elsewhere: nothing to time). loop_turn_ms(owner, key) gives it during the capture: the shortest of the
    key's timings, so that a caller timing every item leaves out those that paid a tuning or a compilation."""
    if not _recording or _capturing or not GRAPH_LOOPS or torch.cuda.is_current_stream_capturing():
        return None
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()

    def finish():
        end.record()
        _turn_events.setdefault(owner, {}).setdefault(key, []).append((start, end))
    return finish


_turn_shapes = {}  # (owner's class, its parameters' shapes and dtypes, key) -> ms: the turn time of identical blocks, the shortest measured


def _turn_shape(owner, key):
    return type(owner), tuple((name, tuple(p.shape), p.dtype) for name, p in owner._parameters.items() if p is not None), key


def loop_turn_ms(owner, key):
    """The time of the turn loop_turn_begin(owner, key) timed in the warmup of the block being captured, else that of an identical block
    (same class, parameter shapes and key) measured before, None if none was."""
    found = _turn_times.get(owner, {}).get(key)
    return _turn_shapes.get(_turn_shape(owner, key)) if found is None else found


def _read_turn_times(stream):
    """A capture setup: the warmup's turn times. Events whose kernels are done are read at no cost; a block identical to one measured before
    takes that one's time rather than wait for its own, so that only the first block of each shape synchronizes (events cannot be waited
    for while a stream records: the GPU would idle while the capture is recorded)."""
    for owner, events in list(_turn_events.items()):
        times = _turn_times.setdefault(owner, {})
        for key, pairs in events.items():
            shape = _turn_shape(owner, key)
            if not pairs[-1][1].query():
                if shape in _turn_shapes:
                    continue
                pairs[-1][1].synchronize()
            times[key] = min(start.elapsed_time(end) for start, end in pairs)
            _turn_shapes[shape] = min(times[key], _turn_shapes.get(shape, times[key]))
    _turn_events.clear()


register_capture_setup(_read_turn_times)


def loop_turn_size(device, item_ms, items, cost):
    """Items (chunks) per turn of a loop over `items` items of item_ms each, so that a turn's pause (graph_loop.pause_us, measured once per
    GPU) costs at most `cost` of the turn's time: 1 for long items, more for short ones; all of them when either time is unknown."""
    pause = graph_loop.pause_us(device)
    if pause is None or not item_ms:
        return items
    return max(1, min(items, math.ceil(pause / (cost * item_ms * 1000))))


def loop(iterations, counter):
    """A loop inside the graph being captured (mmgp.graph_loop.loop): `with cuda_graphs.loop(turns, counter):` records one turn, which the
    GPU runs `turns` times; the body's kernels address their turn's data through counter (one int64 on the device, zeroed here). Where
    loop_allocations() holds, the body's allocations come from the block graph's pool; elsewhere the body must allocate nothing."""
    return graph_loop.loop(iterations, counter, _capture_pools[-1] if loop_allocations() else None)


def loop_allocations():
    """Whether the body of a loop() may allocate: a block capture is recorded, with MMGP's VMM allocator (which ends the body's routing to
    the graph pool apart from the capture's; PyTorch's own allocator could end the capture's)."""
    from . import allocator
    return bool(_capture_pools) and allocator.active == "vmm"


def release_blas_workspaces():
    """Frees the cuBLAS workspaces of every thread and stream when a runtime that used them closes: PyTorch would keep them for the whole
    process, each holding a chunk of VRAM. A graph keeps the address of the workspace it captured: with a graph alive, they all stay."""
    from . import allocator
    if not allocator.no_graphs():
        return False
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    _blas_workspaces.clear()
    for release in _blas_releases:
        release()
    return True


_blas_releases = []


def on_blas_release(release):
    """release() frees a kernel library's own cuBLAS workspace with PyTorch's, when no graph holds its address any more."""
    _blas_releases.append(release)


# With their composite operations, which reach a dispatch mode whole and call cuBLAS inside. An operation missing here costs a capture again, not
# a wrong result: the workspace then appears during the capture, and the allocator's guard (_leave_shared_chunks) moves what shares its chunk.
_BLAS_OPS = {getattr(torch.ops.aten, name) for name in ("mm", "addmm", "bmm", "baddbmm", "addbmm", "mv", "addmv", "dot", "vdot", "_addmm_activation", "_scaled_mm", "_scaled_mm_v2", "_grouped_mm",
                                                         "linear", "bilinear", "matmul", "einsum", "tensordot", "inner", "cdist", "scaled_dot_product_attention", "linalg_multi_dot", "linalg_inv",
                                                         "linalg_pinv", "linalg_matrix_power", "linalg_matrix_exp", "linalg_lstsq", "linalg_solve_triangular") if hasattr(torch.ops.aten, name)}


class _BlasUse(TorchDispatchMode):
    """An eager stage before captures: its first cuBLAS operation prepares the stream's cuBLAS workspaces outside the graph pool, and the capture
    stream gets them only then. A model computing without cuBLAS (e.g. with its own kernels) keeps no workspace for the capture stream."""

    def __init__(self):
        super().__init__()
        self.used = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.used and func.overloadpacket in _BLAS_OPS:
            self.used = True
            _prepare_blas_stream(torch.cuda.current_stream())
        return func(*args, **(kwargs or {}))


def invalidate(*modules):
    """Drops graphs, e.g. after a change of the settings that they depend on: those of the models of these managed modules (a pipeline
    releasing its own caches, which its graphs read), every graph of the process without any. A pipeline must name its models: the global
    form also drops the graphs of every other model loaded beside it (a live avatar's, an LM's), captured again at their next calls."""
    managers = list(_managers) if not modules else [graphs for graphs in dict.fromkeys(_graphs(module) for module in modules) if graphs is not None]
    for manager in managers:
        manager.clear()


def release(managers):
    """Drops the graphs of these managers for good (their offload object is released)."""
    for manager in list(managers):
        manager.clear()
        if manager in _managers:
            _managers.remove(manager)
    if managers:
        release_blas_workspaces()  # those prepared for their captures stayed for the process (does nothing while another model keeps graphs)
        runtime._release_pending()  # the resources their graphs read (GGUF runtime buffers), waiting for no graph


def _register_dataclass(cls):
    fields = [field.name for field in dataclasses.fields(cls)]
    pytree.register_pytree_node(cls, lambda obj: ([getattr(obj, name) for name in fields], None),
                                lambda values, _: cls(**dict(zip(fields, values))), serialized_type_name=f"{cls.__module__}.{cls.__qualname__}")
    _registered.add(cls)


class _OverlappingArgument(Exception):
    def __init__(self, index):
        self.index = index


def _argument_path(tree, target, path):
    """Where `target` sits in a block call's arguments (lists, tuples, dicts, dataclasses), for error messages."""
    if tree is target:
        return path
    if dataclasses.is_dataclass(tree) and not isinstance(tree, type):
        items = [(f".{field.name}", getattr(tree, field.name)) for field in dataclasses.fields(tree)]
    elif isinstance(tree, dict):
        items = [(f"[{key!r}]", value) for key, value in tree.items()]
    elif isinstance(tree, (list, tuple)):
        items = [(f"[{index}]", value) for index, value in enumerate(tree)]
    else:
        return None
    return next((found for suffix, value in items if (found := _argument_path(value, target, path + suffix)) is not None), None)


def _flatten(tree):
    while True:
        leaves, spec = pytree.tree_flatten(tree)
        new = {type(leaf) for leaf in leaves if dataclasses.is_dataclass(leaf) and not isinstance(leaf, type) and type(leaf) not in _registered}
        if not new:
            return leaves, spec
        for cls in new:
            _register_dataclass(cls)


def _spec_hashable():
    try:
        return hash(pytree.tree_flatten(((), {}))[1]) is not None
    except TypeError:  # PyTorch 2.7: the hash generated for TreeSpec fails on its lists; a graph's key then holds its repr, the same structure
        return False


_SPEC_HASHABLE = _spec_hashable()


def _signature(leaves, holders=frozenset()):
    signature = []
    for leaf in leaves:
        if isinstance(leaf, torch.Tensor):
            signature.append((tuple(leaf.shape), leaf.stride(), leaf.dtype, leaf.device))
        elif isinstance(leaf, _SCALARS) or isinstance(leaf, enum.Enum):
            signature.append(leaf)
        elif isinstance(leaf, slice):
            signature.append(("slice", leaf.start, leaf.stop, leaf.step))
        elif id(leaf) in holders:  # an object holding registered state (register_state): the same object, its tensors in place
            signature.append(("state", id(leaf)))
        else:
            raise TypeError(f"CUDA graph block call: an argument of type {type(leaf).__name__} is not supported, pass its tensors as arguments")
    return tuple(signature)


def _storage(t):
    return t.untyped_storage().data_ptr()


def _extra_slot(signature):
    # (size class in bytes, device) of a contiguous tensor: four sizes per power of two, at least 256 KiB apart
    shape, stride, dtype, device = signature
    count = 1
    for size, step in zip(reversed(shape), reversed(stride)):
        if step != count:
            return None
        count *= size
    nbytes = count * dtype.itemsize
    if not nbytes:
        return None
    step = max(1 << max(nbytes.bit_length() - 3, 0), 1 << 18)
    return -(-nbytes // step) * step, device


def _same_buffer(a, b):
    return b is not None and a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.stride() == b.stride()


def _unshared(tensor):
    # The static TensorImpl and this temporary Storage wrapper are the only owners. Protect detached views and raw Storage holders too.
    storage = tensor.untyped_storage()
    return torch._C._storage_Use_Count(storage._cdata) == 2 and sys.getrefcount(storage) == 3


def _adoptable(tensor, owner):
    # Another manager's static buffer (an output it returned) is never adopted: sharing its storage would keep that output retained,
    # and its graphs would be evicted and captured again at each of their calls.
    from . import allocator
    static = _static_storages.get(_storage(tensor)) if tensor.is_cuda else None
    return (type(tensor) is torch.Tensor and tensor.is_cuda and not tensor.requires_grad and tensor.storage_offset() == 0 and
            torch._debug_has_internal_overlap(tensor) == 0 and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size() and
            (allocator.owns_tensor(tensor) or allocator.held_mapped(tensor) is not None)  # or a held buffer (its holder keeps it: never reused)
            and (static is None or static._mm_graphs() is owner))


def _movable(leaf, static):
    # The caller's tensor alone holds its storage (no view, no other holder), and the static buffer is an allocation of the VMM allocator,
    # which orders its reuse after the streams that used it.
    from . import allocator
    return (allocator.active == "vmm" and type(leaf) is torch.Tensor and not leaf.requires_grad and leaf.numel() * leaf.element_size() >= MOVE_BYTES
            and (torch.is_inference_mode_enabled() or not leaf.is_inference()) and _unshared(leaf) and allocator.owns_tensor(static))


def _buffer_alias(tensor):
    # A non-inference TensorImpl tracks in-place updates during capture without allocating another activation.
    with torch.inference_mode(False):
        return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(tensor.untyped_storage(), tensor.storage_offset(), tensor.shape, tensor.stride())


# A graph's executable (cudaGraphExec_t) holds its nodes in VRAM, about 3.2 KB per kernel node, and its instantiation takes microseconds per
# node, a capture much longer (the eager calls, then each launch recorded). Once destroyed, that VRAM stays with the driver for the later
# graphs of the process (it never returns to the allocator). Graph keeps its template (cudaGraph_t, in RAM) and its own executable, made
# and launched through the CUDA runtime: before an executable is made (a capture's or a rebuilt one), the executables of the graphs whose
# owner is idle (its model unloaded, suspended or parked: its graphs_idle) are dropped, so that the new one takes their VRAM, and a dropped
# graph is made again from its template at its next replay. The graphs of a model that comes back keep their executables. A graph that draws random numbers (PyTorch's seeded
# operations, a generator registered) keeps PyTorch's executable: its replay advances the generators. PyTorch without keep_graph (2.7)
# and ROCm keep PyTorch's executables.
KEEP_TEMPLATES = (os.environ.get("MMGP_GRAPH_DROP", "1") != "0" and torch.version.hip is None and torch.version.cuda is not None
                  and "keep_graph" in inspect.signature(torch.cuda.CUDAGraph.__new__).parameters)  # MMGP_GRAPH_DROP=0: comparison switch
INSTANTIATE_FLAGS = 1 | 8  # cudaGraphInstantiateFlagAutoFreeOnLaunch | cudaGraphInstantiateFlagUseNodePriority, as PyTorch
_owners_changed = False  # an owner became idle since the last drop of idle executables (owners_changed)
_live = weakref.WeakSet()  # the graphs with an executable of their own
_all_graphs = weakref.WeakSet()  # every Graph made (suspend_graph_pools finds an owner's pools among them)
_exec_lock = threading.RLock()
_runtime = None


_purges = []  # register_purge: weak methods of the owners of graphs kept outside the graph managers


def register_purge(callback):
    """callback() runs when RAM runs short (purge_kept): its owner frees the graphs and state it keeps while suspended (bound method, held
    weakly)."""
    _purges.append(weakref.WeakMethod(callback))


def purge_kept(keep=()):
    """RAM runs short: the graphs kept for models that are not loaded (graph managers suspended, but those of keep) go, with their templates
    and pools, and the owners registered with register_purge free what they keep while suspended. Returns the number of managers cleared."""
    cleared = 0
    for manager in list(_managers):
        if manager.suspended and manager not in keep:
            manager.clear()
            cleared += 1
    for ref in list(_purges):
        callback = ref()
        if callback is None:
            _purges.remove(ref)
        else:
            callback()
    return cleared


_generator_anchors = {}  # device index -> a graph kept for the process, captured outside inference mode (anchor_generator_state)


def anchor_generator_state(device=None):
    """PyTorch keeps the capture state of the default CUDA generator (two tensors) while any CUDA graph is alive, and makes it at the
    first capture after none was: made in inference mode (an LM engine's capture), these are inference tensors, which every later capture or
    replay outside inference mode fails to update ("Inplace update to inference tensor outside InferenceMode"), as long as a graph lives (the
    graphs kept while a model is suspended, the graph cache). A one-kernel graph captured outside inference mode, kept for the process,
    makes them ordinary tensors first. Called before any capture (offload.profile)."""
    index = torch.cuda.current_device() if device is None else torch.device(device).index
    if index in _generator_anchors or torch.cuda.is_current_stream_capturing():
        return
    with torch.inference_mode(False), torch.cuda.device(index):
        value = torch.zeros(1, device="cuda")
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            value.add_(1)
            graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)
    _generator_anchors[index] = (graph, value)
    from . import allocator
    allocator.lasting_pool(index)  # its pool holds nothing (value is outside it) and it runs no library


SUSPEND_GRAPH_POOLS = os.environ.get("MMGP_SUSPEND_GRAPH_POOLS", "1") != "0"  # comparison switch: 0 keeps a suspended owner's graph pools in VRAM


def suspend_graph_pools(owner):
    """The pools of owner's graphs (Graph(owner), captured) give their VRAM back to the driver while it is suspended, their addresses kept
    and the contents of their live allocations (the state some graphs keep between replays, their static buffers) copied to RAM: what
    resume_graph_pools takes. A pool that cannot be suspended (another allocator, a capture running) keeps its VRAM and contents, as one
    that graphs of another owner in use (not graphs_idle) or of no owner share (engines of one model sharing a graph pool)."""
    from . import allocator
    pools, shared = set(), set()
    for graph in list(_all_graphs):
        other = None if graph.owner is None else graph.owner()
        try:
            pool = tuple(graph.pool())
        except RuntimeError:  # not captured
            continue
        if other is owner:
            pools.add(pool)
        elif other is None or not other.graphs_idle:
            shared.add(pool)
    pools -= shared
    saved = []
    if not SUSPEND_GRAPH_POOLS:
        return saved
    if pools:
        torch.cuda.synchronize()
    for pool in pools:
        contents = allocator.save_pool(pool)
        if allocator.suspend_pool(pool):
            saved.append((pool, contents))
    return saved


def resume_graph_pools(saved):
    """The pools suspend_graph_pools suspended get VRAM again at their addresses and their contents back, on the current stream. False when
    VRAM has no room for one of them (the pools after it stay suspended)."""
    from . import allocator
    for pool, contents in saved:
        if not allocator.resume_pool(pool):
            return False
        allocator.restore_pool(contents)
    return True


def owners_changed():
    """An owner of graphs became idle (its model unloaded, suspended or parked): before the next executable is made, those of the graphs of
    the owners then idle are dropped."""
    global _owners_changed
    _owners_changed = True


def _cudart():
    global _runtime
    if _runtime is None:  # the CUDA runtime that PyTorch loaded
        major = torch.version.cuda.split(".")[0]
        runtime = ctypes.CDLL(f"cudart64_{major}.dll" if sys.platform == "win32" else f"libcudart.so.{major}")
        runtime.cudaGraphInstantiateWithFlags.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_ulonglong)
        runtime.cudaGraphLaunch.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        runtime.cudaGraphExecDestroy.argtypes = (ctypes.c_void_p,)
        runtime.cudaGetErrorString.restype = ctypes.c_char_p
        _runtime = runtime
    return _runtime


def _check(result, call):
    if result != 0:
        raise RuntimeError(f"{call} failed: {_cudart().cudaGetErrorString(result).decode()}")


def _drop_idle():
    # before an executable is made: the executables of the graphs whose owner is idle give it their VRAM
    global _owners_changed
    if _owners_changed:
        _owners_changed = False
        for graph in list(_live):
            owner = None if graph.owner is None else graph.owner()
            if owner is not None and owner.graphs_idle:
                graph.drop()


class _SeededOps(TorchDispatchMode):
    """Whether a capture runs an operation that draws random numbers (PyTorch's seeded tag)."""

    def __init__(self):
        super().__init__()
        self.seeded = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.seeded and torch.Tag.nondeterministic_seeded in func.tags:
            self.seeded = True
        return func(*args, **(kwargs or {}))


class Graph(torch.cuda.CUDAGraph):
    """A CUDA graph whose executable is dropped while its owner is idle and made again from its template at its next replay (see
    KEEP_TEMPLATES), used like torch.cuda.CUDAGraph (with torch.cuda.graph too). owner: an object with graphs_idle (True while its model is
    not in use) and rebuilt (a count of executables made again), held weakly; without one, the executable stays."""

    def __new__(cls, owner=None):
        return super().__new__(cls, True) if KEEP_TEMPLATES else super().__new__(cls)

    def __init__(self, owner=None):
        super().__init__(True) if KEEP_TEMPLATES else super().__init__()
        self._exec, self._seeded, self._ops = None, False, None
        self._moved = None  # a copy of its template rewritten for weights moved since its capture (graph_relocate), its executable's source
        self.owner = None if owner is None else weakref.ref(owner)
        _all_graphs.add(self)

    def relocate(self, moves):
        """Its executable made again at its next replay from a copy of its template whose addresses in the ranges of moves [(start, bytes, new
        start)], memory read at its capture, point to their new places; no moves: from its template. The number of addresses rewritten, or
        None when the template cannot be read whole (nothing changes then)."""
        from . import graph_relocate
        if moves:
            result = graph_relocate.relocated(self.raw_cuda_graph(), moves)
            if result is None:
                return None
            moved, count = result
            if not count:  # no moved address was found: the old key still owns its last executable
                graph_relocate.destroy(moved)
                return None
        else:
            moved, count = None, 0
        self.drop()
        if self._moved is not None:
            graph_relocate.destroy(self._moved)
        self._moved = moved
        return count

    def register_generator_state(self, generator):
        self._seeded = True  # its replay advances that generator: PyTorch's executable
        return super().register_generator_state(generator)

    def capture_begin(self, *args, **kwargs):
        if KEEP_TEMPLATES:
            self._ops = _SeededOps()
            self._ops.__enter__()
        try:
            return super().capture_begin(*args, **kwargs)
        except BaseException:
            self._end_ops()
            raise

    def _end_ops(self):
        ops, self._ops = self._ops, None
        if ops is not None:
            ops.__exit__(None, None, None)
            self._seeded |= ops.seeded

    def capture_end(self):
        try:
            super().capture_end()
        finally:
            self._end_ops()
        if KEEP_TEMPLATES:
            with _exec_lock:
                _drop_idle()
                if self._seeded:
                    super().instantiate()
                else:
                    self._build()

    def _build(self):
        handle = ctypes.c_void_p()
        _check(_cudart().cudaGraphInstantiateWithFlags(ctypes.byref(handle), self.raw_cuda_graph() if self._moved is None else self._moved, INSTANTIATE_FLAGS), "cudaGraphInstantiate")
        self._exec = handle
        _live.add(self)

    def replay(self):
        if not KEEP_TEMPLATES or self._seeded:
            return super().replay()
        with _exec_lock:
            if self._exec is None:  # dropped while its owner was idle: made again from its template
                _drop_idle()
                self._build()
                owner = None if self.owner is None else self.owner()
                if owner is not None:
                    owner.rebuilt += 1
            _check(_runtime.cudaGraphLaunch(self._exec, torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())), "cudaGraphLaunch")

    def drop(self):
        """Its executable is destroyed (it is made again at its next replay)."""
        with _exec_lock:
            if self._exec is not None:
                _check(_cudart().cudaGraphExecDestroy(self._exec), "cudaGraphExecDestroy")
                self._exec = None
                _live.discard(self)

    def reset(self):
        self.drop()
        if self._moved is not None:
            from . import graph_relocate
            graph_relocate.destroy(self._moved)
            self._moved = None
        return super().reset()

    def __del__(self):
        if self._exec is not None and _runtime is not None:  # destroyed after PyTorch's template, which it does not need
            _runtime.cudaGraphExecDestroy(self._exec)
        if self.__dict__.get("_moved") is not None and _runtime is not None:
            from . import graph_relocate
            graph_relocate.destroy(self._moved)


class _ReadCheck(TorchDispatchMode):
    """Records, during a capture, the CUDA tensors read by the operations that are neither allowed nor created by the capture."""

    def __init__(self, allowed):
        super().__init__()
        self.allowed, self.unknown = allowed, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for leaf in pytree.tree_leaves((args, kwargs)):
            # an empty tensor reads no memory (Kitchen passes one for a missing bias): its address cannot matter at replay
            if type(leaf) is torch.Tensor and leaf.is_cuda and leaf.numel() and _storage(leaf) not in self.allowed and len(self.unknown) < 8:
                self.unknown.append(f"{func} reads a tensor {tuple(leaf.shape)} {leaf.dtype}\n" + "".join(traceback.format_stack(limit=12)[:-2]))
        out = func(*args, **kwargs)
        for leaf in pytree.tree_leaves(out):
            if isinstance(leaf, torch.Tensor) and leaf.is_cuda:
                self.allowed.add(_storage(leaf))
        return out


class _Graph:
    __slots__ = ("graph", "positions", "static", "extra_static", "static_key", "mutated", "out_leaves", "out_spec", "outputs", "lifetimes", "emptied", "seq",
                 "pass_key", "weights", "moved")


def _handoffs(args, kwargs):
    """Single-tensor lists can transfer ownership to a block. Other argument containers retain their normal lifetime."""
    found, seen = {}, set()
    pending = [args, kwargs]
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], torch.Tensor):
            found[id(value[0])] = value
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            pending.extend(getattr(value, field.name) for field in dataclasses.fields(value))
    return found


def _execute_lifetimes(forward, args, kwargs, positions, leaves):
    """Plan consumed input storage during warmup/capture; no operation dispatch interception or replay-time remapping."""
    if not positions:
        return forward(*args, **kwargs), ()
    from . import allocator
    containers = _handoffs(args, kwargs)
    bindings = []
    released = []
    try:
        for index in positions:
            source = leaves[index]
            container = containers.get(id(source))
            if container is None:
                continue
            view, token = allocator.lifetime_view(source)
            if token is not None:
                bindings.append((index, container, source, weakref.ref(view), token, view._version))
                container[0] = view
            del view
        out = forward(*args, **kwargs)
        # Rebind returned input views to the ordinary owner. Escaped results must own their storage beyond this execution.
        flat, spec = _flatten(out)
        by_storage = {_storage(source): source for _, _, source, _, _, _ in bindings}
        for index, value in enumerate(flat):
            if isinstance(value, torch.Tensor) and (source := by_storage.get(_storage(value))) is not None:
                if _same_buffer(source, value) and source.dtype == value.dtype:
                    flat[index] = source
                else:
                    with torch.inference_mode(False):
                        flat[index] = torch.empty(0, dtype=value.dtype, device=value.device).set_(
                            source.untyped_storage(), value.storage_offset(), value.shape, value.stride())
        out = pytree.tree_unflatten(flat, spec)
    finally:
        for index, container, source, ref, token, version in bindings:
            if allocator.end_lifetime(token):
                released.append(index)
            view = ref()
            if view is not None:
                if view._version != version:
                    torch.autograd.graph.increment_version(source)
                if len(container) == 1 and container[0] is view:
                    container[0] = source
    return out, tuple(released)


_DRIVER_ERRORS = (RuntimeError, getattr(torch, "AcceleratorError", RuntimeError))


def _out_of_memory(error):
    """An allocator's out of memory error (torch.OutOfMemoryError, or a RuntimeError without its companion library), or the driver's."""
    return isinstance(error, torch.OutOfMemoryError) or type(error) in _DRIVER_ERRORS and "out of memory" in str(error)


def _name_phase(error, failed):
    """An out of memory error raised while a graph is prepared names the phase and the block first in its message. The error itself goes
    on, its type unchanged: callers that catch it (a retry with smaller tiles) still do."""
    if _out_of_memory(error) and error.args and isinstance(error.args[0], str):
        error.args = (f"{failed}: {error.args[0]}", *error.args[1:])


_KEY_PARTS = ("module", "argument structure", "argument shapes", "extra input shapes", "weights (moved or reloaded)", "key providers", "static buffers", "method")


def _pass_of(module, leaves):
    """The pass a block call belongs to (a generation setting, GRAPH_CACHE): the module's _mm_graph_pass when it declares one (a language
    model's decoding: its decode, verify and prompt steps of every length, used in turns, one setting kept whole), otherwise the shape of
    its largest tensor argument (its hidden state)."""
    declared = module.__dict__.get("_mm_graph_pass")
    if declared is not None:
        return declared
    largest = max((leaf for leaf in leaves if isinstance(leaf, torch.Tensor)), key=torch.Tensor.numel, default=None)
    return None if largest is None else tuple(largest.shape)


class BlockGraphs:
    """CUDA graphs of the tower blocks of one model."""

    def __init__(self, name, weights_key, weight_tensors, extra_inputs, ready, forget=None, verbose=1, alive=None):
        # extra_inputs(block) -> [(list, index)]: tensors read by the block that are neither weights nor arguments, read by its graphs from
        # static buffers (their list items are these buffers during a capture); ready() -> False while the weights may move; forget(): the
        # graphs are gone, so are the records that weights_key keeps on the blocks; alive(weights key) -> whether the weights it names may still
        # be used (a graph kept between generations, GRAPH_CACHE, of weights gone could never replay again)
        self.name, self.weights_key, self.weight_tensors, self.extra_inputs, self.ready = name, weights_key, weight_tensors, extra_inputs, ready
        self.manager = None  # weakref of its offload object, for the scoped key providers (register_key(scoped=True))
        # resumable(module): while not ready(), whether the graphs kept for module may replay (a stage whose weights stay where they are)
        self.resumable, self.suspended_bytes = lambda module: False, 0
        self.forget, self.alive = forget, alive
        self.disabled = None  # the reason why this model's blocks run eagerly (e.g. weights whose kernels cannot be captured), or None
        self.keeping = False  # its graphs are kept when the model unloads (offload.make_suspendable), as with GRAPH_CACHE: buffers of their own
        self.parked = False  # its model's offload object is parked (offload.park): its graphs idle
        self.rebuilt = 0  # executables made again from their templates since the model was last loaded (Graph)
        self.relocated = 0  # graphs moved to their block's new weight addresses instead of captured again (_relocate)
        self.verbose = verbose
        self.first_calls = []  # verbose 2: (block, warm-up host s, its GPU events, capture host s, reads checked) of first calls, reported once their GPU work is done
        self.reported, self.captures = False, 0
        self.checked = set()  # (block, method, signature) whose capture checked the reads
        self.blas = {}  # (block, method, signature) -> whether its eager warmup used cuBLAS (its capture stream then needs the workspaces)
        self.state = {}  # name -> tensors that the graphs read besides weights and arguments (register_state): kept across clear()
        self.state_ids = set()  # their ids
        self.holders = {}  # name -> the objects holding these tensors that blocks take as arguments
        self.holder_ids = set()  # their ids
        self.clear()
        _managers.append(self)

    def clear(self):
        # entries: key -> graph; keys: block -> its keys, least recently used first; static: buffers shared by the graphs
        self.entries, self.keys, self.static, self.pool = {}, {}, {}, None
        self.suspended = False  # the pool gave its VRAM back while the blocks are unloaded (suspend): mapped again before the next replay
        # the static buffers made outside the pool once graphs were captured in it (late inputs, pooled stage outputs) with graphs kept between
        # generations: a pool of their own where no graph captures (no scratch over them), suspended with the pool (side_suspended)
        self.side_pool, self.side_suspended = None, False
        self.captured = 0  # graphs captured since the blocks were last unloaded
        self.passes = set()  # passes whose graphs were captured or replayed since the blocks were loaded
        self.settings = []  # the passes of each generation setting whose graphs are kept, the most recently used last (GRAPH_CACHE)
        self.static_by_buffer, self.static_by_base, self.extra_roots = {}, {}, {}
        self.borrowed = set()
        self.state_keys = set()  # static buffers that are registered state passed as arguments (register_state): read and written in place, never lent to another argument
        self._tensor_refs = {}
        self.spans, self.span_runs = {}, {}  # (tower, start, stop, step) -> _Span; (tower, step) -> the runs its spans were made for
        self.memo = {}  # (module, its first argument) -> its last call replayed through the fast path of call()
        # output buffers that a capture put in the pool, by the order of that capture: the scratch of the graphs captured before may lie
        # over them (the pool shares it in the order of the captures), which their replays overwrite (_held_later)
        self.captures, self.later = 0, {}
        _blas_workspaces.clear()  # library caches may be released between models too; prepare them again before a new capture
        if self.forget is not None:
            self.forget()

    def suspend(self, keep=False):
        """The model's blocks unload. With GRAPH_CACHE, the graphs of its GRAPH_CACHE generation settings used last stay for its next generations, their
        pool's VRAM given back to the driver (its addresses kept), and with keep (offload.suspend) those of its last setting at least; otherwise,
        or when a caller still holds one of their output buffers, they all go (clear). Returns whether graphs were kept."""
        from . import allocator
        if self.suspended:
            return True
        limit = max(GRAPH_CACHE, 1) if keep or self.keeping else GRAPH_CACHE
        setting = frozenset(self.passes)
        settings = ([s for s in self.settings if s != setting] + [setting] * bool(setting))[-limit:] if limit > 0 else []
        kept = set().union(*settings)
        # (a buffer its caller holds makes the graphs go, unless it is registered state: its owner keeps it at its address by contract, through the unload too)
        state = {_storage(tensor) for tensors in self.state.values() for tensor in tensors}
        if not kept or self.pool is None or allocator.active != "vmm" or any(k in self.borrowed and not _unshared(self.static[k]) and _storage(self.static[k]) not in state for k in self.static):
            if diagnostics.enabled and self.entries:
                diagnostics.note(self.name, "graphs dropped", self._drop_reason(kept, state))
            moved = self._release_held()
            self.clear()
            for storage, ram in moved:  # back in VRAM, out of the pool released
                storage.resize_(ram.numel())
                torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage, 0, (ram.numel(),), (1,)).copy_(ram)
            return False
        stale = [key for key, entry in self.entries.items() if entry.pass_key not in kept]
        dead = [key for key, entry in self.entries.items() if entry.pass_key in kept and self.alive is not None and not self.alive(key[4])]
        if RELOCATE and KEEP_TEMPLATES:  # a graph whose weights are gone may follow them where they come back (_relocate): kept, without its executable
            for key in [key for key in dead if getattr(self.entries[key], "weights", None) is not None and not self.entries[key].graph._seeded]:
                self.entries[key].graph.drop()
                dead.remove(key)
        for key in stale + dead:
            del self.keys[key[0]][key]
            del self.entries[key]
        self.settings, self.passes = settings, set()
        self.memo = {}
        self._prune()
        if not self.entries:
            if diagnostics.enabled and (stale or dead):
                diagnostics.note(self.name, "graphs dropped", f"none kept: {len(stale)} of a pass outside the generation settings kept, {len(dead)} whose state is gone (alive)")
            self.clear()
            return False
        torch.cuda.synchronize()
        mapped = allocator.stats()["graph_pools"]
        if not allocator.suspend_pool(self.pool):
            if diagnostics.enabled:
                diagnostics.note(self.name, "graphs dropped", "the allocator could not suspend their pool")
            self.clear()
            return False
        self.suspended = True
        # the side pool too when it holds only static buffers no caller holds (contents rewritten by their next calls, as the pool's)
        # (the roots of the extra inputs, LoRA factors filled before each replay, are shared by their views: no caller holds them)
        side = {_storage(buffer): buffer for buffer in self.static.values() if self.side_pool is not None and allocator.in_pool(buffer, self.side_pool)}
        roots = {_storage(root) for root in self.extra_roots.values()}
        self.side_suspended = (bool(side) and allocator.pool_live(self.side_pool) == len(side)
                               and all((key in roots or _unshared(buffer)) and key not in state for key, buffer in side.items()) and allocator.suspend_pool(self.side_pool))
        self.suspended_bytes = max(0, mapped - allocator.stats()["graph_pools"])  # what _resume takes back (bytes_to_resume)
        if diagnostics.enabled and side and not self.side_suspended:
            held = [buffer for key, buffer in side.items() if key not in roots and not _unshared(buffer)]
            diagnostics.note(self.name, "side pool kept", f"held by a caller: {diagnostics.shapes(held)}" if held else f"registered state" if any(key in state for key in side)
                             else f"{allocator.pool_live(self.side_pool)} allocations in the side pool for {len(side)} static buffers")
        owners_changed()  # its graphs idle: their executables give their VRAM to the next ones made
        if self.forget is not None:  # the records of the blocks' tensors (their holders) would keep tensors the blocks drop
            self.forget()
        if self.verbose >= 2:
            outside = {_storage(buffer): buffer.untyped_storage().nbytes() for buffer in self.static.values() if not allocator.in_pool(buffer, self.pool)
                       and not (self.side_suspended and allocator.in_pool(buffer, self.side_pool)) and allocator.held_mapped(buffer) is not False}  # (suspended held buffers: no VRAM)
            tqdm.write(f"[MMGP] CUDA graphs of '{self.name}' kept while unloaded, for {len(settings)} generation setting(s) ({len(kept)} passes): "
                       f"{len(self.entries)} graphs ({self.captured} captured, {self.relocated} relocated and {self.rebuilt} rebuilt from their templates since the last load), "
                       f"{sum(outside.values()) / 2**20:.1f} MiB of their static buffers stay in VRAM.")
        self.captured = self.rebuilt = self.relocated = 0
        return True

    def _drop_reason(self, kept, state):
        # why suspend() could not keep the graphs (diagnostics)
        from . import allocator
        if not kept:
            return "no generation setting kept (GRAPH_CACHE 0)"
        if self.pool is None or allocator.active != "vmm":
            return "no graph pool of the MMGP VRAM allocator"
        held = []
        for k in self.static:
            try:
                if k in self.borrowed and not _unshared(self.static[k]) and _storage(self.static[k]) not in state:
                    held.append(self.static[k])
            except RuntimeError:  # an emptied storage
                pass
        return f"a caller still holds {len(held)} of their input buffers: {diagnostics.shapes(held)}"

    def _release_held(self):
        # Static buffers that their callers still hold (latents moved into the input stage's buffer, a RoPE table kept by the pipeline) move to
        # ordinary memory with their content, for every tensor sharing their storage (a resize copies it): the pool, whose graphs go, then
        # holds no allocation and gives all its VRAM back, instead of keeping it for them until the callers drop them. A buffer whose copy
        # has no room beside the pool (the VRAM full: a generation ended by an out of memory error, its input still held by the traceback)
        # goes to RAM instead, its storage emptied: [(storage, its RAM copy)], to put back in VRAM once the pool is released (suspend).
        from . import allocator
        if self.pool is None or allocator.active != "vmm":
            return []
        torch.cuda.synchronize()
        moved = []
        for buffer in {_storage(buffer): buffer for buffer in self.static.values()}.values():
            if allocator.in_pool(buffer, self.pool) and not _unshared(buffer):
                storage = buffer.untyped_storage()
                try:
                    storage.resize_(storage.nbytes() + 1)
                except torch.OutOfMemoryError:
                    nbytes = storage.nbytes()
                    moved.append((storage, torch.empty(0, dtype=torch.uint8, device=buffer.device).set_(storage, 0, (nbytes,), (1,)).cpu()))
                    storage.resize_(0)
        return moved

    def _side(self):
        # the side pool (clear), made at its first use; None when graphs are not kept between generations (ordinary memory)
        from . import allocator
        if self.side_pool is None and GRAPH_SIDE_POOL and (GRAPH_CACHE > 0 or self.keeping) and allocator.active == "vmm":
            self.side_pool = torch.cuda.graph_pool_handle()
        return self.side_pool

    def bytes_to_resume(self):
        """VRAM that the graphs kept while the model was unloaded take back at their first call: 0 once they have it, or while a gate turns
        the graphs off."""
        return self.suspended_bytes if self.suspended and self.disabled is None and not any(gate() for gate in _gates) else 0

    def _resume(self):
        from . import allocator
        self.suspended = False
        side, self.side_suspended = self.side_suspended, False
        if not allocator.resume_pool(self.pool) or side and not allocator.resume_pool(self.side_pool):  # VRAM has no room: its graphs are captured again
            if self.verbose >= 1:
                tqdm.write(f"[MMGP] CUDA graphs kept for '{self.name}' dropped: VRAM had no room for their memory.")
            self.clear()
        elif self.verbose >= 2:
            tqdm.write(f"[MMGP] CUDA graphs of '{self.name}' resumed: {len(self.entries)} graphs kept from earlier generations replay without a capture.")

    @property
    def graphs_idle(self):
        return self.suspended or self.parked

    def span(self, blocks, start, stop, step, runs):
        # the stage of a run of blocks kept in VRAM; when the runs change, the stages of the runs gone leave with their graphs
        func = getattr(step, "__func__", step)
        if self.span_runs.get((id(blocks), func)) != runs:
            self.span_runs[(id(blocks), func)] = runs
            current = {(id(blocks), a, b, func) for a, b, resident in runs if resident and b - a > 1}
            for key in [key for key in self.spans if key[0] == id(blocks) and key[3] is func and key not in current]:
                for entry in list(self.keys.pop(id(self.spans.pop(key)), {})):
                    self._forget(self.entries.pop(entry))
            self._prune()
        key = (id(blocks), start, stop, func)
        span = self.spans.get(key)
        if span is None:
            span = self.spans[key] = _Span(blocks, start, stop, step, getattr(blocks[start], "_mm_graph_keys", MAX_KEYS))
        return span

    def wrap(self, module, forward):
        def graphed_forward(*args, **kwargs):
            if _depth == 0:
                return forward(*args, **kwargs)
            return self.call(module, forward, args, kwargs)
        return graphed_forward

    def call(self, module, forward, args, kwargs):
        global _recording, _recorded
        # A block called by a stage being prepared or captured (a stage spanning several blocks) runs inside that stage's graph.
        if _recording or _gated() is not None or self.disabled is not None:
            return forward(*args, **kwargs)
        # not ready: the weights may still move with the plan of the model's first pass since its load. Until then a graph kept for a stage
        # whose weights stay where they are replays (resumable), and none is recorded
        replay_only = not self.ready()
        if replay_only and not (self.keys.get(id(module)) and self.resumable(module)):
            return forward(*args, **kwargs)
        if any(check() for check in _eager_checks):  # its blocks capture at the next step
            return forward(*args, **kwargs)
        if self.suspended:
            self._resume()
        method = getattr(forward, "__func__", forward)
        # The same call as the last one of this module on registered state only (an engine calling a stage on its persistent buffers): the
        # same argument objects at the same addresses, a graph with no output buffer, no LoRA copy nor lifetime transfer. Only the keys that
        # may change are read. Arguments that are not registered state are never kept (they would stay alive, and their moves rely on counts).
        memo = self.memo.get((id(module), id(args[0]) if args else None)) if not kwargs else None
        if (memo is not None and memo[0] is method and len(memo[1]) == len(args) and all(a is b for a, b in zip(args, memo[1]))
                and all(p is None or a.data_ptr() == p for a, p in zip(args, memo[2]))):
            weights, providers = self.weights_key(module), self._key_values()
            entry = memo[5]
            # its weights key is the same tuple object while the weights stay where they are (_graph_weights_key); an evicted graph leaves memo
            if (weights[0] is memo[3][0] and weights[1:] == memo[3][1:] and providers == memo[4] and not self.extra_inputs(module)
                    and not self._held_later(entry)):
                copies, borrowed, (bumped, copied_back), result, streams = memo[6]
                for static, leaf in copies:
                    static.copy_(leaf)
                entry.graph.replay()
                raw = torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())
                if raw not in streams:  # recording a stream again on the same buffers would change nothing
                    streams.append(raw)
                    stream = torch.cuda.current_stream()
                    for static in borrowed:
                        static.record_stream(stream)
                if bumped:
                    torch._C._increment_version(bumped)
                for leaf, static in copied_back:
                    leaf.copy_(static)
                return result
        leaves, spec = _flatten((args, kwargs))
        signature = _signature(leaves, self.holder_ids)
        extras = self.extra_inputs(module)
        extra_signature = _signature([holder[index] for holder, index in extras])
        positions = [index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)]
        input_signatures = [signature[index] for index in positions] + list(extra_signature)
        try:
            static_key, buffers = self._buffers(input_signatures, [leaves[index] for index in positions] + [None] * len(extras), arguments=True)
        except _OverlappingArgument as overlap:
            leaf = leaves[positions[overlap.index]]
            name = _argument_path(args, leaf, "args") or _argument_path(kwargs, leaf, "kwargs")
            raise ValueError(f"CUDA graph block call of '{self.name}' ({type(module).__name__}): argument {name} is a view whose elements share memory "
                             f"(shape {tuple(leaf.shape)}, stride {leaf.stride()}, e.g. from expand), which a graph's static buffer cannot hold. Pass the "
                             f"unexpanded tensor and expand it inside the block's forward (no cost), or make it contiguous before the call.") from None
        key = (id(module), spec if _SPEC_HASHABLE else repr(spec), signature, extra_signature, self.weights_key(module), self._key_values(), tuple(static_key), method)
        keys = self.keys.setdefault(id(module), {})
        entry = self.entries.get(key, None)
        check = None
        if entry is None and RELOCATE and keys:
            entry = self._relocate(module, key, keys)
            if entry is _AFTER_CALL:  # the block makes caches of its weights at its first call: eager now, its graph relocated after it
                if self.relocated >= RELOCATE_CHECK:
                    out = forward(*args, **kwargs)
                    self._relocate(module, key, keys, True)
                    return out
                check = self._eager_check(module, forward, leaves, spec)
                entry = self._relocate(module, key, keys, True)
                if entry is _AFTER_CALL or entry is None:
                    entry = check = None
            elif entry is not None and self.relocated <= RELOCATE_CHECK:
                check = self._eager_check(module, forward, leaves, spec)
        lifetimes = None
        if entry is not None and entry.lifetimes:
            lifetimes = self._consumable(args, kwargs, leaves, positions, buffers)
            if not set(entry.lifetimes).issubset(lifetimes):
                key = (*key, "retained-inputs")
                entry = self.entries.get(key)
                lifetimes = ()
        retained_output = entry is not None and any(k in self.borrowed and not _unshared(self.static[k]) for k in entry.static_key[len(buffers):])
        if replay_only and (entry is None or retained_output or self._held_later(entry)):
            return forward(*args, **kwargs)
        if retained_output or entry is not None and self._held_later(entry):  # its replay would overwrite a buffer the caller holds
            if diagnostics.enabled:
                diagnostics.note(self.name, "capture", f"again: {type(module).__name__}'s replay would overwrite a buffer its caller holds")
            self._evict(key, static_key)
            entry = None
        if entry is None:  # first call of this key: eager (it compiles and tunes the kernels, makes the caches of the weights), then captured
            if diagnostics.enabled and not retained_output:
                diagnostics.note(self.name, "capture", f"{diagnostics.key_change(key, [k for k in keys if k != key], _KEY_PARTS)} ({type(module).__name__})")
            if lifetimes is None:
                lifetimes = self._consumable(args, kwargs, leaves, positions, buffers)
            if len(keys) >= getattr(module, "_mm_graph_keys", MAX_KEYS):
                self._evict(next(iter(keys)), static_key)
            for ordinal, index in enumerate(positions):  # before the warmup, which then runs on the moved arguments
                if not _same_buffer(buffers[ordinal], leaves[index]) and _movable(leaves[index], buffers[ordinal]):
                    self._move(static_key[ordinal], leaves[index])
            _recording += 1
            _recorded = module
            try:
                from . import allocator
                if self.pool is None:
                    self.pool = torch.cuda.graph_pool_handle()
                with allocator.graph_warmup(self.pool):
                    plan = allocator.OutputPlan(self.pool)
                    try:
                        if self.verbose >= 2: # the warm-up's host time (its weights' load included) and GPU time, then its capture's host time
                            self._report_first_calls()
                            timing = [time.perf_counter(), (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))]
                            timing[1][0].record()
                        else:
                            timing = None
                        blas_key = (id(module), method, None if module.__dict__.get("_mm_graph_check_once", False) else signature)
                        try:
                            if blas_key in self.blas:  # decided at an earlier capture of the same call
                                if self.blas[blas_key]:
                                    _prepare_blas_stream(torch.cuda.current_stream())
                                out, consumed = _execute_lifetimes(forward, args, kwargs, lifetimes, leaves)
                            else:
                                blas = _BlasUse()
                                with blas:
                                    out, consumed = _execute_lifetimes(forward, args, kwargs, lifetimes, leaves)
                                self.blas[blas_key] = blas.used
                        except BaseException as error:
                            _name_phase(error, f"CUDA graph warmup of a block of '{self.name}' ({type(module).__name__}) failed")
                            raise
                        if timing is not None:
                            timing[1][1].record()
                            timing.append(time.perf_counter())
                        plan.pause()
                        if consumed:
                            # An escaped warmup result must not retain pages loaned by a static input: the preceding graph may
                            # write that input again before this graph can protect its retained outputs. Stabilize only overlapping
                            # results, after input claims were restored, so capture copies to independent output storage as usual.
                            flat, out_spec = _flatten(out)
                            for index, value in enumerate(flat):
                                if isinstance(value, torch.Tensor) and value.is_cuda and any(
                                        allocator.graph_storage_overlaps(value, leaves[position]) for position in consumed):
                                    flat[index] = value.clone()
                            out = pytree.tree_unflatten(flat, out_spec)
                            value = None
                            del flat
                        # Returned views keep execution storage alive: capture them with the ordinary owner's version counter.
                        self._capture_lifetimes, self._capture_output_plan = consumed, plan
                        shared = [leaves[index] for index in consumed if allocator.storage_shared(leaves[index])]
                        capture_started, self._capture_checked = time.perf_counter(), False
                        entry = self._leave_shared_chunks(shared) if shared else self._capture_room(module, forward, leaves, spec, signature, extras, extra_signature, out, static_key, buffers, not retained_output, self.blas[blas_key])
                        if entry is None and self._capture_output_plan is not None:  # a different allocation trace must not replay the proposed aliases
                            self._capture_output_plan = None
                            entry = self._capture_room(module, forward, leaves, spec, signature, extras, extra_signature, out, static_key, buffers, not retained_output, self.blas[blas_key])
                        if timing is not None:
                            self.first_calls.append((f"{type(module).__name__} #{self.captured + 1}", timing[2] - timing[0], timing[1], time.perf_counter() - capture_started, self._capture_checked, timing[0], diagnostics.key_change(key, [k for k in keys if k != key], _KEY_PARTS)))
                        if entry:
                            self.entries[key] = entry
                            entry.pass_key = _pass_of(module, leaves)
                            entry.weights = self._weight_ranges(module, key[4][1])  # (the ranges of its capture, also those it reads until relocated)
                            entry.moved = {}
                            self.passes.add(entry.pass_key)
                            self.captured += 1
                    finally:
                        self.__dict__.pop('_capture_lifetimes', None)
                        self.__dict__.pop('_capture_output_plan', None)
                        plan.close()
            finally:
                _recording -= 1
                _recorded = None
                self._prune()
            if entry:
                keys[key] = None
            return self._escape(out)
        keys[key] = keys.pop(key)  # most recently used
        if GRAPH_CACHE > 0 or self.keeping:
            self.passes.add(entry.pass_key)
        if (self.state_ids and not kwargs and not extras and not entry.lifetimes and not entry.emptied and len(entry.static_key) == len(entry.static)
                and len(leaves) == len(args) and all(leaf is arg and (not isinstance(arg, torch.Tensor) or id(arg) in self.state_ids) for leaf, arg in zip(leaves, args))):
            result = self._replay(entry, leaves, extras)
            if check is not None:
                self._check_relocated(check, result)
            # the replay of these arguments, as _replay does it: the copies of the inputs that are not their static buffers, the static
            # buffers to record on the stream, the arguments updated in place, and the outputs (arguments or constants: no output buffer)
            copies = [(static, leaves[index]) for index, static in zip(entry.positions, entry.static) if not _same_buffer(static, leaves[index])]
            borrowed = [self.static[k] for k in set(entry.static_key) if k in self.borrowed]
            mutated = [(leaves[entry.positions[index]], entry.static[index]) for index in entry.mutated]
            # the arguments updated in place: the static buffers themselves (registered state) take a new version (none for inference tensors), the others a copy back
            mutated = ([leaf for leaf, static in mutated if _same_buffer(leaf, static) and not leaf.is_inference()], [(leaf, static) for leaf, static in mutated if not _same_buffer(leaf, static)])
            self.memo[(id(module), id(args[0]) if args else None)] = (method, args, tuple(arg.data_ptr() if isinstance(arg, torch.Tensor) else None for arg in args), key[4], key[5], entry,
                                     (copies, borrowed, mutated, result, [torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())]))
            return result
        result = self._replay(entry, leaves, extras)
        if check is not None:
            self._check_relocated(check, result)
        if entry.emptied:
            handoffs = _handoffs(args, kwargs)
            for index in entry.emptied:
                container = handoffs.get(id(leaves[index]))
                if container is not None:
                    container.clear()
        return result

    def _move(self, key, leaf):
        # The caller's tensor takes the storage of its static buffer, which then serves no other call while the caller holds it (borrowed).
        static = self.static[key]
        static.copy_(leaf)
        leaf.record_stream(torch.cuda.current_stream())
        leaf.set_(static.untyped_storage(), static.storage_offset(), static.shape, static.stride())
        self.borrowed.add(key)

    def free_buffer(self, shape, dtype, device):
        # free_buffer(): the first static buffer of this contiguous signature that no caller holds
        from . import allocator
        shape = tuple(shape)
        stride, step = [], 1
        for size in reversed(shape):
            stride.append(step)
            step *= size
        device = torch.device(device)
        device = torch.device(device.type, torch.cuda.current_device() if device.index is None else device.index)
        for key in self.static_by_base.get(((shape, tuple(reversed(stride)), dtype, device), 0), ()):
            if key not in self.state_keys and (key not in self.borrowed or _unshared(self.static[key])):
                if key in self.borrowed:
                    allocator.prepare_reuse(self.static[key])
                self.borrowed.add(key)
                return self.static[key]
        return None

    def _free_static(self, leaf):
        # the static buffer that a block call would give this tensor (first of its signature), when no caller holds it
        for key in self.static_by_base.get((_signature((leaf,))[0], 0), ()):
            if key not in self.state_keys and (key not in self.borrowed or _unshared(self.static[key])) and _movable(leaf, self.static[key]):
                return key
        return None

    def pooled(self, fn, args, kwargs):
        from . import allocator
        if self.suspended:
            self._resume()
        if self.pool is None:  # a stage before the first captures: its temporaries give the pool its first memory, which they would keep from it
            self.pool = torch.cuda.graph_pool_handle()
        live = allocator.pool_live(self.pool)
        with allocator.graph_warmup(self.pool), _BlasUse():
            out = fn(*args, **kwargs)
        holders, kept = {}, 0
        for leaf in _flatten(out)[0]:
            if isinstance(leaf, torch.Tensor) and leaf.is_cuda and allocator.in_pool(leaf, self.pool):
                holders.setdefault(_storage(leaf), {})[id(leaf)] = leaf
        for tensors in holders.values():
            tensors = list(tensors.values())
            leaf = tensors[0]
            key = self._free_static(leaf) if len(tensors) == 1 else None
            if key is not None:
                if key in self.borrowed:
                    allocator.prepare_reuse(self.static[key])
                self._move(key, leaf)
                continue
            storage = leaf.untyped_storage()
            if torch._C._storage_Use_Count(storage._cdata) != len(tensors) + 1:
                raise RuntimeError(f"A pooled stage of '{self.name}' returned a tensor whose graph-pool storage is also held elsewhere (a view kept by the "
                                   f"stage, a cache): the next graph replay would overwrite it.")
            if not self.entries and len(tensors) == 1 and _adoptable(leaf, self) and leaf.numel() * leaf.element_size() >= MOVE_BYTES:
                # before any capture no replay can overwrite it: a large output (a hidden state) stays in the pool, where the first block call
                # that takes it adopts it as its static buffer (no copy beside it)
                kept += 1
                continue
            with allocator.pool_allocations(self._side()):  # (a block may adopt it as its static buffer)
                copy = torch.UntypedStorage(storage.nbytes(), device=leaf.device)
            copy.copy_(storage)
            for tensor in tensors:
                tensor.set_(copy, tensor.storage_offset(), tensor.shape, tensor.stride())
            del storage
        after = allocator.pool_live(self.pool)
        left = after - live - kept
        if left:
            raise RuntimeError(f"A pooled stage of '{self.name}' kept {left} allocation(s) in the graph pool beyond its outputs (a cache filled or a tensor "
                               f"stored elsewhere), which the next graph replay would overwrite: fill such caches outside the stage. (Pool allocations "
                               f"{live} before, {after} after, {kept} outputs kept; a capture running: {allocator.capture_running()}.)")
        return out

    def _consumable(self, args, kwargs, leaves, positions, buffers):
        from . import allocator
        if allocator.active != "vmm":
            return ()
        handoffs = _handoffs(args, kwargs)
        eligible = []
        for ordinal, index in enumerate(positions):
            source, buffer = leaves[index], buffers[ordinal]
            if (id(source) not in handoffs or not source.is_cuda or source.numel() * source.element_size() < 32 * 1024 * 1024 or
                    not _same_buffer(source, buffer) or sum(value is source for value in leaves) != 1):
                continue
            # Account only for MMGP's references, this call's flattened arguments/buffers, and the transferring list.
            # Any additional Python owner or storage/view owner keeps the input protected.
            expected = self._tensor_refs.get(id(source), 0) + 4 + sum(value is source for value in buffers) + int(source is buffer)
            if sys.getrefcount(source) != expected or source._use_count() != 1:
                continue
            storage = source.untyped_storage()
            if (source.storage_offset() != 0 or storage.nbytes() != source.numel() * source.element_size() or
                    torch._C._storage_Use_Count(storage._cdata) != 2 + int(source is not buffer) or sys.getrefcount(storage) != 3):
                continue
            if not allocator.lifetime_available(source):
                continue
            eligible.append(index)
        return tuple(eligible)

    def _outputs(self, leaves, out):
        # per output leaf: ("argument", index of the argument it is), its signature, or None if it is not a tensor
        by_pointer = {leaf.data_ptr(): (index, leaf) for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)}
        outputs = []
        for leaf in _flatten(out)[0]:  # an output that is an argument (its storage, shape and strides) is returned as the caller's tensor
            if isinstance(leaf, torch.Tensor):
                index, argument = by_pointer.get(leaf.data_ptr(), (None, None))
                same = argument is not None and leaf.dtype == argument.dtype and leaf.shape == argument.shape and leaf.stride() == argument.stride()
                outputs.append(("argument", index) if same else _signature((leaf,))[0])
            else:
                outputs.append(None)
        return outputs

    def _evict(self, key, keep=()):
        del self.keys[key[0]][key]
        entry = self.entries.pop(key)
        self._forget(entry)
        self._prune(keep)

    def _forget(self, *entries):
        # the fast path of call() replays only graphs still in entries
        for memo_key in [memo_key for memo_key, memo in self.memo.items() if memo[5] in entries]:
            del self.memo[memo_key]

    def _escape(self, out):
        """The result of a key's first call (eager, in the graph pool) leaves the pool: the scratch of the graphs captured before may lie
        there, which their replays overwrite while the caller still holds it (the output of a block kept while the block runs for another
        guidance branch). Its tensors in the pool that are no static buffer are copied to ordinary memory, once per capture."""
        from . import allocator
        if self.pool is None or allocator.active != "vmm" or not ESCAPE_WARMUP:
            return out
        flat, spec = _flatten(out)
        escaped = [leaf.clone() if isinstance(leaf, torch.Tensor) and leaf.is_cuda and _static_storages.get(_storage(leaf)) is None and allocator.in_pool(leaf, self.pool)
                   else leaf for leaf in flat]
        return pytree.tree_unflatten(escaped, spec)

    def _held_later(self, entry):
        """Whether a caller still holds an output buffer that a capture after this graph's put in the pool: its replay writes its scratch,
        which may lie over it (the output of a block kept by the caller while the block runs for another guidance branch, whose graph an
        earlier pass captured). The graph is then captured again, its scratch avoiding the buffers alive (no copy of them)."""
        return RECAPTURE_HELD and bool(self.later) and any(seq > entry.seq and not _unshared(self.static[key]) for key, seq in self.later.items())

    def _check_relocated(self, check, result):
        name, expected = check
        found = _flatten(result)[0]
        pairs = [(a, b) for a, b in zip(found, expected) if isinstance(a, torch.Tensor)]
        bad = [(a.float() - b.float()).abs().max().item() for a, b in pairs if not torch.equal(a, b)]
        line = f"[MMGP] relocation check '{self.name}' ({name}): " + (f"{len(pairs)} outputs identical to the eager call" if not bad and len(found) == len(expected)
                                                                     else f"MISMATCH in {len(bad)} of {len(pairs)} outputs (max difference {max(bad, default=0):.4g})")
        tqdm.write(line)
        if diagnostics.enabled and bad:
            diagnostics.note(self.name, "relocation check failed", line)

    def _eager_check(self, module, forward, leaves, spec):
        # MMGP_GRAPH_RELOCATE_CHECK: the eager call on copies of its arguments, for the comparison with the relocated graph's replay; the
        # registered state it reads and updates (a block's residual stream, its caches) saved to RAM before it and put back after it, so that the
        # replay starts from the same state
        from . import allocator
        state = [t for t in {_storage(t): t for ts in self.state.values() for t in ts if t.is_cuda}.values() if allocator.held_mapped(t) is not False]  # (a suspended one: not read now)
        saved = [t.to("cpu", copy=True) for t in state]
        copied = [leaf.clone() if isinstance(leaf, torch.Tensor) and id(leaf) not in self.state_ids else leaf for leaf in leaves]
        check_args, check_kwargs = pytree.tree_unflatten(copied, spec)
        outputs = [leaf.clone() if isinstance(leaf, torch.Tensor) else leaf for leaf in _flatten(forward(*check_args, **check_kwargs))[0]]
        for t, ram in zip(state, saved):
            t.copy_(ram)
        return type(module).__name__, outputs

    def _weight_ranges(self, module, adapters=()):
        # name -> address range (start, bytes) of the tensors a block's graph reads besides its arguments (weight_tensors) and of the GPU copies
        # of its active LoRA factors, a name standing for the same role wherever the block is loaded
        ranges = {name: (t.data_ptr(), t.numel() * t.element_size()) for name, t in self.weight_tensors(module, named=True) if t.is_cuda and t.numel()}
        for path, sub in module.named_modules():
            data = sub.__dict__.get("_mm_lora_data")
            if data:
                for name in (*(adapter + "_GPU" for adapter in adapters), "joined_GPU"):
                    for index, t in enumerate((data.get(name) or ())[:4]):
                        if isinstance(t, torch.Tensor) and t.is_cuda and t.numel():
                            ranges[(path, name, index)] = (t.data_ptr(), t.numel() * t.element_size())
        return ranges

    def _relocate(self, module, key, keys, after_call=False):
        """A graph of this call whose block's weights were elsewhere, moved to their new addresses (mmgp.graph_relocate) and kept under this key
        instead of a capture: its key differs only by the weights' tensors (same arguments, LoRA adapters and multipliers, key providers and
        static buffers), the block has every tensor it read (same roles, same sizes; LoRA copies included), none read through a device-side
        table (expert banks), and its graph keeps a template it owns. A graph whose weights are gone is taken first. None when there is none
        or it cannot be relocated (a capture follows); _AFTER_CALL when the block lacks tensors its first call makes (caches of the weights,
        e.g. converted scales): it runs eagerly once, then this is called again with after_call."""
        from . import graph_relocate
        weights = key[4]
        if not KEEP_TEMPLATES or not graph_relocate.available():
            return None
        candidates = [old for old in keys if old != key and old[:4] == key[:4] and old[5:] == key[5:] and old[4][1:] == weights[1:]]
        if not candidates or any(type(sub).__name__ == "ExpertBank" for sub in module.modules()):
            return None
        candidates.sort(key=lambda old: self.alive is None or self.alive(old[4]))  # (False first: graphs that can no longer replay)
        current, pending = None, False
        for old in candidates:
            entry = self.entries.get(old)
            if entry is None or entry.graph._seeded or getattr(entry, "weights", None) is None:
                continue
            current = self._weight_ranges(module, weights[1]) if current is None else current
            missing = [name for name in entry.weights if name not in current]
            # a tensor of the block when this graph was captured that this one does not read (a cache of the weights another call made: the
            # FP32 scales of the caption projections, made when a caption is encoded, beside the graphs of the steps): no longer its concern
            if missing and graph_relocate.references(entry.graph.raw_cuda_graph(), [entry.weights[name] for name in missing]) is False:
                entry.weights = {name: span for name, span in entry.weights.items() if name not in missing}
                entry.moved = {name: start for name, start in entry.moved.items() if name not in missing}
            if any(name not in current for name in entry.weights):
                if after_call:  # (tensors its graph read that this block does not make)
                    entry.weights = None
                else:
                    pending = True
                continue
            if any(current[name][1] != size for name, (_, size) in entry.weights.items()):
                continue
            # from the addresses of its capture (entry.weights, never changed): the template stays as captured, each relocation rewrites a copy
            moved = [(name, start) for name, (start, _) in entry.weights.items() if current[name][0] != entry.moved.get(name, start)]
            if moved:
                # Check all aliases of the captured addresses, including a view that kept its address.
                moves = [(start, size, current[name][0]) for name, (start, size) in entry.weights.items()]
                if all(start == new for start, _, new in moves):
                    moves = []  # back at the original placement: reuse the unmodified template
                count = entry.graph.relocate(moves)
                if count is None:
                    entry.weights = None  # never tried again: its nodes are not read again at each miss
                    continue
            del self.entries[old], keys[old]
            self.entries[key], keys[key] = entry, None
            self._forget(entry)
            entry.moved = {name: current[name][0] for name in entry.weights}
            self.relocated += 1
            if diagnostics.enabled:
                diagnostics.note(self.name, "relocated", f"{len(moved)} tensors moved, {count} addresses rewritten ({type(module).__name__})" if moved and moves
                                 else f"{len(moved)} tensors moved back to the addresses of its capture ({type(module).__name__})" if moved
                                 else f"the same addresses, new tensors ({type(module).__name__})")
            return entry
        return _AFTER_CALL if pending else None

    def forget_storage(self, tensors):
        """The graphs whose static buffers adopted these tensors' storage go, with those buffers: their owner drops them (a cache leaving the
        VRAM) and gets the memory back. The blocks capture their graphs again at their next calls."""
        pointers = {tensor.untyped_storage().data_ptr() for tensor in tensors}
        keys = {key for key, buffer in self.static.items() if buffer.untyped_storage().data_ptr() in pointers}
        if keys:
            for key in [key for key, entry in self.entries.items() if not keys.isdisjoint(entry.static_key)]:
                self._evict(key)
            self._prune()

    def _prune(self, keep=()):
        used = set(keep) | {k for entry in self.entries.values() for k in entry.static_key}
        if any(k not in used for k in self.static):
            self.static = {k: buffer for k, buffer in self.static.items() if k in used}
            self.later = {k: seq for k, seq in self.later.items() if k in used}
            self.static_by_buffer, self.static_by_base = {}, {}
            for key, buffer in self.static.items():
                self._index_buffer(key, buffer)
            storages = {_storage(buffer) for buffer in self.static.values()}
            self.extra_roots = {slot: root for slot, root in self.extra_roots.items() if _storage(root) in storages}
        self.borrowed.intersection_update(used)
        self.state_keys.intersection_update(used)
        refs = {}
        for buffer in self.static.values():
            refs[id(buffer)] = refs.get(id(buffer), 0) + 1
        for entry in self.entries.values():
            for buffer in (*entry.static, *entry.extra_static, *entry.outputs):
                if isinstance(buffer, torch.Tensor):
                    refs[id(buffer)] = refs.get(id(buffer), 0) + 1
        self._tensor_refs = refs

    def _index_buffer(self, key, buffer):
        self.static_by_buffer.setdefault((key[0], buffer.data_ptr()), []).append(key)
        self.static_by_base.setdefault(key[:2], []).append(key)

    def _buffers(self, signatures, sources, counts=None, arguments=False):
        # static buffers, shared by the graphs (they run one after the other) for each signature and occurrence in a call; not inference
        # tensors, whose version counters show the in-place updates of the arguments. An argument whose elements share memory (an expanded
        # view) cannot be copied into a buffer of its layout: arguments=True reports it (checked only when a buffer is created).
        # Extra inputs (LoRA factors of any rank, source None) are filled before each replay: those of one size class share memory between
        # calls, as graphs run one after the other, instead of a buffer per shape that would keep nearly all of them in VRAM.
        counts, keys, buffers = {} if counts is None else counts, [], []
        for signature, source in zip(signatures, sources):
            slot = _extra_slot(signature) if arguments and source is None else None
            base = (signature, counts.setdefault(signature, 0)) if slot is None else (("extra", signature), counts.setdefault(slot, 0))
            counts[signature if slot is None else slot] += 1
            # Prefix tensors can keep hundreds of adopted buffers alive. A replay usually names an existing buffer exactly;
            # look it up directly instead of scanning every other layer's buffers for every argument.
            matching = None if source is None else next((k for k in self.static_by_buffer.get((signature, source.data_ptr()), ())
                                                        if _same_buffer(self.static[k], source)), None)
            if matching is not None:
                key = matching
            else:
                candidates = [k for k in self.static_by_base.get(base, ()) if k not in keys]
                state = arguments and source is not None and id(source) in self.state_ids  # its owner keeps it at this address until release_state: the graphs read it in place, never a copy
                key = None if state else next((k for k in candidates if k not in self.state_keys and (k not in self.borrowed or _unshared(self.static[k]))), None)
            if key in self.borrowed and matching is None:
                from . import allocator
                allocator.prepare_reuse(self.static[key])
            if key is None:
                key = (*base, 1 + max((k[2] for k in candidates), default=-1))
                shape, stride, dtype, device = signature
                if arguments and source is not None and torch._debug_has_internal_overlap(source) == 1:
                    raise _OverlappingArgument(len(keys))
                # graphs kept between generations: buffers of their own in the pool, which gives its VRAM back while the blocks are unloaded.
                # An input buffer made once graphs were captured in the pool (a block captured after the input stage that feeds it) is made
                # outside it, as _escape moves outputs: the scratch of those graphs may lie on the pool's free memory, which their replays
                # overwrite (a buffer that its argument keeps, e.g. a RoPE table, is not filled again before the next replays)
                from . import allocator
                late = arguments and bool(self.entries) and self.pool is not None and allocator.active == "vmm"  # only the VMM allocator shares a pool's free memory
                pooled = (GRAPH_CACHE > 0 or self.keeping) and allocator.active == "vmm" and not late
                if pooled and self.pool is None:
                    self.pool = torch.cuda.graph_pool_handle()
                # a source in the pool already (a warmup output) is adopted too: the capture then writes into it (OutputPlan), with no copy. A
                # late input of graphs kept between generations is adopted only from the side pool, suspended with them (not ordinary memory)
                side = None if pooled or not late else self._side()
                if state:
                    self.static[key] = _buffer_alias(source)
                    self.state_keys.add(key)
                elif (source is not None and (getattr(source, "_mm_state_ring", False)  # a dynamic state ring's tensor, dropped by the ring before it frees it
                                              or (allocator.in_pool(source, self.pool) if pooled else allocator.in_pool(source, side) if side is not None
                                                  else not (late and allocator.in_pool(source, self.pool))))
                        and _adoptable(source, self)):
                    self.static[key] = _buffer_alias(source)
                    self.borrowed.add(key)
                elif slot is not None:
                    with torch.inference_mode(False), allocator.pool_allocations(self.pool if pooled else self._side()):
                        root = self.extra_roots.get((*slot, base[1]))
                        if root is None:
                            root = self.extra_roots[(*slot, base[1])] = torch.empty(slot[0], dtype=torch.uint8, device=device)
                        self.static[key] = root[:math.prod(shape) * dtype.itemsize].view(dtype).view(shape)
                else:
                    with torch.inference_mode(False), allocator.pool_allocations(self.pool if pooled else self._side()):
                        self.static[key] = torch.empty_strided(shape, stride, dtype=dtype, device=device)
                self.static[key]._mm_graphs = weakref.ref(self)
                _static_storages[_storage(self.static[key])] = self.static[key]
                self._index_buffer(key, self.static[key])
                buffer_id = id(self.static[key])
                self._tensor_refs[buffer_id] = self._tensor_refs.get(buffer_id, 0) + 1
            keys.append(key)
            buffers.append(self.static[key])
        return keys, buffers

    def _leave_shared_chunks(self, tensors):
        """Memory allocated during this warmup or capture stayed (a library's cache): it lies on a chunk that one of these tensors had lent for
        the call, and each would overwrite the other. The tensors move to memory of their own, with their content (a capture runs nothing,
        and a consumed input has none left to lose). The graphs go, as they may use these buffers at their old addresses; this call's is
        captured at its next one, and finds the cache already there."""
        from . import allocator
        if ("shared chunk", self.name) not in _reported:
            _reported.add(("shared chunk", self.name))
            tqdm.write(f"[MMGP] A library kept memory it allocated during a CUDA graph capture of '{self.name}': its graphs are captured again.")
        self.clear()
        moved = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            copy = moved.get(storage.data_ptr())
            if copy is None:
                with allocator.normal_allocations():
                    copy = moved[storage.data_ptr()] = torch.UntypedStorage(storage.nbytes(), device=tensor.device)
                copy.copy_(storage)
            tensor.set_(copy, tensor.storage_offset(), tensor.shape, tensor.stride())
        return False

    def _capture(self, module, forward, leaves, spec, signature, extras, extra_signature, warm_output, static_key, buffers, adopt_outputs, blas=False):
        from . import allocator
        entry = _Graph()
        self.captures += 1
        entry.seq = self.captures
        outputs = self._outputs(leaves, warm_output)
        entry.positions = [index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)]
        out_signatures = [output for output in outputs if output is not None and output[0] != "argument"]
        counts = {}
        for sig in [signature[index] for index in entry.positions] + list(extra_signature):
            counts[sig] = counts.get(sig, 0) + 1
        out_sources = [leaf if adopt_outputs else None for leaf, output in zip(_flatten(warm_output)[0], outputs) if output is not None and output[0] != "argument"]
        known = set(self.static)
        output_keys, output_buffers = self._buffers(out_signatures, out_sources, counts)
        for key in output_keys:
            if key not in known and self.pool is not None and allocator.active == "vmm" and allocator.in_pool(self.static[key], self.pool):
                self.later[key] = entry.seq
        # An output given an existing static buffer of its signature (the input buffer of the block it feeds, captured before it): the warmup
        # output moves there before the capture, as an input does, instead of staying beside it (and of escaping the pool by a copy), and the
        # capture makes the output on that buffer's memory (OutputPlan.bind_to): no copy of it beside the buffer, nor at each replay,
        # whatever the order in which the stages were captured.
        plan = self._capture_output_plan
        for key, source, buffer in zip(output_keys, out_sources, output_buffers):
            if (source is not None and not _same_buffer(source, buffer) and key in known and allocator.active == "vmm" and allocator.in_pool(source, self.pool)
                    and torch._C._storage_Use_Count(source.untyped_storage()._cdata) == 2 and (key not in self.borrowed or _unshared(buffer))):
                warmup_pointer = source.untyped_storage().data_ptr()
                self._move(key, source)
                if plan is not None:
                    plan.bind_to(warmup_pointer, buffer)
        if plan is not None:
            for source, buffer in zip(out_sources, output_buffers):
                if source is not None and _same_buffer(source, buffer) and _adoptable(source, self):
                    plan.bind(buffer)
        entry.static_key = static_key + output_keys
        buffers = buffers + output_buffers
        inputs = len(entry.positions)
        entry.static, entry.extra_static = buffers[:inputs], buffers[inputs:inputs + len(extras)]
        out_buffers = iter(buffers[inputs + len(extras):])
        static_leaves = list(leaves)
        for index, static in zip(entry.positions, entry.static):  # a capture runs nothing: the buffers need no values
            static_leaves[index] = static
        args, kwargs = pytree.tree_unflatten(static_leaves, spec)
        versions = [static._version for static in entry.static]
        # a module whose calls read the same tensors whatever their shapes (_mm_graph_check_once, e.g. an LLM's decoding passes of any length)
        # has its reads checked at its first capture only
        # per code path: blocks of the same structure (their submodules' classes, e.g. a model's 50 identical blocks, not a full-attention
        # and a linear-attention layer of one class) run the same operations, so one check covers them all
        path = module.__dict__.get("_mm_graph_path")
        if path is None:
            path = module._mm_graph_path = tuple(type(child) for child in module.modules())
        checked_key = (path, getattr(forward, "__func__", forward), None if module.__dict__.get("_mm_graph_check_once", False) else signature)
        if checked_key in self.checked:
            check = contextlib.nullcontext()
        else:  # costly (each operation goes through Python): once per code path, which other weights capture again
            allowed = {_storage(t) for t in buffers} | {_storage(t) for t in _constants}
            allowed.update(_storage(t) for tensors in self.state.values() for t in tensors)
            allowed.update(_storage(t) for t in self.weight_tensors(module) if t.is_cuda)
            check = _ReadCheck(allowed)
            self._capture_checked = True
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        entry.graph = Graph(self)
        failed = f"CUDA graph capture of a block of '{self.name}' ({type(module).__name__}) failed"
        # torch.cuda.graph would synchronize the device and empty the allocator cache before each capture, which no capture needs
        originals = [holder[index] for holder, index in extras]
        for (holder, index), static in zip(extras, entry.extra_static):
            holder[index] = static
        if not _autotune_guarded:
            _guard_triton_autotune()
        global _capturing
        stream = capture_stream(torch.cuda.current_device(), blas)
        with torch.cuda.stream(stream):
            entry.graph.capture_begin(self.pool, capture_error_mode="thread_local")
            _capturing = True
            if plan is not None:
                plan.capture()
            plan_valid = True
            _capture_pools.append(self.pool)
            try:
                with check:
                    handoffs = _handoffs(args, kwargs) if self._capture_lifetimes else {}
                    output, entry.lifetimes = _execute_lifetimes(forward, args, kwargs, self._capture_lifetimes, static_leaves)
                    entry.emptied = tuple(index for index in entry.lifetimes if not handoffs[id(static_leaves[index])])
                    out_leaves, entry.out_spec = _flatten(output)
                    del output
                    entry.outputs = []
                    for leaf, output in zip(out_leaves, outputs):  # the other outputs are copied to static buffers, which leaves the memory of
                        if output is None:  # the tensors of the block to the next captures
                            entry.outputs.append(None)
                        elif output[0] == "argument":
                            entry.outputs.append(entry.positions.index(output[1]))
                        else:
                            static = next(out_buffers)
                            if not allocator.same_graph_storage(leaf, static):
                                static.copy_(leaf)
                            entry.outputs.append(static)
                    entry.out_leaves = [None if isinstance(leaf, torch.Tensor) else leaf for leaf in out_leaves]
                    del out_leaves
                    leaf = None
            except BaseException as error:
                with contextlib.suppress(Exception):  # the stream leaves the capture, which the error has invalidated
                    entry.graph.capture_end()
                _name_phase(error, failed)
                raise
            finally:
                if plan is not None:
                    plan_valid = plan.finish()
                _capturing = False
                _capture_pools.pop()
                for (holder, index), original in zip(extras, originals):
                    holder[index] = original
            try:
                entry.graph.capture_end()
            except Exception as error:
                raise RuntimeError(f"{failed}: {error}") from error
        lent = [source for source in out_sources if source is not None] if plan is not None else []
        shared = [tensor for tensor in (*lent, *(leaves[index] for index in entry.lifetimes)) if allocator.storage_shared(tensor)]
        if shared:
            return self._leave_shared_chunks(shared)
        if not plan_valid:
            return None
        if isinstance(check, _ReadCheck):
            if check.unknown:
                raise RuntimeError(f"CUDA graph capture of a block of '{self.name}' ({type(module).__name__}): it reads tensors that are neither "
                                   f"its weights nor its arguments, whose addresses may change between replays:\n" + "\n".join(check.unknown))
            self.checked.add(checked_key)
        entry.mutated = [index for index, (static, version) in enumerate(zip(entry.static, versions)) if static._version != version]
        if not self.reported:
            tqdm.write(f"[MMGP] CUDA graphs of the blocks of '{self.name}' are being captured.")
            self.reported = True
        self.captures += 1
        from .offload import report_progress
        report_progress("Capturing CUDA Graphs", self.captures)
        return entry

    def _capture_room(self, *args):
        """_capture, made again once the VRAM it missed is freed: a capture runs nothing, so one that ran short loses only its graph (the warmup
        computed the call's result). Once it has ended, the memory comes as for an eager allocation (memory_pressure.make_room: the allocator's
        cache, then the blocks the automatic preload releases, never those of this stage). Its pool spills into system RAM (spill mode) only
        at the last attempt, once nothing more is freed: a graph replays its scratch in RAM over the bus at every pass (13 times slower than
        releasing blocks, specs/GRAPH_SHORTAGES_20261114.md). Its error is raised when that attempt fails too."""
        from . import allocator, memory_pressure
        if LEGACY_SHORTAGES or allocator.active != "vmm":
            return self._capture(*args)
        last = False
        for attempt in range(CAPTURE_ATTEMPTS):
            last = last or attempt == CAPTURE_ATTEMPTS - 1
            try:
                with contextlib.nullcontext() if last else allocator.capture_spill_later():
                    return self._capture(*args)
            except BaseException as error:
                if last or not _out_of_memory(error):
                    raise
                allocator.end_failed_captures()
                # the allocation refused, or for the driver's own memory (the graph's instantiation) what the allocator leaves free for it
                size = allocator.last_oom() if "CUDA out of memory" in str(error) else memory_pressure.HEADROOM
                last = not memory_pressure.make_room(size, torch.cuda.current_device())
                if not last and ("capture again", self.name) not in _reported:
                    _reported.add(("capture again", self.name))
                    tqdm.write(f"[MMGP] VRAM short during a CUDA graph capture of '{self.name}': captured again once memory was freed.")

    def _key_values(self):
        # the key providers' values: the global ones, then those of this model's own state (scoped)
        return tuple(provider() for provider in _key_providers) + tuple(provider(self) for provider in _scoped_key_providers)

    def _report_first_calls(self, wait=False):
        # verbose 2: the first calls timed whose warm-up GPU work is done (all of them with wait), one line each
        while self.first_calls and (wait or self.first_calls[0][2][1].query()):
            name, warm, events, capture, checked, started, change = self.first_calls.pop(0)
            events[1].synchronize()
            tqdm.write(f"[MMGP] '{self.name}' first call of {name} at {started:.3f} s ({change}): eager warm-up {warm * 1e3:.0f} ms of host time, {events[0].elapsed_time(events[1]):.0f} ms on the GPU; "
                       f"capture {capture * 1e3:.0f} ms of host time{' (its reads checked, each operation through Python)' if checked else ''}")

    def _replay(self, entry, leaves, extras):
        from . import allocator
        if self.first_calls:
            self._report_first_calls(wait=True)
        for key in entry.static_key[len(entry.static) + len(entry.extra_static):]:
            if key in self.borrowed:
                allocator.prepare_reuse(self.static[key])
        for ordinal, (index, static) in enumerate(zip(entry.positions, entry.static)):
            if _same_buffer(static, leaves[index]):
                continue
            if _movable(leaves[index], static):
                self._move(entry.static_key[ordinal], leaves[index])
            else:
                static.copy_(leaves[index])
        if extras:
            torch._foreach_copy_(entry.extra_static, [holder[index] for holder, index in extras])
        entry.graph.replay()
        stream = torch.cuda.current_stream()
        for key in set(entry.static_key):
            if key in self.borrowed:
                self.static[key].record_stream(stream)
        for index in entry.mutated:
            if not _same_buffer(leaves[entry.positions[index]], entry.static[index]):
                leaves[entry.positions[index]].copy_(entry.static[index])
            else:
                torch.autograd.graph.increment_version(leaves[entry.positions[index]])
        output_keys = iter(entry.static_key[len(entry.static) + len(entry.extra_static):])
        out = [leaf if output is None else leaves[entry.positions[output]] if isinstance(output, int) else
               _buffer_alias(output) if next(output_keys) in self.borrowed else output.clone()
               for leaf, output in zip(entry.out_leaves, entry.outputs)]
        return pytree.tree_unflatten(out, entry.out_spec)
