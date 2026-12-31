"""Automatic CUDA graphs of the blocks of the towers (the repeated layers of a transformer): the host work of a block call (Python,
kernel launches) is recorded once and replayed, for models whose steps are short enough for the host to be the bottleneck.

Inside `scope()` (the denoising loop of a model; elsewhere blocks run as usual), each call of a block is keyed by the tensor objects of
its weights, its LoRA layout and active mask (exact scales for host coefficients), tensor shapes, other argument values and the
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

An in-place block may declare cuda_graph_template_key(self). Matching non-None keys promise the same CUDA commands and scalar
arguments for the same graph inputs and weight layouts, with only the weight addresses varying. Include per-layer choices, including
those of kernels outside PyTorch dispatch. MMGP additionally checks the eager calls and buffer identities. A mismatch captures normally.
Tower setup groups interleaved blocks by module structure and parameter shapes. A unique layout skips the comparison trace.
A repeated layout keeps a candidate per signature and still has to pass every runtime check.
For first-call replay, declare cuda_graph_replay_key(self, *args, **kwargs) instead. A matching non-None result also guarantees
that the block needs no per-layer warmup or Python side effects and reads only the declared weights and inputs. By default
it returns and mutates only its first tensor. Set cuda_graph_replay_outputs = "inputs" for a fixed tree of input aliases and
constant metadata, with a fixed set of updates to returned tensors. A block can request cuda_graph_stage_ring = True for
read-only transient ring inputs or name small, read-only parameters to stage in cuda_graph_stage_parameters.

A model's own loop over a tower (run_blocks) replays each run of consecutive blocks kept in VRAM as one graph, while the blocks streamed
in between go through the hooks that transfer them.
"""
import contextlib
import copy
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
from torch.utils import _pytree as python_pytree
from torch.utils._python_dispatch import TorchDispatchMode
from . import diagnostics, graph_loop, lora_schedule, memory_pressure, runtime


# Select one backend for the lifetime of every TreeSpec (including graph keys and
# output aliases). The Python registry also registers dataclasses with optree.
pytree = python_pytree
if os.environ.get("MMGP_GRAPH_CXX_PYTREE", "1") != "0":
    try:
        from torch.utils import _cxx_pytree as pytree
    except ImportError:
        pass  # optree is optional in PyTorch

MAX_KEYS = 12  # graphs kept per block, the least recently used dropped first: weight locations, CFG branches of other lengths, resolutions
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
COPY_BLOCKS = os.environ.get("MMGP_GRAPH_TEMPLATES", "1") != "0"
EARLY_REPLAY = os.environ.get("MMGP_GRAPH_EARLY_REPLAY", "1") != "0"
TEMPLATE_CHECK = int(os.environ.get("MMGP_GRAPH_TEMPLATE_CHECK", "0"))
RECAPTURE_HELD = True  # comparison switch: a graph whose replay may overwrite a buffer held since a later capture is captured again
_SCALARS = (bool, int, float, str, type(None), torch.dtype, torch.device)


# A denoiser can pause between blocks inside scope() while a different
# worker runs an LLM. Each worker enters its own scopes and reads its own gates.
class _ScopeState(threading.local):
    depth = 0
    recording_graph = None
    blocked = None  # _PENDING until a gated scope's first graphed call
    pause = None


_scope = _ScopeState()
# New recordings share a capture stream and the stage protected from eviction. A different worker
# (e.g. live transcription beside decoding) can still replay its own graphs while that stage records.
_recording_lock = threading.Lock()
_recording = 0  # thread recording the stage, or 0
_key_providers = []
_scoped_key_providers = []  # provider(graphs) -> hashable: a state of one model, part of its own graphs' keys only (register_key(scoped=True))
_gates = []
_eager_checks = []  # register_eager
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
    if enabled and _scope.depth == 0:
        _scope.blocked = _PENDING if gated else None
    _scope.depth += bool(enabled)
    try:
        yield
    finally:
        _scope.depth -= bool(enabled)


def reset_gates():
    """The gates of the current scope are read again at its next graphed call: a decision they follow is taken inside the scope, after
    graphed calls (a model's preparation) that read them before it."""
    if _scope.depth:
        _scope.blocked = _PENDING


def _gated():
    """The reason the current scope's blocks are not graphed, None if they are: its gates read at the first call that asks."""
    reason = _scope.blocked
    if reason is _PENDING:
        _scope.blocked = reason = next((reason for reason in (gate() for gate in _gates) if reason), None)
        if reason is not None and reason not in _reported:
            _reported.add(reason)
            tqdm.write(f"[MMGP] CUDA graphs are off: {reason}.")
    return reason


def recording():
    """True while a block of a graphed model runs to be captured (its first, eager call and its capture): a kernel launched outside
    PyTorch's current stream (e.g. on the legacy default stream) would be missing from its graph, so code with such kernels uses others."""
    return bool(_recording)


def _recording_here():
    # Only calls nested in this thread's stage are part of its graph. Memory pressure still sees every recording.
    return _recording == threading.get_ident()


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


def register_pass(name, *modules):
    """Keep these stages' graphs of different shapes together across suspensions. Declare before their first call.
    The graph key of each call still includes its input shapes."""
    for module in modules:
        module._mm_graph_pass = name


def suspend(owner):
    """Give back the graph pools of an idle model, keeping its weights loaded. Its next graph call resumes them.
    The caller must exclude concurrent uses of the model. Returns the bytes given back by this call."""
    from . import allocator
    graphs = _graphs(owner)
    if graphs is None or graphs.suspended or not graphs.entries or allocator.active != "vmm" or allocator.capture_running():
        return 0
    return graphs.suspended_bytes if graphs.suspend(keep=True) else 0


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
    graphs = _graphs(module) if _scope.depth else None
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
    graphs = _graphs(owner) if _scope.depth and not _recording_here() and allocator.active == "vmm" else None
    if graphs is None or _gated() is not None or graphs.disabled is not None:
        return None
    if not graphs.scratch_ready() and not graphs.prepare_input_resume(owner, shape, dtype, device):
        return None
    if graphs.suspended:
        graphs._resume_input_pool(owner, shape, dtype)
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
    graphs = _graphs(module if owner is None else owner) if enabled and _scope.depth else None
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


def pooled(owner, fn, *args, existing_pool_only=False, **kwargs):
    """Run an eager stage beside the graphed blocks of `owner`'s model (its input preparation, its output head) on the idle memory of the
    model's graph pool, where its temporaries would otherwise add to the pool's memory.

    Call inside scope(); fn runs normally while the model's graphs are off. The stage keeps nothing but its
    outputs (no cache filled, no tensor stored elsewhere: checked). Its tensor outputs leave the pool before any graph replays: a
    large one (a hidden state) moves into the free static buffer of its signature, which the next block then reads without a copy,
    the others move to ordinary memory. Set existing_pool_only for a post-tower stage that must not
    create a separate arena when the tower ran without graphs.
    """
    from . import allocator
    graphs = _graphs(owner) if _scope.depth and not _recording_here() and allocator.active == "vmm" else None
    # An output head finishing a paused pass can use the restored scratch space
    # even before the next preload cycle. A second workspace could evict weights.
    if graphs is None:
        reason = "outside a graph scope" if not _scope.depth else "no graph manager for this owner"
    elif (gate := _gated()) is not None:
        reason = f"graph gate: {gate}"
    elif graphs.disabled is not None:
        reason = f"graphs disabled: {graphs.disabled}"
    elif existing_pool_only and graphs.pool is None:
        reason = "no existing graph pool"
    elif graphs.scratch_ready() or graphs.resuming_forward and graphs.resumable(owner):
        return graphs.pooled(fn, args, kwargs)
    else:
        reason = "graph scratch unavailable"
    if allocator.active == "vmm" and not _recording_here():
        from .allocator import debug
        if debug.watching_graphs():
            with debug.pooled_fallback(reason):
                return fn(*args, **kwargs)
    return fn(*args, **kwargs)


def register_state(owner, name, tensors, holders=()):
    """Tensors that the graphs of owner's model read or update in place besides its weights and arguments (caches, recurrent states,
    buffers its loop fills before each call), at fixed addresses until release_state: never copied, whatever the allocator, and allowed
    by the read check. holders: objects holding these tensors that blocks take as arguments (e.g. a transformers StaticCache passed to
    every layer), keyed by their identity and passed as they are. A new registration under the same name replaces the previous one and
    drops the model's graphs."""
    graphs = _graphs(owner)
    if graphs is None:
        return
    if _recording_here():
        raise RuntimeError("CUDA graph state must be registered before its graphs are prepared or captured")
    tensors = tuple(t for t in tensors if type(t) is torch.Tensor and t.is_cuda)  # plain tensors: subclasses (weights) are not state
    holders = tuple(holders)
    previous, previous_holders = graphs.state.get(name), graphs.holders.get(name, ())
    if (previous is not None and len(previous) == len(tensors) and all(a is b for a, b in zip(previous, tensors))
            and len(previous_holders) == len(holders) and all(a is b for a, b in zip(previous_holders, holders))):
        return
    if previous is not None:
        graphs.clear(f"registered state replaced ({name})")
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
        graphs.clear(f"registered state released ({name})" if name is not None else "all registered state released")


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
    graphs = _graphs(owner) if _scope.depth and not _recording_here() else None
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


_weight_caches = {}


def register_weight_cache(attribute, prepare):
    """Prepare a lazy tensor attribute for first-call replay or relocation. Called only if the recording has it and the
    new parameter lacks it. Leave it absent for unsupported formats so the ordinary warmup takes over."""
    _weight_caches["." + attribute] = prepare


def _prepare_weight_caches(params, names):
    prepared = False
    for name in names:
        if isinstance(name, tuple) and len(name) == 2 and name[1] in _weight_caches:
            weight = params.get(name[0])
            if weight is not None and weight.__dict__.get(name[1][1:]) is None:
                _weight_caches[name[1]](weight)
                prepared = True
    return prepared


_capture_dependencies = set()


def register_capture_dependency(future):
    """Register a startup task that may synchronize the device. Its caller still owns the result and any error."""
    _capture_dependencies.add(future)
    future.add_done_callback(_capture_dependencies.discard)


def wait_for_capture_dependencies():
    """Wait only for unfinished startup tasks, before recording. Never called on replay."""
    if _capture_dependencies:
        from concurrent.futures import wait
        wait(tuple(_capture_dependencies))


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
    if _scope.recording_graph is not None:
        _scope.recording_graph._looped = True  # CUDA cannot clone a recording containing a conditional node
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


# Include composite operations that reach a dispatch mode whole and call cuBLAS inside.
# Workspaces shared across towers must be initialized outside any one tower's suspendable pool.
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


# PyTorch tags SDPA as seeded even when dropout is off. Depending on the PyTorch
# version dispatch sees either SDPA itself or the selected attention backend.
_SDPA_DROPOUT = {}
for _name in ("scaled_dot_product_attention", "_scaled_dot_product_flash_attention",
              "_scaled_dot_product_efficient_attention", "_scaled_dot_product_cudnn_attention"):
    _op = getattr(getattr(torch.ops.aten, _name, None), "default", None)
    if _op is not None:
        for _index, _arg in enumerate(_op._schema.arguments):
            if _arg.name == "dropout_p" and _arg.default_value == 0.:
                _SDPA_DROPOUT[_op] = _index


def _uses_rng(func, args, kwargs):
    if torch.Tag.nondeterministic_seeded not in func.tags:
        return False
    index = _SDPA_DROPOUT.get(func)
    if index is None:
        return True
    probability = args[index] if index < len(args) else (kwargs or {}).get("dropout_p", 0.)
    return type(probability) not in (float, int) or probability != 0.


class _PythonTrace(list):
    @staticmethod
    def _value(v):
        if isinstance(v, float):
            return type(v), v.hex()
        return (type(v), v) if isinstance(v, _SCALARS) else type(v)

    def record(self, func, args, kwargs):
        self.append((func, tuple(self._value(v) for v in args),
                     tuple((name, self._value(v)) for name, v in (kwargs or {}).items())))

    def finish(self):
        return self

    def difference(self, other):
        index = next((i for i, (a, b) in enumerate(zip(self, other)) if a != b), min(len(self), len(other)))
        return index, self[index][0] if index < len(self) else None, other[index][0] if index < len(other) else None


# Keep the existing Python comparison on platforms without the optional CPython extension.
_no_probe = contextlib.nullcontext()
_Trace = None
if os.environ.get("MMGP_GRAPH_NATIVE_TRACE", "1") != "0":
    try:
        from ._graph_trace import Trace as _Trace
    except ImportError:
        pass


def _new_trace(reference=None):
    return _Trace(_SCALARS, reference) if _Trace is not None else _PythonTrace()


class _BlockWarmup(_BlasUse):
    """Compare dispatches while a declared block warms up. Keep no tensors. Direct kernel launches need the model's declaration."""
    def __init__(self, trace=True, reference=None):
        super().__init__()
        # Input trees only support immediate replay. No eager operation comparison ever reads their trace.
        self.calls = _new_trace(reference) if trace else ()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.calls is not None:
            if _uses_rng(func, args, kwargs):
                self.calls = None
            elif type(self.calls) is not tuple:
                self.calls.record(func, args, kwargs)
        return super().__torch_dispatch__(func, types, args, kwargs)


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
    python_pytree.register_pytree_node(cls, lambda obj: ([getattr(obj, name) for name in fields], None),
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
    if type(tensor) is not torch.Tensor or not tensor.is_cuda or tensor.requires_grad:
        return False
    static = _static_storages.get(_storage(tensor))
    if static is not None and static._mm_graphs() is not owner:
        return False
    # A dynamic StateRing packs disjoint planes (including scales) into a
    # single held allocation. _buffer_alias preserves each plane's offset.
    # The ring registers the allocation before parking and forget_storage
    # evicts every alias before release. Ordinary views have no such owner.
    if getattr(tensor, "_mm_state_ring", False) and tensor.is_contiguous() and tensor.numel():
        mapped = allocator.held_mapped(tensor)
        if mapped is not None:
            return mapped
    return (tensor.storage_offset() == 0 and torch._debug_has_internal_overlap(tensor) == 0
            and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
            and (allocator.owns_tensor(tensor) or allocator.held_mapped(tensor) is not None))


def _movable(leaf, static):
    # The caller's tensor alone holds its storage (no view, no other holder), and the static buffer is an allocation of the VMM allocator,
    # which orders its reuse after the streams that used it.
    from . import allocator
    return (allocator.active == "vmm" and type(leaf) is torch.Tensor and not leaf.requires_grad and leaf.numel() * leaf.element_size() >= MOVE_BYTES
            and (torch.is_inference_mode_enabled() or not leaf.is_inference()) and not getattr(leaf, "_mm_state_ring", False)
            and _unshared(leaf) and allocator.owns_tensor(static))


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
# and ROCm keep PyTorch's executables. Repeated heavy blocks and decoding widths can share an executable within their owner (see _ExecGroup).
KEEP_TEMPLATES = (os.environ.get("MMGP_GRAPH_DROP", "1") != "0" and torch.version.hip is None and torch.version.cuda is not None
                  and "keep_graph" in inspect.signature(torch.cuda.CUDAGraph.__new__).parameters)  # MMGP_GRAPH_DROP=0: comparison switch
# CUDA 12 changed cudaGraphExecUpdate's ABI to take one result structure.
_CAN_UPDATE = KEEP_TEMPLATES and int(torch.version.cuda.split(".")[0]) >= 12
UPDATE_BLOCKS = _CAN_UPDATE and os.environ.get("MMGP_GRAPH_UPDATE", "1") != "0"
PATCH_BLOCKS = os.environ.get("MMGP_GRAPH_PATCH", "1") != "0"
UPDATE_RELOCATED = _CAN_UPDATE and os.environ.get("MMGP_GRAPH_RELOCATE_UPDATE", "1") != "0"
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
    wait_for_capture_dependencies()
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


@contextlib.contextmanager
def pause():
    """Enclose the unload and wait of a paused forward. Its caller must not access the
    model's tensors until this scope exits, even when resuming without a graph replay."""
    previous = _scope.pause
    with contextlib.ExitStack() as restore:
        _scope.pause = restore
        try:
            yield
        finally:
            _scope.pause = previous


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
        if _CAN_UPDATE:
            runtime.cudaGraphGetNodes.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t))
            runtime.cudaGraphExecUpdate.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_UpdateResult))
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
        self.operation = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.seeded and _uses_rng(func, args, kwargs):
            self.seeded = True
            if diagnostics.enabled:
                self.operation = str(func)
        return func(*args, **(kwargs or {}))


class _UpdateResult(ctypes.Structure):
    _fields_ = [("result", ctypes.c_int), ("node", ctypes.c_void_p), ("source", ctypes.c_void_p)]


def _update_exec(handle, template):
    """Update future launches. Return CUDA's rejection reason, or None on success. A rejected handle still runs its old graph."""
    result = _UpdateResult()
    error = _runtime.cudaGraphExecUpdate(handle, template, ctypes.byref(result))
    if error == 910:  # cudaErrorGraphExecUpdateFailure
        pending = _runtime.cudaGetLastError()
        if pending not in (0, error):
            _check(pending, "cudaGraphExecUpdate")
        return result.result
    _check(error, "cudaGraphExecUpdate")


_UPDATE_SAMPLES = 9
_SWITCH_FRACTION = .01  # tolerate up to 1% of a block to retain the shared executable


class _SwitchProbe:
    """Time only the part of a host-side switch visible on the launch stream. A marker after
    previously queued work excludes transfers, Python preparation and waits preceding the update.
    A back-to-back control measures the cost of the markers themselves. No extra block execution."""
    def __init__(self):
        self.samples = []
        self.bindings = set()
        self.pending = None

    def begin(self, binding, decoding=False):
        # The first switch of a binding can be part of constructing a tower, even during capture
        # of its siblings. Only measure returning bindings, never the first layer-by-layer setup.
        if not binding._switch_warm:
            binding._switch_warm = True
            return None
        if self.pending is not None or len(self.samples) >= _UPDATE_SAMPLES:
            return None
        stream = torch.cuda.current_stream()
        control, start, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        # CUDA creates an event lazily. Pay for that before the two measured intervals.
        done = None
        if not decoding:
            done = torch.cuda.Event(enable_timing=True)
            done.record(stream)
        start.record(stream)
        end.record(stream)
        control.record(stream)
        start.record(stream)
        return control, start, end, done, stream

    def switched(self, sample, binding):
        control, start, end, done, stream = sample
        end.record(stream)
        self.samples.append((control, start, end, done))
        if done is not None:
            self.bindings.add(id(binding))
            self.pending = done, stream

    def launched(self):
        done, stream = self.pending
        done.record(stream)
        self.pending = None

    def result(self, group):
        # All markers are on one stream. Query only the last, and never wait for it.
        if len(self.samples) < _UPDATE_SAMPLES or self.pending is not None:
            return None
        last = self.samples[-1][3] or self.samples[-1][2]
        if not last.query():
            return None
        control, observed, extra = [], [], []
        for a, b, c, _ in self.samples:
            empty, switch = a.elapsed_time(b), b.elapsed_time(c)
            control.append(empty)
            observed.append(switch)
            extra.append(switch - empty)
        mid = len(extra) // 2
        # Require a reproducible excess over event noise. The lower quartile rejects one-off
        # stalls, and the control guards against timer granularity and marker submission costs.
        baseline, interval = sorted(control)[mid], sorted(observed)[mid]
        exposed = sorted(extra)[mid]
        jitter = sorted(abs(t - exposed) for t in extra)[mid]
        slower = sorted(extra)[mid // 2] > 0 and exposed > max(baseline, 2 * jitter)
        exposed = max(0., exposed)
        reason = ""
        if not group.decoding:
            # Private handles increase driver memory. Charge one measured instantiation per
            # observed binding as a setup estimate, without allocating any trial handles.
            runs = sorted(end.elapsed_time(done) for _, _, end, done in self.samples)
            replay = runs[mid]
            if group.conditional:
                slower = False  # splitting would invalidate the entire family and force recapture
                reason = ", conditional recording requires recapture to split"
            else:
                setup = (group.instantiate_ms or 0.) * len(self.bindings)
                slower = (slower and replay > 0. and setup > 0.
                          and exposed > replay * _SWITCH_FRACTION and exposed * len(runs) > setup)
                if diagnostics.enabled:
                    reason = f", {len(self.bindings)} bindings, estimated private setup {setup:.3f} ms"
            if diagnostics.enabled and replay:
                reason = f", replay {replay:.3f} ms, exposed/replay {exposed / replay:.2%}" + reason
        return slower, baseline, interval, exposed, reason


class _ExecGroup:
    """One executable for similar blocks called in sequence. Only its last user owns it, so drop, relocation and teardown still
    have just one handle to destroy. CUDA checks the whole topology and changes future launches only. All calls under _exec_lock."""

    def __init__(self, decoding=False, *, conditional=False):
        self.decoding = decoding
        self.conditional = conditional
        self.instantiate_ms = None
        self.last = None
        self.stream = None
        self.replay_ms = None
        self.replays = 0
        self.credit_ms = self.cost_ms = 0.  # decoding budget carried forward and cost of the last switch
        self.enabled = True
        # A conditional patch has no private copy. Only diagnostics need to time it.
        self.probe = _SwitchProbe() if not conditional or diagnostics.enabled else None
        self.events = None  # time one decoding replay for the independent width-switch budget

    def holder(self):
        previous = self.last() if self.last is not None else None
        if previous is not None and previous._group is self and previous._exec is not None:
            return previous

    def take(self, graph):
        previous = self.holder()
        if previous is not None:
            if self.decoding:
                # The same window may run for hundreds of passes. Allow one probe, then budget 0.2% of
                # their GPU time on switches (save at most a round trip). Give a frequent variant its own executable.
                available = self.credit_ms + self.replays * (self.replay_ms or 0.) * .002
                if available < self.cost_ms:
                    if diagnostics.enabled:
                        diagnostics.executable(graph, "Separate executable - decode width switched too often")
                    graph._group = None
                    return False
            sample = self.probe.begin(graph, self.decoding) if self.probe is not None else None
            start = time.perf_counter() if self.decoding else None
            rejected = _update_exec(previous._exec, graph._template())
            if self.decoding:
                cost = (time.perf_counter() - start) * 1000
            if rejected is not None:  # Keep the previous holder and isolate just this variant.
                if diagnostics.enabled:
                    diagnostics.executable(graph, f"Separate executable - CUDA rejected update (result {rejected})")
                graph._group = None
                return False
            if sample is not None:
                self.probe.switched(sample, graph)
            if self.decoding:
                self.cost_ms = cost
                self.credit_ms = min(2 * self.cost_ms, available) - self.cost_ms
                self.replays = 0
            graph._own_nodes = previous._own_nodes = False
            graph._exec, previous._exec = previous._exec, None
            graph._source, previous._source = previous._source, None
            _live.discard(previous)
            _live.add(graph)
        self.last = weakref.ref(graph)
        return graph._exec is not None

    def prepare(self, stream, graph):
        if self.stream is None:
            self.stream = stream
        elif self.stream != stream:
            self.enabled = False  # launches of one executable on different streams would serialize
            self.events = self.probe = None
            if diagnostics.enabled:
                diagnostics.executable(graph, "Stopped sharing - stream changed")
            return
        if self.events is not None and self.events[1].query():
            start, end = self.events
            self.events = None
            self.replay_ms = start.elapsed_time(end)
        if self.probe is not None:
            result = self.probe.result(self)
            if result is not None:
                slower, baseline, interval, exposed, reason = result
                self.enabled = not slower
                self.probe = None
                if diagnostics.enabled:
                    decision = "Kept sharing" if self.enabled else "Stopped sharing"
                    diagnostics.executable(graph, f"{decision} - stream gap {interval * 1000:.1f} us, control {baseline * 1000:.1f} us, "
                                                  f"exposed {exposed * 1000:.1f} us over {_UPDATE_SAMPLES} switches{reason}")


_DRIVER_ERRORS = (RuntimeError, getattr(torch, "AcceleratorError", RuntimeError))


class Graph(torch.cuda.CUDAGraph):
    """A CUDA graph whose executable is dropped while its owner is idle and made again from its template at its next replay (see
    KEEP_TEMPLATES), used like torch.cuda.CUDAGraph (with torch.cuda.graph too). owner: an object with graphs_idle (True while its model is
    not in use) and rebuilt (a count of executables made again), held weakly; without one, the executable stays."""

    def __new__(cls, owner=None):
        return super().__new__(cls, True) if KEEP_TEMPLATES else super().__new__(cls)

    def __init__(self, owner=None):
        super().__init__(True) if KEEP_TEMPLATES else super().__init__()
        self._exec, self._seeded, self._ops = None, False, None
        self._source = None  # weak reference to the graph whose recording its executable was made from: a sibling's after a transfer
        self._group = None
        self._deferred = False
        self._own_nodes = self._patch_declined = self._switch_warm = self._looped = False
        self._moved = None  # a copy of its template rewritten for weights moved since its capture (graph_relocate), its executable's source
        self.owner = None if owner is None else weakref.ref(owner)
        _all_graphs.add(self)

    def relocate(self, moves):
        """Redirect captured weight ranges [(start, bytes, new start)] on a copy of the original template. Empty moves restore it.
        Update an existing executable in place when possible. Return the number of addresses rewritten, or None on an unsafe move."""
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
        # Commit template and handle together. A graph without a handle (lent, deferred or evicted) waits for replay.
        with _exec_lock:
            try:
                if self._exec is not None:
                    if UPDATE_RELOCATED:
                        rejected = _update_exec(self._exec, moved if moved is not None else self.raw_cuda_graph())
                        if rejected is not None:
                            self.drop()  # the old addresses are stale. Rebuild from the new template on replay.
                        if diagnostics.enabled:
                            diagnostics.executable(self, "Updated in place after relocation" if rejected is None else
                                                   f"Relocation update rejected by CUDA (result {rejected}) - dropped executable")
                    else:
                        self.drop()
            except BaseException:
                if moved is not None:
                    graph_relocate.destroy(moved)
                raise
            if self._moved is not None:
                graph_relocate.destroy(self._moved)
            self._moved = moved
        return count

    def register_generator_state(self, generator):
        self._seeded = True  # its replay advances that generator: PyTorch's executable
        return super().register_generator_state(generator)

    def capture_begin(self, *args, **kwargs):
        wait_for_capture_dependencies()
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
            if diagnostics.enabled and ops.operation:
                self.seed_operation = ops.operation

    def capture_end(self, block_key=None, *, decoding=False):
        try:
            super().capture_end()
        except _DRIVER_ERRORS as error:
            # On Windows PyTorch can leave cudaErrorStreamCaptureInvalidated or Unjoined pending in its own
            # CUDA runtime. The next launch (even capture_begin's seed fill) then reports it again. Check it
            # with a zero-cycle PyTorch launch, which needs no allocation even after an OOM.
            code = getattr(error, "error_code", None)
            if code in (901, 904):
                try:
                    torch.cuda._sleep(0)
                except _DRIVER_ERRORS as pending:
                    if getattr(pending, "error_code", None) != code:
                        raise
            raise
        finally:
            self._end_ops()
        if KEEP_TEMPLATES:
            with _exec_lock:
                if self._seeded:
                    if diagnostics.enabled:
                        diagnostics.executable(self, "PyTorch executable - RNG state")
                    _drop_idle()
                    super().instantiate()
                else:
                    if UPDATE_BLOCKS and block_key is not None:
                        nodes = ctypes.c_size_t()
                        _check(_cudart().cudaGraphGetNodes(self.raw_cuda_graph(), None, ctypes.byref(nodes)), "cudaGraphGetNodes")
                        if diagnostics.enabled:
                            diagnostics.executable(self, f"Sharing candidate with {nodes.value} nodes")
                        # Node count groups possible matches. CUDA validates topology and we measure the switching cost.
                        self._group = self.owner().exec_groups.setdefault((block_key, nodes.value, decoding), _ExecGroup(decoding))
                        # The eager call already produced the result. A new width may never replay. Leave the active
                        # width untouched until the first replay of this one, when CUDA will test compatibility.
                        if decoding and self._group.enabled and self._group.holder() is not None:
                            self._deferred = True
                            if diagnostics.enabled:
                                diagnostics.executable(self, "New decode width deferred until replay")
                            return
                    self._build()

    def _template(self):
        return self.raw_cuda_graph() if self._moved is None else self._moved

    def _build(self):
        # True for a transfer, False for a new executable. Only the latter counts as a rebuild on replay.
        if self._group is not None and self._group.enabled and self._group.take(self):
            if diagnostics.enabled:
                diagnostics.executable(self, "Reused via cudaGraphExecUpdate")
            return True
        _drop_idle()  # a transfer needs no new executable and should not evict other models
        if self._looped:
            # CUDA refuses a second executable of a recording with a conditional node while its first one exists ("operation not supported").
            # When sharing stops, a sibling can still hold it: it goes, and that sibling makes its own from its own recording at its next replay.
            for graph in list(_live):
                if graph._source is not None and graph._source() is self:
                    graph.drop()
                    if diagnostics.enabled:
                        diagnostics.executable(graph, "Dropped - its loop recording's owner builds its own")
        handle = ctypes.c_void_p()
        group = self._group
        measure = group is not None and group.probe is not None and not group.decoding and group.instantiate_ms is None
        if measure:
            start = time.perf_counter()
        _check(_cudart().cudaGraphInstantiateWithFlags(ctypes.byref(handle), self._template(), INSTANTIATE_FLAGS), "cudaGraphInstantiate")
        if measure:
            group.instantiate_ms = (time.perf_counter() - start) * 1000
        self._exec, self._source = handle, weakref.ref(self)
        self._own_nodes = self._moved is None
        _live.add(self)
        if diagnostics.enabled:
            diagnostics.executable(self, "Instantiated")
        return False

    def replay(self):
        if not KEEP_TEMPLATES or self._seeded:
            return super().replay()
        with _exec_lock:
            stream = torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())
            group = self._group
            if group is not None and group.enabled and (
                    group.stream != stream or group.events is not None or (self._exec is None and group.probe is not None)):
                group.prepare(stream, self)
            if self._exec is None:
                transferred = self._build()
                if not transferred and not self._deferred:
                    owner = None if self.owner is None else self.owner()
                    if owner is not None:
                        owner.rebuilt += 1
                        if diagnostics.enabled:
                            diagnostics.executable(self, "Rebuilt on replay (included in instantiated)")
                self._deferred = False
                group = self._group
            sample = (group is not None and group.enabled and group.decoding
                      and group.events is None and group.replay_ms is None)
            if sample:
                group.events = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                group.events[0].record()
            _check(_runtime.cudaGraphLaunch(self._exec, stream), "cudaGraphLaunch")
            if sample:
                group.events[1].record()
            if group is not None and group.probe is not None and group.probe.pending is not None:
                group.probe.launched()
            if group is not None and group.decoding and group.enabled:
                group.replays += 1

    def drop(self):
        """Its executable is destroyed (it is made again at its next replay)."""
        with _exec_lock:
            if self._exec is not None:
                _check(_cudart().cudaGraphExecDestroy(self._exec), "cudaGraphExecDestroy")
                self._exec = None
                _live.discard(self)

    def reset(self):
        with _exec_lock:
            self.drop()
            self._group = None
            self._deferred = self._switch_warm = False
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


class _BlockCopy(Graph):
    """An independent executable and relocation of the original recording. Keep that recording and its pool alive, even
    if its block moves, is evicted or drops its executable. Each further relocation starts at the original addresses."""
    def raw_cuda_graph(self):
        return self.original.raw_cuda_graph()


def _ordinary_copy(base, group, moves):
    graph = _BlockCopy(base.owner())
    graph.original = base
    count = 0
    if any(start != target for start, _, target in moves):
        count = graph.relocate(moves)
        if count is None:
            return None, None
    graph._group = group
    return graph, count


class _BlockPatches:
    """One recording, one executable and a binding per compatible layer. Never lend this handle:
    kernel node identities belong to the exact recording used for instantiation."""
    def __init__(self, base, plan):
        self.base, self.plan = base, plan
        self.fallback = base._group
        base._group = _ExecGroup(conditional=plan.conditional)  # outside the transfer groups
        if self.fallback is not None:
            base._group.instantiate_ms = self.fallback.instantiate_ms

    def replay(self, binding):
        base, plan = self.base, self.plan
        group = base._group
        if group.enabled and group.stream is not None:
            stream = torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())
            if stream != group.stream or group.probe is not None:
                group.prepare(stream, base)
                if not group.enabled:
                    self.fallback = None  # switch to private copies without a second sharing trial
        if group.enabled:
            if base._exec is None:
                base._build()  # after suspend/eviction: reinstantiate the unmodified recording, then patch it
                base.owner().rebuilt += 1
                if diagnostics.enabled:
                    diagnostics.executable(base, "Rebuilt for direct patches (included in instantiated)")
            sample = group.probe.begin(binding) if group.probe is not None else None
            error = plan.apply(plan.pointer, base._exec, binding.starts)
            if not error:
                if sample is not None:
                    group.probe.switched(sample, binding)
                if diagnostics.enabled:
                    diagnostics.executable(base, "Patched executable nodes")
                base.replay()
                return True
            group.enabled = False
            group.probe = None
            if diagnostics.enabled:
                diagnostics.executable(base, f"Direct patch failed (driver {error}) - restoring from original recording")
        # A failed setter can leave a partially patched handle. Never launch it. No template was edited.
        base.drop()
        return False


class _LoopPatchFailed(Exception):
    """The executable was dropped before launch. A conditional recording has no private clone."""


class _PatchedBlock:
    """A layer's binding survives eviction of the original layer and follows this layer's weight placement."""
    _seeded = False

    def __init__(self, family, starts):
        self.family, self.starts = family, starts
        self._switch_warm = False
        self.ordinary = None

    @property
    def _exec(self):
        return (self.ordinary or self.family.base)._exec

    def raw_cuda_graph(self):
        return self.family.base.raw_cuda_graph()

    def drop(self):
        (self.ordinary or self.family.base).drop()

    def relocate(self, moves):
        with _exec_lock:
            if self.ordinary is not None:
                return self.ordinary.relocate(moves)
            plan = self.family.plan
            starts = plan.bind(moves)
            if starts is None:
                if plan.conditional:
                    return None  # conditional recordings with a changed layout need a fresh capture
                # The set of weight ranges changed. Use the full walker, including child and copy nodes.
                self.ordinary, count = _ordinary_copy(self.family.base, self.family.fallback, moves)
                return count
            self.starts = starts
            return self.changed_pointers()

    def changed_pointers(self):
        plan = self.family.plan
        return sum(n for n, old, new in zip(plan.uses, plan.starts, self.starts) if old != new)

    def replay(self):
        with _exec_lock:
            if self.ordinary is None:
                if self.family.replay(self):
                    return
                if self.family.plan.conditional:
                    raise _LoopPatchFailed(self.family)
                self.ordinary, _ = _ordinary_copy(self.family.base, self.family.fallback, self.family.plan.moves(self.starts))
                if self.ordinary is None:
                    raise RuntimeError("CUDA graph could not restore its original block binding")
            self.ordinary.replay()


def _bind_block(source, moves, *, relocating=False):
    from . import graph_relocate
    base = source.graph
    if isinstance(base, _PatchedBlock):
        family = base.family
        if family.base._group.enabled:
            starts = family.plan.bind(moves)
            if starts is not None:
                return _PatchedBlock(family, starts)
        if family.plan.conditional:
            return None
        return _ordinary_copy(family.base, family.fallback, moves)[0]
    # A rejected executable swap with another layout does not prevent patching
    # a conditional graph's own nodes when only its weight addresses changed.
    if (PATCH_BLOCKS and UPDATE_BLOCKS and (relocating or (base._group is not None and base._group.enabled and not base._group.decoding))
            and (base._own_nodes or base._looped) and base._moved is None and not base._patch_declined):
        plan = graph_relocate.patch_plan(base.raw_cuda_graph(), source.weights.values())
        if plan is not None:
            starts = plan.bind(moves)
            if starts is not None:
                # A loop following an unpatchable block may have inherited its executable.
                # Node setters need a handle instantiated from the exact recording being patched.
                if not base._own_nodes:
                    base.drop()  # the new family builds its own handle at first replay
                family = _BlockPatches(base, plan)
                source.graph = _PatchedBlock(family, plan.starts)
                if diagnostics.enabled:
                    diagnostics.executable(base, f"Direct block patches - {plan.nodes} kernel nodes, {sum(plan.uses)} pointers")
                return _PatchedBlock(family, starts)
        base._patch_declined = True
        if diagnostics.enabled:
            diagnostics.executable(base, "Direct patch unavailable - recording loop separately" if base._looped else
                                   "Direct patch unavailable - using template copies")
    if base._looped:
        return None
    graph, _ = _ordinary_copy(base, base._group, moves)
    if graph is not None:
        graph._build()
    return graph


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
                 "pass_key", "weights", "moved", "pattern")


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

    def __init__(self, name, weights_key, weight_tensors, extra_inputs, ready, forget=None, verbose=1, alive=None, tower=()):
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
        self.buffer_warnings = set()  # only stage names, shapes and dtypes, for this model's lifetime
        self.blas = {}  # (block, method, signature) -> whether its eager warmup used cuBLAS (its capture stream then needs the workspaces)
        self.state = {}  # name -> tensors that the graphs read besides weights and arguments (register_state): kept across clear()
        self.state_ids = set()  # their ids
        self.holders = {}  # name -> the objects holding these tensors that blocks take as arguments
        self.holder_ids = set()  # their ids
        self.template_families, self.unique_blocks = self._template_groups(tower)
        self.clear()
        _managers.append(self)
        if diagnostics.enabled:
            from .allocator import debug
            debug.watch_graphs()

    def clear(self, reason="graph cache cleared"):
        if diagnostics.enabled:
            if getattr(self, "pool", None) is not None:
                from .allocator import debug
                debug.graph_pool(self.pool, self.name)
            for key in getattr(self, "entries", ()):
                diagnostics.discarded(self, key, reason)
        # entries: key -> graph; keys: block -> its keys, least recently used first; static: buffers shared by the graphs
        self.entries, self.keys, self.static, self.pool = {}, {}, {}, None
        self.lora_plans, self.lora_host, self.lora_call = {}, set(), None
        self.exec_groups = weakref.WeakValueDictionary()  # only the graphs of a group keep it alive
        self.suspended = False  # the pool gave its VRAM back while the blocks are unloaded (suspend): mapped again before the next replay
        self.resuming_forward = False
        # the static buffers made outside the pool once graphs were captured in it (late inputs, pooled stage outputs) with graphs kept between
        # generations: a pool of their own where no graph captures (no scratch over them), suspended with the pool (side_suspended)
        self.side_pool, self.side_suspended = None, False
        self._failed_loop_patches = set()
        self.block_templates = {}  # call signature -> eligible recording, including alternating guidance branches
        self.copied = self.early = 0
        self.captured = 0  # graphs captured since the blocks were last unloaded
        self.passes = set()  # passes whose graphs were captured or replayed since the blocks were loaded
        self.settings = []  # the passes of each generation setting whose graphs are kept, the most recently used last (GRAPH_CACHE)
        self.static_by_buffer, self.static_by_base, self.extra_roots = {}, {}, {}
        self.borrowed = set()
        self.adopted_input = None  # weakly track the large input transferred from an ordinary pool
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
        or when a caller still holds one of their buffers outside pause(), they all go (clear). Returns whether graphs were kept."""
        from . import allocator
        if self.suspended:
            return True
        self.resuming_forward = False
        limit = max(GRAPH_CACHE, 1) if keep or self.keeping else GRAPH_CACHE
        setting = frozenset(self.passes)
        settings = ([s for s in self.settings if s != setting] + [setting] * bool(setting))[-limit:] if limit > 0 else []
        kept = set().union(*settings)
        # A normal unload can return tensors to code that still uses them. Only a paused
        # forward promises not to read them while their pool is unmapped.
        state = {_storage(tensor) for tensors in self.state.values() for tensor in tensors}
        held = {_storage(self.static[k]): self.static[k] for k in self.borrowed
                if not _unshared(self.static[k]) and _storage(self.static[k]) not in state}
        if not kept or self.pool is None or allocator.active != "vmm" or (held and _scope.pause is None):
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
            if diagnostics.enabled:
                diagnostics.discarded(self, key, "generation setting evicted" if key in stale else "weights released")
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
        if not self._suspend_pool(self.pool, held):
            if diagnostics.enabled:
                diagnostics.note(self.name, "graphs dropped", "the allocator could not suspend their pool")
            self.clear()
            return False
        self.suspended = True
        # The side pool can suspend when its contents are either overwritten on
        # replay or backed up for this pause. Registered state stays mapped.
        # (the roots of the extra inputs, LoRA factors filled before each replay, are shared by their views: no caller holds them)
        side = {_storage(buffer): buffer for buffer in self.static.values() if self.side_pool is not None and allocator.in_pool(buffer, self.side_pool)}
        roots = {_storage(root) for root in self.extra_roots.values()}
        for plan in self.lora_plans.values():
            plan.reset()
            if self.side_pool is not None and allocator.in_pool(plan.row, self.side_pool):
                side[_storage(plan.row)] = plan.row
                roots.add(_storage(plan.row))
        self.side_suspended = (bool(side) and allocator.pool_live(self.side_pool) == len(side)
                               and all((key in roots or key in held or _unshared(buffer)) and key not in state for key, buffer in side.items())
                               and self._suspend_pool(self.side_pool, held))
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
                       f"{len(self.entries)} graphs ({self.captured} captured, {self.copied} copied, {self.relocated} relocated and {self.rebuilt} rebuilt from their templates since the last load), "
                       f"{sum(outside.values()) / 2**20:.1f} MiB of their static buffers stay in VRAM.")
        self.captured = self.copied = self.early = self.rebuilt = self.relocated = 0
        return True

    def _suspend_pool(self, pool, held):
        from . import allocator, transfer
        # One copy per live storage, including any aliases. Scratch and unborrowed
        # static inputs are repopulated on replay. Other pools keep their own contents.
        saved = []
        for buffer in held.values():
            if allocator.in_pool(buffer, pool):
                storage = buffer.untyped_storage()
                data = torch.empty(0, dtype=torch.uint8, device=buffer.device).set_(storage, 0, (storage.nbytes(),), (1,))
                saved.append((data, torch.empty(data.numel(), device="cpu", dtype=torch.uint8)))
        transfer.pause_copy(saved, to_ram=True, manager=self.manager() if self.manager else None)
        if not allocator.suspend_pool(pool):
            return False
        if saved:
            _scope.pause.callback(self._restore_paused, pool, saved)
            if diagnostics.enabled:
                size = sum(ram.numel() for _, ram in saved)
                diagnostics.note(self.name, "graph pause", f"saved {len(saved)} live storage(s), {size} bytes")
        return True

    def _restore_paused(self, pool, saved):
        from . import transfer
        # Restore before the forward can read even one input, including an eager
        # operation before its next graph. The first callback resumes both pools.
        if self.suspended:
            self._resume()
        self.resuming_forward = bool(self.entries)
        for data, ram in saved:
            if pool is not self.pool and pool is not self.side_pool:
                # The cache was evicted or did not fit. Rehome every view together
                # without asking resize_ to copy from an unmapped address.
                storage = data.untyped_storage()
                storage.resize_(0)
                storage.resize_(ram.numel())
        transfer.pause_copy(saved, to_ram=False, manager=self.manager() if self.manager else None)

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

    def _resume_input_pool(self, owner, shape, dtype):
        # Check what actually remains when free_buffer brings the pool back. Other resume paths may still need the block.
        from .auto_preload import finished_input_block
        manager = self.manager() if self.manager is not None else None
        block = None
        if manager is not None and self.adopted_input is not None and self.adopted_input() is not None:
            _, block = finished_input_block(manager, self.name, owner)
        if block is None or (size := manager.auto_preload.plans[self.name].sizes.get(block, 0)) < MOVE_BYTES:
            return self._resume()
        reason = f"CUDA graph input pool restoration with {size / 2**20:,.1f} MiB of finished streamed weights still live ({block}) for {dtype} {list(shape)}"
        if diagnostics.enabled:
            before = diagnostics.graph_memory(self)
            pointer = diagnostics.streamed_weight_pointer(manager, self.name, block)
        self._resume()
        key = ("restore", block, tuple(shape), dtype)
        if key not in self.buffer_warnings:
            self.buffer_warnings.add(key)
            tqdm.write(f"[MMGP] '{self.name}' {reason}. Check weight retirement before pool restoration.")
        if diagnostics.enabled:
            diagnostics.graph_buffer(self, reason, before, pointer)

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
            if _scope.depth == 0:
                if diagnostics.enabled and not _recording_here():
                    diagnostics.graph(self.name, module, "unscoped")
                return forward(*args, **kwargs)
            return self.call(module, forward, args, kwargs)
        return graphed_forward

    def call(self, module, forward, args, kwargs):
        try:
            return self._call(module, forward, args, kwargs)
        except _LoopPatchFailed as error:
            # No kernel ran. The inputs (including any moved into static storage) still have
            # their original values. Retire only bindings of this handle and run the call once.
            family, = error.args
            self._failed_loop_patches.add(type(module))
            for key, entry in list(self.entries.items()):
                if isinstance(entry.graph, _PatchedBlock) and entry.graph.family is family:
                    self._evict(key, reason="conditional executable sharing stopped")
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, "eager", "Eager only - conditional executable sharing stopped")
            return forward(*args, **kwargs)

    @contextlib.contextmanager
    def _record_stage(self, module):
        global _recording, _recorded
        with _recording_lock:
            _recording, _recorded = threading.get_ident(), module
            try:
                yield
            finally:
                _recorded, _recording = None, 0
                lora_schedule.recording.plan = None
                self._prune()

    def _call(self, module, forward, args, kwargs):
        # A block called by a stage being prepared or captured (a stage spanning several blocks) runs inside that stage's graph.
        if _recording_here():
            return forward(*args, **kwargs)
        if _gated() is not None or self.disabled is not None:
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, "eager", "Eager only - " + str(self.disabled or _gated()))
            return forward(*args, **kwargs)
        # not ready: the weights may still move with the plan of the model's first pass since its load. Until then a graph kept for a stage
        # whose weights stay where they are replays (resumable), and none is recorded
        replay_only = not self.ready()
        if replay_only and not (self.keys.get(id(module)) and self.resumable(module)):
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, "eager", "Eager only - weight placement pending")
            return forward(*args, **kwargs)
        if any(check() for check in _eager_checks):  # its blocks capture at the next step
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, "eager", "Eager only - registered eager check")
            return forward(*args, **kwargs)
        if self.suspended:
            self._resume()
        self.lora_call = None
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
            if (weights and weights[0] is memo[3][0] and weights[1:] == memo[3][1:] and providers == memo[4] and not self.extra_inputs(module)
                    and not self._held_later(entry)):
                copies, borrowed, (bumped, copied_back), result, streams = memo[6]
                for static, leaf in copies:
                    static.copy_(leaf)
                entry.graph.replay()
                if diagnostics.enabled:
                    diagnostics.graph(self.name, module, "replayed")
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
        staged = getattr(type(module), "cuda_graph_stage_parameters", ())
        staged_slots = ()
        if staged and COPY_BLOCKS and EARLY_REPLAY and RELOCATE and KEEP_TEMPLATES:
            # Only use the declared set as a whole. Unsupported parameter formats keep ordinary binding.
            staged_slots = self._staged_parameters(module, staged)
            extras = [*extras, *staged_slots]
        extra_signature = _signature([holder[index] for holder, index in extras])
        positions = [index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor)]
        input_signatures = [signature[index] for index in positions] + list(extra_signature)
        try:
            static_key, buffers = self._buffers(input_signatures, [leaves[index] for index in positions] + [None] * len(extras), arguments=True,
                                               stage_ring=getattr(type(module), "cuda_graph_stage_ring", False))
        except _OverlappingArgument as overlap:
            leaf = leaves[positions[overlap.index]]
            name = _argument_path(args, leaf, "args") or _argument_path(kwargs, leaf, "kwargs")
            raise ValueError(f"CUDA graph block call of '{self.name}' ({type(module).__name__}): argument {name} is a view whose elements share memory "
                             f"(shape {tuple(leaf.shape)}, stride {leaf.stride()}, e.g. from expand), which a graph's static buffer cannot hold. Pass the "
                             f"unexpanded tensor and expand it inside the block's forward (no cost), or make it contiguous before the call.") from None
        key = (id(module), spec if _SPEC_HASHABLE else repr(spec), signature, extra_signature, self.weights_key(module), self._key_values(), tuple(static_key), method)
        keys = self.keys.setdefault(id(module), {})
        entry = self.entries.get(key, None)
        check, early_check = None, False
        if entry is None and RELOCATE and keys:
            entry = self._relocate(module, key, keys)
            if entry is _AFTER_CALL:  # the block makes caches of its weights at its first call: eager now, its graph relocated after it
                if self.relocated >= RELOCATE_CHECK:
                    if diagnostics.enabled:
                        diagnostics.graph(self.name, module, "eager", "Eager only - rebuilding a weight cache before relocation")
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
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, "eager", "Eager only - no safe replay during weight placement")
            return forward(*args, **kwargs)
        if retained_output or entry is not None and self._held_later(entry):  # its replay would overwrite a buffer the caller holds
            self._evict(key, static_key, "a caller held an output that replay could overwrite")
            entry = check = None
        declaration = None
        if entry is None and key[4] and (hasattr(type(module), "cuda_graph_replay_key") or hasattr(type(module), "cuda_graph_template_key")):
            declaration, early = self._template_key(module, args, kwargs, retained_output)
            if early and EARLY_REPLAY and self.block_templates:
                entry = self._early_copy(module, key, declaration, buffers)
                if entry is not None:
                    if self.early < TEMPLATE_CHECK:
                        early_check = True
                        check = self._eager_check(module, forward, leaves, spec, template=entry)
                    if diagnostics.enabled:
                        diagnostics.created(self, module, key, keys, _KEY_PARTS, True)
                        diagnostics.graph(self.name, module, "early")
                    if len(keys) >= getattr(module, "_mm_graph_keys", MAX_KEYS):
                        self._evict(next(iter(keys)), static_key)
                    entry.pass_key = _pass_of(module, leaves)
                    self.entries[key] = entry
                    keys[key] = None
                    self.copied += 1
                    self.early += 1
        if entry is None:  # first call of this key: eager (it compiles and tunes the kernels, makes the caches of the weights), then captured
            if lifetimes is None:
                lifetimes = self._consumable(args, kwargs, leaves, positions, buffers)
            if len(keys) >= getattr(module, "_mm_graph_keys", MAX_KEYS):
                self._evict(next(iter(keys)), static_key)
            for ordinal, index in enumerate(positions):  # before the warmup, which then runs on the moved arguments
                if not _same_buffer(buffers[ordinal], leaves[index]) and _movable(leaves[index], buffers[ordinal]):
                    self._move(static_key[ordinal], leaves[index])
            with self._record_stage(module):
                if self.lora_call is not None:
                    self.lora_call.bind()
                    self.lora_call.used_host = False
                    lora_schedule.recording.plan = self.lora_call
                from . import allocator
                if self.pool is None:
                    self.pool = torch.cuda.graph_pool_handle()
                if diagnostics.enabled and allocator.active == "vmm":
                    self._warmup_memory = diagnostics.graph_memory(self)
                with allocator.graph_warmup(self.pool):
                    plan = allocator.OutputPlan(self.pool)
                    try:
                        if self.verbose >= 2: # the warm-up's host time (its weights' load included) and GPU time, then its capture's host time
                            self._report_first_calls()
                            timing = [time.perf_counter(), (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))]
                            timing[1][0].record()
                        else:
                            timing = None
                        tree = declaration is not None and getattr(type(module), "cuda_graph_replay_outputs", None) == "inputs"
                        blas_key = (id(module), method, None if module.__dict__.get("_mm_graph_check_once", False) else signature)
                        try:
                            # The same input shape can gain a cuBLAS matmul when a LoRA first turns on.
                            # A workspace first allocated inside a recording would become unmapped when
                            # that tower suspends, even while the next tower still uses the same stream.
                            if declaration is None and blas_key in self.blas and (self.blas[blas_key] or not extras):
                                if self.blas[blas_key]:
                                    _prepare_blas_stream(torch.cuda.current_stream())
                                blas = None
                            elif declaration is None:
                                blas = _BlasUse()
                            else:
                                source = None if tree else self.entries.get(self.block_templates.get(self._template_slot(key)))
                                reference = source.pattern[1] if source is not None and source.pattern is not None else None
                                blas = _BlockWarmup(not tree, reference)
                            if diagnostics.trace_launches:
                                from . import graph_launch
                                probe = graph_launch.observe()
                            else:
                                probe = _no_probe
                            if diagnostics.enabled:
                                diagnostics.graph(self.name, module, "warmups")
                            with probe as sample, blas if blas is not None else _no_probe:
                                out, consumed = _execute_lifetimes(forward, args, kwargs, lifetimes, leaves)
                            if blas is not None:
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
                        pattern = None
                        entry = None
                        if (declaration is not None and blas.calls is not None and not consumed and not shared
                                and (tree or isinstance(out, torch.Tensor) and self._outputs(leaves, out) == [("argument", 0)])):
                            pattern = self._block_pattern(module, declaration, () if tree else blas.calls.finish(), key)
                            # A tree is shared only under the stronger first-call declaration. Learn the output
                            # aliases from the first recording, never guess them from the dispatch trace.
                            if pattern is not None and not tree:
                                entry = self._copy_block(key, pattern, buffers, module)
                        copied = entry is not None
                        if copied and _turn_events:
                            # A copy skips capture_stream(), which normally collects this warmup's loop timings.
                            _read_turn_times(None)
                        if not copied:
                            entry = self._leave_shared_chunks(shared) if shared else self._capture_room(module, forward, leaves, spec, signature, extras, extra_signature, out, static_key, buffers, not retained_output, self.blas[blas_key])
                        if entry is None and self._capture_output_plan is not None:  # a different allocation trace must not replay the proposed aliases
                            self._capture_output_plan = None
                            entry = self._capture_room(module, forward, leaves, spec, signature, extras, extra_signature, out, static_key, buffers, not retained_output, self.blas[blas_key])
                        if self.lora_call is not None and self.lora_call.used_host:
                            # A scalar-only backend ran for at least one product. Its recording still reads
                            # the row for the others, but can only replay at these exact multipliers.
                            self.lora_host.add(id(module))
                            key = (*key[:4], self.weights_key(module), *key[5:])
                            pattern = None
                        if timing is not None:
                            self.first_calls.append((f"{type(module).__name__} #{self.captured + self.copied + 1}", timing[2] - timing[0], timing[1], time.perf_counter() - capture_started, self._capture_checked, timing[0], diagnostics.key_change(key, [k for k in keys if k != key], _KEY_PARTS)))
                        if entry:
                            if diagnostics.enabled:
                                diagnostics.created(self, module, key, keys, _KEY_PARTS, copied)
                                if copied:
                                    diagnostics.graph(self.name, module, "late")
                                else:
                                    self._explain_recording(module, key, entry, declaration, pattern, args, kwargs)
                            self.entries[key] = entry
                            entry.pass_key = _pass_of(module, leaves)
                            self.passes.add(entry.pass_key)
                            if copied:
                                self.copied += 1
                            else:
                                self.captured += 1
                                entry.weights = self._weight_ranges(module, key) if key[4] else None
                                if staged_slots and entry.weights:
                                    self._exclude_staged_weights(module, staged, staged_slots, entry.weights)
                                entry.moved = {}
                                entry.pattern = None
                                if diagnostics.enabled and diagnostics.compare_graphs and KEEP_TEMPLATES:
                                    diagnostics.compare_recording(self, module, key, entry, entry.weights or {}, sample)
                                if (pattern is not None and not entry.graph._seeded and not entry.lifetimes and not entry.emptied
                                        and self._template_outputs(entry, tree, self._cache_inputs(module, len(entry.static)) if self.state else ()) and entry.out_spec == _flatten(out)[1]):
                                    # Only the current template needs the eager operation trace. Keeping one per
                                    # recording makes every full Python collection walk all the superseded traces.
                                    slot = self._template_slot(key)
                                    previous = self.entries.get(self.block_templates.get(slot))
                                    if previous is not None:
                                        previous.pattern = None
                                    entry.pattern = pattern
                                    self.block_templates[slot] = key
                    finally:
                        self.__dict__.pop('_capture_lifetimes', None)
                        self.__dict__.pop('_capture_output_plan', None)
                        self.__dict__.pop('_warmup_memory', None)
                        plan.close()
            if entry:
                keys[key] = None
            return self._escape(out)
        keys[key] = keys.pop(key)  # most recently used
        if GRAPH_CACHE > 0 or self.keeping:
            self.passes.add(entry.pass_key)
        if (self.state_ids and not kwargs and not extras and not entry.lifetimes and not entry.emptied and len(entry.static_key) == len(entry.static)
                and len(leaves) == len(args) and all(leaf is arg and (not isinstance(arg, torch.Tensor) or id(arg) in self.state_ids) for leaf, arg in zip(leaves, args))):
            result = self._replay(entry, leaves, extras)
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, "replayed")
            if check is not None:
                try:
                    self._check_relocated(check, result, template=early_check)
                except RuntimeError:
                    if early_check:
                        self._evict(key, reason="template check failed")
                    raise
                if diagnostics.enabled:
                    diagnostics.graph(self.name, module, "checked")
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
        if diagnostics.enabled:
            diagnostics.graph(self.name, module, "replayed")
        if check is not None:
            try:
                self._check_relocated(check, result, template=early_check)
            except RuntimeError:
                if early_check:
                    self._evict(key, reason="template check failed")
                raise
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, "checked")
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

    def scratch_ready(self):
        # A preload adjustment can delay replay. It does not invalidate the active pool's
        # input or scratch. An eager producer must still be able to fill the existing input.
        return self.ready() or (not self.suspended and not self.parked and self.adopted_input is not None
                                and self.adopted_input() is not None and bool(self.entries))

    def prepare_input_resume(self, owner, shape, dtype, device):
        # A returning model can need its input before the first block settles the weight plan.
        # Allocating it again beside the pool can make restoring that same pool impossible.
        # Only the matching, unborrowed input qualifies. This grants no permission to replay.
        if not self.suspended or self.parked or self.resuming_forward or not self.entries or self.adopted_input is None:
            return False
        tensor = self.adopted_input()
        if tensor is None or tensor.shape != tuple(shape) or tensor.dtype != dtype or not tensor.is_contiguous():
            return False
        device = torch.device(device)
        if device.type != "cuda" or tensor.device.index != (torch.cuda.current_device() if device.index is None else device.index) or not _unshared(tensor):
            return False
        manager = self.manager() if self.manager is not None else None
        return manager is not None and manager._prepare_graph_input(self.name, owner)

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
                # A second TensorImpl makes the borrow visible to _unshared until the caller
                # drops it. A Python reference to the static tensor alone would lose its data on pause.
                return _buffer_alias(self.static[key])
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

    def _evict(self, key, keep=(), reason="block key limit"):
        if diagnostics.enabled:
            diagnostics.discarded(self, key, reason)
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

    def _check_relocated(self, check, result, *, template=False):
        name, expected, state = check
        for role, value, wanted in state:
            # Padding can contain NaNs. Check cache writes bit for bit, including packed data.
            if not torch.equal(value.reshape(-1).view(torch.uint8), wanted.reshape(-1).view(torch.uint8)):
                message = f"CUDA graph check of {name} failed: different values in {role}"
                if diagnostics.enabled:
                    diagnostics.note(self.name, "cache check failed", message)
                raise RuntimeError(message)
        found = _flatten(result)[0]
        pairs = [(a, b) for a, b in zip(found, expected) if isinstance(a, torch.Tensor)]
        bad = [(a.float() - b.float()).abs().max().item() for a, b in pairs if not torch.equal(a, b)]
        kind = "template" if template else "relocation"
        line = f"[MMGP] {kind} check '{self.name}' ({name}): " + (f"{len(pairs)} outputs identical to the eager call" if not bad and len(found) == len(expected)
                                                                     else f"MISMATCH in {len(bad)} of {len(pairs)} outputs (max difference {max(bad, default=0):.4g})")
        tqdm.write(line)
        if bad or len(found) != len(expected):
            if diagnostics.enabled:
                diagnostics.note(self.name, kind + " check failed", line)
            if template:
                raise RuntimeError(line)

    def _eager_check(self, module, forward, leaves, spec, *, template=False):
        # MMGP_GRAPH_RELOCATE_CHECK: the eager call on copies of its arguments, for the comparison with the relocated graph's replay; the
        # registered state it reads and updates (a block's residual stream, its caches) saved to RAM before it and put back after it, so that the
        # replay starts from the same state
        from . import allocator
        # Multiple disjoint views can share one backing allocation. Save every registered view
        # that is mapped, even when its siblings have the same storage pointer.
        state = [t for ts in self.state.values() for t in ts if t.is_cuda and allocator.held_mapped(t) is not False]
        saved = [t.to("cpu", copy=True) for t in state]
        try:
            return self._checked_forward(module, forward, leaves, spec, template)
        finally:
            for t, ram in zip(state, saved):
                t.copy_(ram)

    def _checked_forward(self, module, forward, leaves, spec, template):
        # A positional table can appear more than once in a returned tree. Preserve those aliases in the test.
        clones = {}
        copied = []
        for leaf in leaves:
            if isinstance(leaf, torch.Tensor) and id(leaf) not in self.state_ids:
                if id(leaf) not in clones:
                    clones[id(leaf)] = leaf.clone()
                leaf = clones[id(leaf)]
            copied.append(leaf)
        check_args, check_kwargs = pytree.tree_unflatten(copied, spec)
        out = forward(*check_args, **check_kwargs)
        if template:
            expected = template
            actual, result_spec = _flatten(out)
            label = f"CUDA graph template check of {type(module).__name__} failed"
            if expected.out_spec != result_spec:
                raise RuntimeError(f"{label}: different output structure")
            for i, (leaf, alias) in enumerate(zip(actual, expected.outputs)):
                if alias is None:
                    if isinstance(leaf, torch.Tensor) or leaf != expected.out_leaves[i]:
                        raise RuntimeError(f"{label}: different metadata at output {i}")
                else:
                    source = copied[expected.positions[alias]]
                    if not isinstance(leaf, torch.Tensor) or not _same_buffer(leaf, source) or leaf.dtype != source.dtype:
                        raise RuntimeError(f"{label}: output {i} must alias input {alias}")
            writable = {expected.positions[i] for i in expected.mutated}
            for index, (value, original) in enumerate(zip(copied, leaves)):
                if index in writable or not isinstance(value, torch.Tensor) or value is original:
                    continue
                # Packed cache bytes can represent NaNs in the enclosing
                # floating dtype. Compare their exact bits, including padding.
                if (value.shape != original.shape or value.dtype != original.dtype
                        or not torch.equal(value.contiguous().reshape(-1).view(torch.uint8),
                                           original.contiguous().reshape(-1).view(torch.uint8))):
                    raise RuntimeError(f"{label}: also mutated input {index}")
        outputs = [leaf.clone() if isinstance(leaf, torch.Tensor) else leaf for leaf in _flatten(out)[0]]
        state = []
        if self.state and hasattr(type(module), "cuda_graph_replay_state"):
            for i, t in enumerate(module.cuda_graph_replay_state()):
                if t.numel():
                    state.append((f"state view {i}", t, t.clone()))
            positions = [i for i, t in enumerate(leaves) if isinstance(t, torch.Tensor)]
            for i in self._cache_inputs(module, len(positions)):
                pos = positions[i]
                state.append((f"cache input {i}", leaves[pos], copied[pos].clone()))
        return type(module).__name__, outputs, state

    @staticmethod
    def _forward_hooks(sub):
        # A hook may explicitly declare when it cannot affect this graph. Unknown hooks always block copying.
        for hook in (*sub._forward_pre_hooks.values(), *sub._forward_hooks.values()):
            check = getattr(hook, "cuda_graph_active", None)
            yield hook, check, not callable(check) or check() is not False

    @staticmethod
    def _template_outputs(entry, tree, cache=()):
        if not tree:
            return (len(entry.outputs) == 1 and isinstance(entry.outputs[0], int) and entry.outputs[0] == 0
                    and [i for i in entry.mutated if i not in cache] == [0] and entry.out_spec.is_leaf())
        # _replay reconstructs the original pytree using this call's inputs. A separate output
        # buffer would introduce a lifetime shared between layers. Unreturned writes are excluded.
        if not entry.mutated or any(x is not None and not isinstance(x, int) for x in entry.outputs):
            return False
        return set(entry.mutated).issubset(entry.outputs)

    def _explain_recording(self, module, key, entry, declaration, pattern, args, kwargs):
        # On successful recordings only, never on a cache hit. Describe the first unmet condition and where to look.
        from . import allocator, graph_relocate
        def reason(text):
            diagnostics.graph(self.name, module, None, text)

        blocked = False
        for path, sub in module.named_modules():
            if sub._forward_hooks or sub._forward_pre_hooks:
                for hook, check, active in self._forward_hooks(sub):
                    blocked |= active
                    label = getattr(check, "__name__", None) or getattr(hook, "__qualname__", type(hook).__name__)
                    reason(f"Forward hook on {path or '<block>'} ({label}) - " +
                           ("blocks copying" if active else "inactive, allows copying"))
        if entry.graph._seeded:
            reason("Random operation or generator - " + getattr(entry.graph, "seed_operation", "registered state") + " (check inactive dropout)")
        cache = self._cache_inputs(module, len(entry.static)) if self.state else ()
        if not self._template_outputs(entry, False, cache):
            if self._template_outputs(entry, True):
                if getattr(type(module), "cuda_graph_replay_outputs", None) != "inputs":
                    reason(f"Updates inputs {entry.mutated} in place. If output aliases and metadata are fixed, declare "
                           'cuda_graph_replay_outputs = "inputs" with cuda_graph_replay_key')
            else:
                extra = [i for i, x in enumerate(entry.outputs) if isinstance(x, torch.Tensor)]
                reason(f"Expected in-place outputs. Independent output positions {extra[:8]}, mutated inputs {entry.mutated}. "
                       "Return updated input tensors where safe or keep ordinary capture")
        if entry.lifetimes or entry.emptied:
            reason("Consumes input storage - keep ordinary capture")
        if not key[4]:
            reason("No weight key for the block")
        elif not RELOCATE or not KEEP_TEMPLATES or allocator.active != "vmm" or not graph_relocate.available():
            reason("Needs VMM, PyTorch keep_graph, a CUDA 12.4+ driver and MMGP_GRAPH_RELOCATE")
        elif not self._shareable_state(module):
            reason("Registered state or holders - pass read-only values as tensor inputs when possible")
        elif not hasattr(type(module), "cuda_graph_replay_key") and not hasattr(type(module), "cuda_graph_template_key"):
            reason("No declaration - inspect cuda_graph_template_key or cuda_graph_replay_key")
        elif not COPY_BLOCKS:
            reason("Template sharing disabled by MMGP_GRAPH_TEMPLATES=0. Remove after the comparison run.")
        elif id(module) in self.unique_blocks:
            reason("Unique tower layout - skipped template comparison during warmup")
        elif declaration is None:
            reason("Call excluded by declaration, keyword arguments on guarded path or retained output")
        elif pattern is None and not blocked:
            for path, sub in module.named_modules():
                if type(sub).__name__ == "ExpertBank":
                    reason(f"ExpertBank at {path} uses device-side tables. Keep ordinary capture.")
                    return
                data = sub.__dict__.get("_mm_lora_data")
                if (data and key[4][1] and data.get("joined_GPU") is not None
                        and self._joined_layout(data, key[4][1]) is None):
                    reason(f"Unsupported joined LoRA at {path}. Check adapter order, rank ranges, bias and factor packing.")
                    return
            for name, value in self.weight_tensors(module, named=True):
                if not value.is_cuda or not value.is_contiguous():
                    reason(f"Weight {name} has device {value.device} and stride {value.stride()}. Check layout at load.")
                    return
            reason("Check warmup randomness, output aliases, lifetime transfers and adapter factors")
        elif blocked:
            return
        elif not entry.graph._seeded:
            old = self.block_templates.get(self._template_slot(key))
            if old is None:
                old = next(reversed(self.block_templates.values()), None)
            source = self.entries.get(old)
            if source is None or source.pattern is None or old[0] == key[0]:
                reason("No prior recording of another eligible block")
            elif old[2] != key[2]:
                index = next((i for i, (a, b) in enumerate(zip(old[2], key[2])) if a != b), None)
                path = None
                if index is not None:
                    path = diagnostics.argument_path((args, kwargs), index)
                reason("Graph inputs differ at " + (path or "argument structure"))
            elif old[1:4] != key[1:4] or old[4][1:] != key[4][1:] or old[5:] != key[5:]:
                # Different weights and module identities are expected across layers.
                comparable = (key[0], *old[1:4], (key[4][0], *old[4][1:]), *old[5:])
                reason("Different " + diagnostics.key_change(key, [comparable], _KEY_PARTS).removeprefix("again: "))
            elif source.pattern != pattern:
                field = next(label for label, a, b in zip(("model declaration", "eager operations or scalars", "module structure",
                             "LoRA factors", "weight layout", "parameter precision"), source.pattern, pattern) if a != b)
                if field.startswith("eager"):
                    before, after = source.pattern[1], pattern[1]
                    index, left, right = before.difference(after)
                    field += f" at call {index + 1} ({left or 'end'} vs {right or 'end'})"
                elif field == "LoRA factors":
                    field += " - check projection paths, joined rank ranges, per-adapter scales and shared input factors"
                reason("Different " + field)
            elif source.weights is None or self._held_later(source):
                reason("Source relocation map unavailable or later output retained")
            else:
                reason("Check static buffer identity, named tensor ranges and CUDA address relocation")

    @staticmethod
    def _template_groups(tower):
        """Partition the known tower once, before placement. Only use invariants already checked by _block_pattern.
        Keep just module ids across cache clears. Extra stages outside the tower still use the ordinary search."""
        layouts = {}
        for module in tower:
            cls = type(module)
            if not (hasattr(cls, "cuda_graph_replay_key") or hasattr(cls, "cuda_graph_template_key")):
                continue
            try:
                parts = tuple((path, type(sub)) for path, sub in module.named_modules())
                shapes = tuple((name, p.shape) for name, p in module.named_parameters())
            except (ValueError, RuntimeError):
                # Lazy parameters may have no shape yet. Leave the normal comparisons enabled.
                return {}, set()
            layouts.setdefault((parts, shapes), set()).add(id(module))
        families, unique = {}, set()
        for ids in layouts.values():
            if len(ids) == 1:
                unique.update(ids)
            else:
                families.update(dict.fromkeys(ids, next(iter(ids))))
        return families, unique

    def _template_key(self, module, args, kwargs, retained):
        if id(module) in self.unique_blocks:
            return None, False
        from . import allocator, graph_relocate
        if (not COPY_BLOCKS or not RELOCATE or not KEEP_TEMPLATES or allocator.active != "vmm" or retained
                or not self._shareable_state(module) or not graph_relocate.available()):
            return None, False
        if hasattr(type(module), "cuda_graph_replay_key"):
            key = module.cuda_graph_replay_key(*args, **kwargs)
            return key, key is not None
        if not kwargs and hasattr(type(module), "cuda_graph_template_key"):
            return module.cuda_graph_template_key(), False
        return None, False

    def _shareable_state(self, module):
        # A declaration must account for every per-layer view. Other state is common to the
        # whole tower and remains registered at its fixed address. Opaque holders stay private.
        if not self.state and not self.holders:
            return not hasattr(type(module), "cuda_graph_replay_state")
        return (not self.holder_ids and hasattr(type(module), "cuda_graph_replay_state")
                and hasattr(type(module), "cuda_graph_replay_key") and EARLY_REPLAY)

    @staticmethod
    def _cache_inputs(module, count):
        selection = getattr(type(module), "cuda_graph_cache_inputs", slice(0, 0))
        return range(count)[selection]

    def _bindings(self, module, key):
        # Only the declaration on this exact layer is allowed to supply extra address ranges.
        # Binding a view must never change ownership or retain its tensor across suspension.
        if not self.state or not hasattr(type(module), "cuda_graph_replay_state"):
            return {}
        views = {("state", i): t for i, t in enumerate(module.cuda_graph_replay_state()) if t.numel()}
        for i in self._cache_inputs(module, len(key[6]) - len(key[3])):
            # A staged input already uses the same static slot in every block. Only ring slots
            # adopted in place and registered state inputs need per-layer pointer binding.
            slot = key[6][i]
            if slot in self.borrowed or slot in self.state_keys:
                views["cache", i] = self.static[slot]
        return views

    def _template_slot(self, key):
        # Exclude only the layer identity and its weight placement. LoRA choices, methods, static buffers, shapes and
        # key providers must all agree. Separate slots allow A/B/A/B calls to reuse their respective recordings.
        # A registered tower can bind a different ring slot per layer. _copy_block checks every
        # buffer individually. Preserve all buffer identities in the normal replay key.
        return self.template_families.get(key[0]), key[1:4], key[4][1:], (key[5:6] + key[7:] if self.state else key[5:])

    def _early_copy(self, module, key, declaration, buffers):
        # The model promises the same launches, mutation and output alias without an eager trace. Still verify the call,
        # hooks, layouts, LoRAs and static buffers. Recreate only caches of weights present on the recorded block.
        old = self.block_templates.get(self._template_slot(key))
        source = self.entries.get(old)
        if source is None or old[0] == key[0] or source.weights is None or source.pattern is None or source.pattern[0] != declaration:
            return None
        # Compare as we walk the layer. Only the original recording owns a structural description.
        # Collect the addresses during that same walk, after lazy weight caches have been prepared.
        ranges = {}
        if self._block_pattern(module, declaration, None, key, source, ranges) is not None:
            return self._copy_block(key, source.pattern, buffers, module, ranges)

    @staticmethod
    def _staged_parameters(module, names):
        # Plain read-only parameters packed with scalar fields by a kernel. The same ordered names
        # on every layer of this class use shared input storage, just like LoRA factors.
        slots = []
        for path in names:
            parent, _, name = path.rpartition(".")
            owner = module.get_submodule(parent) if parent else module
            params = owner._parameters
            t = params.get(name)
            if type(t) not in (torch.Tensor, torch.nn.Parameter) or not t.is_cuda or not t.is_contiguous():
                return ()
            slots.append((params, name))
        return slots

    @staticmethod
    def _exclude_staged_weights(module, names, slots, weights):
        # Capture substituted static inputs for these parameters. A packed pair of scalar
        # kernel arguments can fall inside an original address range (Wan norm3.weight).
        # Keep tied parameters if another path still reads the original. Only plain
        # parameters have the (path, None) role in the offload manager.
        original = {id(holder[index]) for holder, index in slots}
        for path, tensor in module.named_parameters(remove_duplicate=False):
            if path not in names:
                original.discard(id(tensor))
        for path, (holder, index) in zip(names, slots):
            if id(holder[index]) in original:
                weights.pop((path, None), None)

    @staticmethod
    def _joined_layout(data, adapters):
        # _move_loras packs the A and transposed B matrices in the same rank order. Their
        # dimensions alone do not identify the slices scaled by each adapter. A streamed
        # block can have only a subset of the adapters that a resident block has.
        joined = data["joined_GPU"]
        if (len(joined) != 6 or joined[2] is not None or joined[3] is not None or joined[4] != 1.
                or not isinstance(joined[5], dict) or joined[5].get("type") != "joined" or set(joined[5]) != {"type", "ranges"}
                or any(not torch.is_tensor(t) or t.ndim != 2 or not t.is_cuda for t in joined[:2])):
            return None
        spans = joined[5]["ranges"]
        if not isinstance(spans, dict) or not spans:
            return None
        packed = data.get("joined_full_GPU")
        if packed is not None and joined is not packed:
            # A selected pair is equivalent to a streamed pack containing that adapter
            # alone. Verify both slices before using its normalized rank and slot order.
            if len(spans) != 1:
                return None
            name, = spans
            if name not in adapters or data.get(name + "_GPU") is None or name not in packed[5]["ranges"]:
                return None
            first, last = packed[5]["ranges"][name]
            for view, full in zip(joined[:2], packed[:2]):
                if (view.shape != (last - first, full.shape[1]) or view.stride() != full.stride()
                        or view.data_ptr() != full.data_ptr() + first * full.stride(0) * full.element_size()):
                    return None
        elif tuple(spans) != tuple(n for n in adapters if data.get(n + "_GPU") is not None):
            return None
        layout, end = [], 0
        for name, span in spans.items():
            if not isinstance(span, tuple) or len(span) != 2 or not all(type(v) is int for v in span):
                return None
            start, stop = span
            item = data[name + "_GPU"]
            if (start != end or stop <= start or len(item) != 6 or any(t is not None for t in item[:4])
                    or item[5] != {"type": "lora", "joined": True} or not isinstance(item[4], (float, int))):
                return None
            layout.append((name, start, stop, item[4]))
            end = stop
        if end == joined[0].shape[0] == joined[1].shape[0]:
            return tuple(layout)

    def _block_pattern(self, module, declaration, calls, key, source=None, ranges=None):
        if source is not None:
            _, _, parts, expected_factors, layout, parameters = source.pattern
            params = dict(module.named_parameters())
            if len(params) != len(parameters):
                return None
            for (name, t), (path, cls, dtype, shape, stride, compute) in zip(params.items(), parameters):
                if (name != path or type(t) is not cls or t.dtype != dtype or t.shape != shape
                        or t.stride() != stride or getattr(t, "_compute_dtype", None) != compute):
                    return None
            if _weight_caches:
                _prepare_weight_caches(params, source.weights)
        else:
            parts, layout = [], []
        # The order and sharing of the factors determine which extra input a projection reads.
        # The multiplier stored on each projection can differ even with the same model-wide adapter scaling.
        factors, slots = [], {}
        count = 0
        for path, sub in module.named_modules():
            if type(sub).__name__ == "ExpertBank":
                return None
            if (sub._forward_hooks or sub._forward_pre_hooks) and any(active for _, _, active in self._forward_hooks(sub)):
                return None
            if source is None:
                parts.append((path, type(sub), sub.training))
            else:
                if count >= len(parts):
                    return None
                name, cls, training = parts[count]
                if path != name or type(sub) is not cls or sub.training != training:
                    return None
                count += 1
            data = sub.__dict__.get("_mm_lora_data")
            if not data or not key[4][1]:
                continue
            joined = data.get("joined_GPU") is not None
            for name in ("joined",) if joined else key[4][1]:
                item = data.get(name + "_GPU")
                if item is not None:
                    if joined:
                        scaling = self._joined_layout(data, key[4][1])
                        if scaling is None:
                            return None
                    else:
                        if (len(item) != 6 or item[5] != {"type": "lora"} or not isinstance(item[4], (float, int))
                                or any(t is not None and not torch.is_tensor(t) for t in item[:4])):
                            return None
                        scaling = item[4]
                    factors.append((path, name, scaling, tuple(slots.setdefault(id(t), len(slots)) if torch.is_tensor(t) else None for t in item[:4])))
                    if ranges is not None:
                        for index, t in enumerate(item[:4]):
                            if t is not None and t.is_cuda and t.numel():
                                ranges[(path, name + "_GPU", index)] = (t.data_ptr(), t.numel() * t.element_size())
        if source is not None and (count != len(parts) or factors != expected_factors):
            return None
        staged = getattr(type(module), "cuda_graph_stage_parameters", ()) if EARLY_REPLAY else ()
        if len(slots) + len(staged) != len(key[3]):
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, None, "Extra input count differs. Check staged parameters and adapter factors.")
            return None
        count = 0

        def weight(name, t):
            nonlocal count
            if source is None:
                layout.append((name, type(t), t.shape, t.stride(), t.dtype, t.device))
            else:
                if count >= len(layout):
                    return False
                path, cls, shape, stride, dtype, device = layout[count]
                if (name != path or type(t) is not cls or t.shape != shape or t.stride() != stride
                        or t.dtype != dtype or t.device != device):
                    return False
                count += 1
                if t.numel():
                    ranges[name] = (t.data_ptr(), t.numel() * t.element_size())
            return True

        for name, t in self.weight_tensors(module, named=True):
            if not t.is_cuda or not t.is_contiguous() or not weight(name, t):
                return None
        if self.state:
            registered = {_storage(t) for tensors in self.state.values() for t in tensors}
            for (kind, index), t in self._bindings(module, key).items():
                reason = None
                if not t.is_cuda or not t.is_contiguous() or not t.numel():
                    reason = f"{kind} {index} must be a nonempty contiguous CUDA tensor. Check stride {t.stride()}."
                elif kind == "state" and _storage(t) not in registered:
                    reason = f"Register the backing storage for state view {index} before the graph scope."
                if reason:
                    if diagnostics.enabled:
                        diagnostics.graph(self.name, module, None, reason)
                    return None
                if not weight((kind, index), t):
                    return None
        if source is not None:
            return source.pattern if count == len(layout) else None
        parameters = [(name, type(t), t.dtype, t.shape, t.stride(), getattr(t, "_compute_dtype", None))
                      for name, t in module.named_parameters()]
        return declaration, calls, parts, factors, layout, parameters

    def _copy_block(self, key, pattern, buffers, module, weights=None):
        # Outputs alias the current inputs. Scratch has the original graph's lifetime, including protection
        # of later outputs still held by the caller. Every static buffer (LoRA slots included) must be the very same tensor.
        old = self.block_templates.get(self._template_slot(key))
        if old is None or old[0] == key[0]:
            return None
        source = self.entries.get(old)
        if source is None or source.weights is None or source.pattern != pattern or self._held_later(source):
            return None
        if len(source.static_key) != len(buffers):
            return None
        cache = self._cache_inputs(module, len(source.static)) if self.state else ()
        for i, (a, b) in enumerate(zip(source.static + source.extra_static, buffers)):
            if a is not b and not (i in cache and ("cache", i) in source.weights):
                if diagnostics.enabled:
                    diagnostics.graph(self.name, module, None, f"Static input {i} has different storage. Inspect retained buffers and state rings.")
                return None
        if weights is None:
            weights = self._weight_ranges(module, key)
        if len(weights) > len(source.weights):
            # The pattern and static slots have already matched. Omit only the same
            # staged roles as the recording, retaining layout checks for every weight.
            for path in getattr(type(module), "cuda_graph_stage_parameters", ()):
                if (path, None) not in source.weights:
                    weights.pop((path, None), None)
        if weights.keys() != source.weights.keys() or any(weights[n][1] != size for n, (_, size) in source.weights.items()):
            if diagnostics.enabled:
                names = weights.keys() ^ source.weights.keys() or {n for n in weights if weights[n][1] != source.weights[n][1]}
                diagnostics.graph(self.name, module, None, f"Weight ranges differ at {min(map(str, names))}. Check caches and named adapter factors.")
            return None
        moves = [(p, size, weights[n][0]) for n, (p, size) in source.weights.items()]
        if isinstance(source.graph, Graph) and source.graph._looped and type(module) in self._failed_loop_patches:
            return None
        with _exec_lock:
            graph = _bind_block(source, moves)
        if graph is None:
            if diagnostics.enabled:
                if isinstance(source.graph, Graph) and source.graph._looped:
                    diagnostics.graph(self.name, module, None, "Loop patch unavailable. Check direct patch support and packed arguments. CUDA cannot clone a conditional graph.")
                else:
                    diagnostics.graph(self.name, module, None, "Weight pointer rewrite declined. Inspect packed arguments and overlapping weight views with MMGP_GRAPH_COMPARE=1.")
            return None
        entry = copy.copy(source)
        entry.pattern = None  # a copy can replay and relocate but is never a template
        if cache:
            entry.static_key = list(key[6])
            entry.static = buffers[:len(source.static)]
        entry.graph = graph
        entry.moved = {n: p for n, (p, _) in weights.items()}
        return entry

    def _weight_ranges(self, module, key):
        adapters = key[4][1]
        # name -> address range (start, bytes) of the tensors a block's graph reads besides its arguments (weight_tensors) and of the GPU copies
        # of its active LoRA factors, a name standing for the same role wherever the block is loaded
        ranges = {name: (t.data_ptr(), t.numel() * t.element_size()) for name, t in self.weight_tensors(module, named=True) if t.is_cuda and t.numel()}
        for path, sub in module.named_modules():
            data = sub.__dict__.get("_mm_lora_data")
            if data and adapters:
                for name in (*(adapter + "_GPU" for adapter in adapters), "joined_GPU"):
                    for index, t in enumerate((data.get(name) or ())[:4]):
                        if isinstance(t, torch.Tensor) and t.is_cuda and t.numel():
                            ranges[(path, name, index)] = (t.data_ptr(), t.numel() * t.element_size())
        if self.state and hasattr(type(module), "cuda_graph_replay_state"):
            ranges.update({name: (t.data_ptr(), t.numel() * t.element_size()) for name, t in self._bindings(module, key).items()})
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
        if not weights or not KEEP_TEMPLATES or not graph_relocate.available():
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
            current = self._weight_ranges(module, key) if current is None else current
            missing = [name for name in entry.weights if name not in current]
            # A new placement can lose the same lazy scales as a new layer. Prepare just the
            # registered caches before scanning every node or running the whole block eagerly.
            if missing and not after_call and _weight_caches and _prepare_weight_caches(dict(module.named_parameters()), missing):
                current = self._weight_ranges(module, key)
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
            # Use capture addresses as the origin for the new binding or relocated copy. Keep the recording intact.
            moved = [(name, start) for name, (start, _) in entry.weights.items() if current[name][0] != entry.moved.get(name, start)]
            if moved:
                # Check all aliases of the captured addresses, including a view that kept its address.
                moves = [(start, size, current[name][0]) for name, (start, size) in entry.weights.items()]
                if all(start == new for start, _, new in moves):
                    moves = []  # back at the original placement: reuse the unmodified template
                if isinstance(entry.graph, Graph) and entry.graph._looped:
                    # CUDA cannot clone a conditional graph. A unique layout has no
                    # sibling to trigger direct binding, so bind it on its first move.
                    with _exec_lock:
                        binding = None if type(module) in self._failed_loop_patches else _bind_block(entry, moves, relocating=True)
                        count = None
                        if binding is not None:
                            entry.graph = binding
                            count = binding.changed_pointers()
                else:
                    count = entry.graph.relocate(moves)
                if count is None:
                    entry.weights = None  # never tried again: its nodes are not read again at each miss
                    continue
            del self.entries[old], keys[old]
            self.entries[key], keys[key] = entry, None
            if getattr(entry, "pattern", None) is not None and self.block_templates.get(self._template_slot(old)) == old:
                self.block_templates[self._template_slot(key)] = key
            self._forget(entry)
            entry.moved = {name: current[name][0] for name in entry.weights}
            self.relocated += 1
            if diagnostics.enabled:
                diagnostics.graph(self.name, module, "relocated")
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
                self._evict(key, reason="adopted storage released (consider staging temporary ring inputs)")
            self._prune()

    def _prune(self, keep=()):
        for slot, key in list(self.block_templates.items()):
            if key not in self.entries:
                del self.block_templates[slot]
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

    def _buffers(self, signatures, sources, counts=None, arguments=False, stage_ring=False):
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
                elif (arguments and pooled and source is not None and type(source) is torch.Tensor
                      and source.numel() * source.element_size() >= MOVE_BYTES and not getattr(source, "_mm_state_ring", False)
                      and _adoptable(source, self) and _unshared(source) and allocator._adopt_input(source, self.pool)):
                    # The allocator transferred the live range itself. Retain the same alias and
                    # pause semantics as an input that was produced inside the pool.
                    self.static[key] = _buffer_alias(source)
                    self.adopted_input = weakref.ref(self.static[key])
                    self.borrowed.add(key)
                elif (source is not None and not (stage_ring and getattr(source, "_mm_state_ring", False))
                      and (getattr(source, "_mm_state_ring", False)  # a dynamic state ring's tensor, dropped by the ring before it frees it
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

    def _warmup_duplicate(self, module, source, pointer):
        size = source.numel() * source.element_size()
        if size < MOVE_BYTES:
            return
        stage = type(module).__qualname__
        key = ("warmup", stage, tuple(source.shape), source.dtype)
        reason = f"Duplicate CUDA graph warmup output in {stage} - {size / 2**20:,.1f} MiB {source.dtype} {list(source.shape)} moved into an existing static buffer"
        if key not in self.buffer_warnings:
            self.buffer_warnings.add(key)
            tqdm.write(f"[MMGP] '{self.name}' {reason}. Consider writing directly into cuda_graphs.free_buffer() when safe.")
        if diagnostics.enabled:
            diagnostics.graph_buffer(self, reason, self._warmup_memory, pointer)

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
                if plan is not None:
                    self._warmup_duplicate(module, source, warmup_pointer)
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
        method = getattr(forward, "__func__", forward)
        checked_key = (path, method, None if module.__dict__.get("_mm_graph_check_once", False) else signature)
        if checked_key in self.checked:
            check = contextlib.nullcontext()
        else:  # costly (each operation goes through Python): once per code path, which other weights capture again
            allowed = {_storage(t) for t in buffers} | {_storage(t) for t in _constants}
            if self.lora_call is not None:
                allowed.add(_storage(self.lora_call.row))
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
            previous_graph, _scope.recording_graph = _scope.recording_graph, entry.graph
            try:
                for (holder, index), static in zip(extras, entry.extra_static):
                    holder[index] = static
                with check:
                    handoffs = _handoffs(args, kwargs) if self._capture_lifetimes else {}
                    output, entry.lifetimes = _execute_lifetimes(forward, args, kwargs, self._capture_lifetimes, static_leaves)
                    entry.emptied = tuple(index for index in entry.lifetimes if not handoffs[id(static_leaves[index])])
                    out_leaves, entry.out_spec = _flatten(output)
                    del output
                    entry.outputs = []
                    # The same read-only tensor can occupy multiple input positions in warmup.
                    # During capture their static tensors distinguish which position is returned.
                    by_id = {id(t): i for i, t in enumerate(entry.static)}
                    for leaf, output in zip(out_leaves, outputs):  # the other outputs are copied to static buffers, which leaves the memory of
                        if output is None:  # the tensors of the block to the next captures
                            entry.outputs.append(None)
                        elif output[0] == "argument":
                            entry.outputs.append(by_id[id(leaf)] if id(leaf) in by_id else entry.positions.index(output[1]))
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
                _scope.recording_graph = previous_graph
                for (holder, index), original in zip(extras, originals):
                    holder[index] = original
                if plan is not None:
                    plan_valid = plan.finish()
                _capturing = False
                _capture_pools.pop()
            try:
                # Only the executable can span input shapes of one decoding method. The templates and their regular
                # cache keys, state and placement checks stay separate for each width.
                if module.__dict__.get("_mm_graph_pass") == "decoding":
                    entry.graph.capture_end((id(module), method), decoding=True)
                else:
                    entry.graph.capture_end((type(module), signature, extra_signature))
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
