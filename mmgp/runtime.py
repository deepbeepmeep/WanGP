# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Model-facing execution services, independent of MMGP's offload/compilation hooks."""
import gc
import weakref
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

import torch


_owners = weakref.WeakKeyDictionary()
_resources = weakref.WeakKeyDictionary()
_resource_users = {}
_pending_releases = set()  # resources whose last owner unloaded while CUDA graphs that may have captured their addresses lived: released once none does
_execution_checkpoint = ContextVar("mmgp_execution_checkpoint", default=None)


@contextmanager
def execution_scope(checkpoint):
    """Supply a local cancellation check for long MMGP residency operations."""
    token = _execution_checkpoint.set(checkpoint)
    try:
        yield
    finally:
        _execution_checkpoint.reset(token)


def checkpoint():
    callback = _execution_checkpoint.get()
    if callback is not None:
        callback()


_block_queue = ContextVar("mmgp_block_queue", default=None)


class _BlockQueue:
    """Keep up to two groups of work in flight on a serial compute stream."""

    def __init__(self, checkpoint, seconds):
        self.checkpoint = checkpoint
        self.group_ms = seconds * 1000 / 2
        self.stream = None

    def before(self, model, rows):
        stream = torch.cuda.current_stream()
        if self.stream != stream.cuda_stream:
            self.stream = stream.cuda_stream
            self.start, self.middle, self.end = (torch.cuda.Event(enable_timing=True, blocking=True) for _ in range(3))
            self.middle.record(stream)
            self.previous = self.count = 0
            self.current = 1
        else:
            changed = model != self.model or rows != self.rows
            if changed or self.count >= self.current:
                self.advance(stream, changed)
        self.model, self.rows = model, rows
        self.count += 1
        self.checkpoint()  # a request may have arrived during the wait

    def advance(self, stream, changed):
        # Wait on the host for the older group only. The newer group and its prefetch can keep running.
        self.end.record(stream)
        target = 1
        if self.previous:
            self.middle.synchronize()
            if self.same_size and not changed:
                ms = self.start.elapsed_time(self.middle) / self.previous
                # Grow gradually. Even a single block can exceed the time budget.
                target = max(1, min(2 * self.current, int(self.group_ms / max(ms, 0.001))))
        self.start, self.middle, self.end = self.middle, self.end, self.start
        # A new resolution or model needs fresh timing samples. Keep fencing the work already submitted.
        self.same_size = not changed
        self.previous, self.count, self.current = self.count, 0, target


@contextmanager
def pace_blocks(checkpoint, seconds=1.0):
    """Call checkpoint before each managed tower block and limit queued GPU time to an approximate target."""
    token = _block_queue.set(_BlockQueue(checkpoint, seconds))
    try:
        yield
    finally:
        _block_queue.reset(token)


_release_callbacks = weakref.WeakKeyDictionary()  # module -> callbacks run when its offload object is released (on_release)


def on_release(module, callback):
    """callback() runs once when the offload object managing module is released (offload.release(): a model switch, a reset): the owner of
    state kept beside the model while it is suspended (an engine, its graphs) frees it for good."""
    _release_callbacks.setdefault(module, set()).add(callback)


def _released(manager):
    for model in manager.models.values():
        for module in model.modules():
            for callback in _release_callbacks.pop(module, ()):
                callback()
    _release_pending()


def register_resource(module, prepare, release):
    """Tie a shared execution resource to a model's GPU residency.

    prepare(device) runs before its first owner loads, outside graph warmup;
    release() runs after its last owner unloads and its graphs are destroyed.
    Register before profiling, with the same callback pair for models sharing the resource. Neither
    callback may retain the model or allocate resources at registration time.
    """
    _resources.setdefault(module, set()).add((prepare, release))


def _load_resources(manager, model_id):
    model = manager.models[model_id]
    for resource in manager.runtime_resources[model_id]:
        users = _resource_users.setdefault(resource, weakref.WeakSet())
        first = not users
        users.add(model)  # an interrupted preparation is cleaned up by unload_all too
        if first and resource in _pending_releases:  # never released: the graphs kept meanwhile replay at its addresses
            _pending_releases.discard(resource)
        elif first:
            from . import allocator
            with allocator.normal_allocations():
                resource[0](torch.device("cuda", torch.cuda.current_device()))


def _unload_resources(manager, model_ids):
    for model_id in model_ids:
        model = manager.models[model_id]
        for resource in manager.runtime_resources[model_id]:
            users = _resource_users.get(resource)
            if users is None:
                continue
            users.discard(model)
            if not users:
                del _resource_users[resource]
                _pending_releases.add(resource)
    _release_pending()


def _release_pending():
    from . import allocator
    if _pending_releases and (allocator.active != "vmm" or allocator.no_graphs()):  # graphs outlive their model's load with the VMM allocator only
        for resource in list(_pending_releases):
            _pending_releases.discard(resource)
            resource[1]()


def _register(manager, models):
    owners = {model_id: (weakref.ref(manager), model_id) for model_id in models}
    manager.runtime_resources = {}
    for model_id, model in models.items():
        resources = manager.runtime_resources[model_id] = set()
        for module in model.modules():
            _owners[module] = owners[model_id]
            resources.update(_resources.get(module, ()))
    # A separately managed root owns itself even when another model contains it.
    for model_id, model in models.items():
        _owners[model] = owners[model_id]


def _unregister(manager):
    for module, (reference, _) in list(_owners.items()):
        if reference() is manager:
            del _owners[module]


def _owner(module):
    entry = _owners.get(module)
    if entry is None:
        return None
    manager = entry[0]()
    return None if manager is None else (manager, entry[1])


def verbose_level(module):
    """The verbose level of the offload object managing module (0 for an unmanaged module)."""
    owner = _owner(module)
    return 0 if owner is None else owner[0].verboseLevel


def execution_device(module):
    """Return the execution device, even while managed weights are on CPU.

    An unmanaged module uses its first parameter/buffer's device, or CPU if empty.
    Registration is removed when its offload manager is released.
    """
    from .experts import ExpertBank
    if isinstance(module, ExpertBank):
        return torch.device("cpu")
    if _owner(module) is not None:
        return torch.device("cuda")
    tensor = next(module.parameters(), None)
    if tensor is None:
        tensor = next(module.buffers(), None)
    return torch.device("cpu") if tensor is None else tensor.device


def lookup_on_cpu(*modules):
    """Mark modules that MMGP computes on the CPU, their weights kept in RAM, never in VRAM: a token table only gathers the rows of a
    prompt, the same values as on the GPU, without moving the whole table (2 GB for an umT5 or a Gemma 3) at each load. Their tensor
    inputs go to the CPU and their output comes back to the execution device. Call it on the loaded modules, before the offload
    profile: a quantized table (a module whose tensors are not plain) keeps the GPU path of its qtype. A module tied to a marked one
    (a head sharing the table) must be marked too, with unused when it never runs."""
    for module in modules:
        module._mm_on_cpu = True


def map_in_ram(*modules):
    """Mark modules whose parameters MMGP keeps in reserved RAM mapped in the GPU's address space, never in VRAM: their kernels read the
    rows they need in place, over the bus, inside CUDA graphs too and with indices computed on the GPU (a token table read for a few tokens
    at each step). The parameters stay the modules' own, as CUDA views of their RAM, outside the blocks, base and budgets; the RAM is
    charged to the reserved RAM while it exists. Parameters of other modules sharing their tensors follow them: never mark a table that a
    module reads whole at each call (a head tied to it), which would read it over the bus. Call it on the loaded modules, before the offload
    profile; without CUDA, or without reserved RAM left, the modules keep their usual placement."""
    for module in modules:
        module._mm_mapped = True


def is_mapped(tensor):
    """True for a parameter kept in mapped RAM (map_in_ram): a CUDA view of RAM, whose reads cross the bus."""
    from .mapped import is_mapped
    return is_mapped(tensor)


def unused(*modules):
    """Mark modules that never run, such as the output head of a language model whose hidden states condition a generator (called through
    its base model): MMGP keeps their weights in RAM, out of VRAM, pinning and budgets, quantized or not, and raises if one runs. Call it on
    the loaded modules, before the offload profile."""
    for module in modules:
        module._mm_unused = True


def prefer_towers(model, *names, startup=()):
    """Prefer repeatedly used towers over occasional ones when keeping blocks in VRAM. Pass ModuleList paths in decreasing
    order of reuse before profiling. A pass of the first tower is the unit of measurement for dynamic preload.

    startup names secondary towers that can run before that first pass. Their first block can open a separate
    measurement on load so individual blocks can capture immediately without changing the order of residency.
    The primary tower still measures each of its own passes. Declare only towers visited via their block hooks.
    """
    startup = (startup,) if isinstance(startup, str) else tuple(startup)
    if any(name not in names[1:] for name in startup):
        raise ValueError("A startup tower must be a secondary tower in the preload preference order.")
    model._preload_towers = tuple(name + "." for name in names)
    model._preload_startup_towers = tuple(name + "." for name in startup)


def restore_towers(model, *names):
    """Restore the resident blocks of these ModuleLists progressively on a measured dynamic reload.

    Declare before profiling. Each block must be reached through its own MMGP hooks, in ascending order
    within a tower. Do not opt in blocks read directly by another block or by a graph spanning blocks.
    This is execution order within a tower, independent of the residency priority in prefer_towers.
    """
    model._mm_restore_towers = tuple(name + "." for name in names)


def limit_streaming(model, *, prefetch_window, ram_floor):
    """Before profiling, cap speculative ordinary block transfers and leave RAM for this model's
    workspace during streaming. The RAM floor is in bytes and cannot reserve more than half the host."""
    from . import offload
    model._mm_prefetch_limit = prefetch_window
    model._mm_stream_floor = min(ram_floor, offload.physical_memory // 2)


def next_block(block, following):
    """The block MMGP loads ahead while `block` runs, when the model's order of blocks is known better than MMGP's guess: `following`, a
    block of the same model, or None for none (the last block of a generation). Without it MMGP takes the next block of `block`'s tower,
    and after the last block of a tower the block that came next when it last ran, a miss when that order changes between passes (a
    head run at the last step only): the block loaded for nothing goes back and the right one loads without overlap. Call it before the
    offload profile for a fixed order (a tower always followed by another), or before the pass for an order that changes."""
    # a weak reference: no submodule (no parameters, no state dict entry), and no reference between modules that would delay their release
    block.__dict__["_mm_next_block"] = None if following is None else weakref.ref(following)


def finish_pass(module):
    """Stop measuring a finished model before a separate phase such as streaming VAE decode.
    Call outside capture, after the last block and before the next phase allocates. No weights
    are unloaded. A model without an active automatic preload cycle needs no action.
    """
    owner = _owner(module)
    if owner is not None:
        manager, model_id = owner
        if manager.auto_preload is not None:
            manager.auto_preload.finish_pass(model_id)


def ensure_loaded(module):
    """Load a managed model's base/preloaded weights; leave block swapping to MMGP.

    Use before custom entry points that read weights without calling a hooked
    forward. Unmanaged modules are unchanged. This does not pin a model in VRAM.
    """
    owner = _owner(module)
    if owner is not None:
        manager, model_id = owner
        manager.ensure_model_loaded(model_id)


_overlap = ContextVar("mmgp_overlap", default=None)


def _finish_before_capture(stream):
    pair = _overlap.get()
    if pair is not None:
        manager, model_id = pair
        manager.wait_prefetch(model_id)
        manager.transfer_stream.synchronize()


@contextmanager
def load_alongside(module, running):
    """Restore a whole co-tenant while the caller runs a pass of the resident model.

    Only use running in the body. The restored module is ready on the caller's stream on exit.
    Streamed or unrelated models use their usual synchronous load.
    """
    owner, active = _owner(module), _owner(running)
    if (owner is None or active is None or owner[0] is not active[0] or owner[1] == active[1]
            or requires_layer_offload(module) or requires_layer_offload(running) or not weights_resident(running)):
        ensure_loaded(module)
        yield
        return
    with owner[0].load_alongside(owner[1], active[1]) as submitted:
        if not submitted:
            yield
            return
        from . import cuda_graphs
        cuda_graphs.register_capture_setup(_finish_before_capture)
        token = _overlap.set(owner)
        try:
            yield
        finally:
            _overlap.reset(token)


def prefetch(*modules):
    """Load managed models on a helper thread ahead of their next call (offload.prefetch_models), for a caller that knows they run soon:
    their transfers hide behind other work. Their next call waits for the prefetch. Unmanaged modules are ignored."""
    by_manager = {}
    for module in modules:
        owner = _owner(module)
        if owner is not None:
            by_manager.setdefault(owner[0], []).append(owner[1])
    for manager, model_ids in by_manager.items():
        manager.prefetch_models(model_ids)


def unload(module, *, collect=True):
    """Unload only the managed model owning module, leaving its co-tenants and profile in place.

    For frequent handoffs with no GPU tensors held in reference cycles, collect=False skips the
    explicit cycle scan. Synchronization, weight release and allocator cleanup still run.
    """
    owner = _owner(module)
    if owner is not None:
        manager, model_id = owner
        with manager.park_lock:
            if model_id in manager.active_models_ids:
                manager.unload_all(keep=tuple(name for name in manager.models if name != model_id), collect=collect)


def state_stream(module, name="state", *, pageable=False):
    """Explicitly scheduled producer/consumer records using the KV state ring's transfers.

    With pageable=True only the shared transfer rings use reserved RAM. The records stay
    in pageable RAM and transfer synchronously if the rings do not fit the budget.
    """
    from .state_ring import TensorStateStream
    owner = _owner(module)
    return TensorStateStream(execution_device(module), owner[0] if owner else None, name, pageable=pageable)


def state_ring(blocks, name="state", resident=False, minimal=False):
    """A state ring (mmgp.state_ring.StateRing) for tensors a model computes once per block and reads at every pass (a cached attention
    prefix), blocks: the model's blocks (a ModuleList, called one by one), or a list of some of them in their order of use (blocks of one
    kind whose state has its own layout; the ring of each kind then fetches the next block of its kind). Kept in RAM and streamed block by block on the transfer stream of
    the model's offload object, with the weights, following MMGP's schedule for these blocks (its prefetch window; records locked for the
    blocks whose weights are pinned, then, for a model MMGP pins, for those kept in VRAM, as far as the reserved RAM allows; the others moved
    ahead through MMGP's staging ring with their blocks): each block's forward fetches its state. The model calls store(block, tensors) once per block, and release() at the end.
    resident: blocks whose weights MMGP keeps in VRAM may keep their state there too, in the room their preload leaves (see mmgp.state_ring;
    the model then reads the lists store() returns at each pass). resident="dynamic" (where dynamic_state(blocks)): a cache the model
    computes on the GPU can stay in VRAM after all weights fit. A first pass may store a complete bank inside that allowance.
    Later passes can promote groups from RAM using measured room. minimal: only the running block (one slot, released after each block, no
    prefetch)."""
    from .state_ring import StateRing
    owner = _owner(blocks if isinstance(blocks, torch.nn.Module) else blocks[0])
    if owner is None:
        return StateRing(len(blocks), torch.device("cuda", torch.cuda.current_device()), None, name, modules=blocks, minimal=minimal)
    manager, model_id = owner
    names = {module: name for name, module in manager.models[model_id].named_modules()}
    entries = [f"{model_id}/{names[block]}" for block in blocks]  # the blocks' entries: the ring follows their schedule
    return StateRing(len(blocks), torch.device("cuda", torch.cuda.current_device()), manager, name, modules=blocks, model_id=model_id, entries=entries,
                     resident=resident, minimal=minimal)


def state_room(module):
    """Uncommitted bytes for optional caches after the automatic preload's weights and state.
    Zero until measured and while weights stream. Check between passes, outside graph capture.
    A hint for choosing recomputation. Use a dynamic ring for the actual allocation and eviction.
    """
    if isinstance(module, (list, tuple)):
        if not module:
            return 0
        module = module[0]
    owner = _owner(module)
    if owner is None:
        return 0
    manager, model_id = owner
    if not dynamic_preload(module) or not weights_resident(manager.models[model_id]):
        return 0
    return max(0, manager.state_room(model_id) - manager.state_commitment(model_id))


def dynamic_state(module):
    """Whether a state ring of these blocks (a module, or a list of blocks) can place its state dynamically (state_ring(blocks,
    resident="dynamic")): their model is managed by MMGP with its VRAM allocator, which reports the VRAM shortages."""
    from . import allocator
    return _owner(module if isinstance(module, torch.nn.Module) else module[0]) is not None and allocator.active == "vmm"


def weights_resident(module):
    """Whether the weights of a managed module are all in VRAM now (its model loaded, none of the blocks under the module streamed; expert
    banks aside): an MMGP graph stage that runs this module may then span several of its blocks (see cuda_graphs.run). For a submodule
    (e.g. the language model of a larger model), only its own blocks count: blocks the stage never runs may stay out of VRAM. Check it at
    each call: a dynamic preload can release blocks between calls. Unmanaged modules: True."""
    owner = _owner(module)
    if owner is None:
        return True
    manager, model_id = owner
    if model_id not in manager.active_models_ids:
        return False
    names = _block_names.get(manager)
    if names is None:  # the blocks of a model are those of its profile
        names = _block_names[manager] = {}
    model = manager.models[model_id]
    blocks = names.get((model_id, id(module)))
    if blocks is None:
        prefix = model_id + "/" + ("" if module is model else next(name for name, m in model.named_modules() if m is module) + ".")
        blocks = names[(model_id, id(module))] = [name[len(model_id) + 1:] for name, size in manager.blocks_of_modules_sizes.items() if size and name.startswith(prefix)]
    preloaded = manager.preloaded_blocks_per_model[model_id]
    return all(name in preloaded for name in blocks)


def _running():
    # the managed model used last among those loaded (the one running), as (offload object, model id)
    from . import offload
    used = [(manager.used.get(model_id, 0), id(manager), manager, model_id) for manager in list(offload._managers) if manager.models is not None and not manager.parked
            for model_id in manager.active_models_ids]
    return max(used)[2:] if used else None


def pass_weight_bytes(module=None, *, planned=False):
    """Bytes a pass over the blocks of a managed model's towers adds, at the least, to the VRAM allocated now for their weights: the slots
    of its streamed blocks not allocated yet (the prefetch window + 1 of its largest block), less its blocks kept in VRAM, which the VRAM
    pressure releases (an automatic or a manual preload): the model as if it streamed every block. Negative when releasing them leaves room.
    0 for an unmanaged module or a model whose towers are loaded whole. module None: the model running (the one used last).
    planned: include the future prefetch window even before the first block creates the staging ring."""
    owner = _running() if module is None else _owner(module)
    if owner is None:
        return 0
    manager, model_id = owner
    towers = tuple(model_id + "/" + name for name in manager.towers_per_model.get(model_id, ()))
    sizes = [size for name, size in manager.blocks_of_modules_sizes.items() if size and name.startswith(towers)] if towers else []
    if not sizes:
        return 0
    allocated = manager.slot_bytes(model_id)
    preloaded = sum(size for name, size in manager.preloaded_blocks_per_model[model_id].items() if (model_id + "/" + name).startswith(towers) and manager.block_in_vram(model_id, name))
    window = manager.model_prefetch_window(model_id)
    if planned and model_id in manager.planned_windows:
        window = max(window, manager.pipelined_window(model_id))
    return (window + 1) * max(sizes) - allocated - preloaded


_block_names = weakref.WeakKeyDictionary()  # an offload manager -> (model id, id of a module of the model) -> the names of its blocks
_tower_entries = weakref.WeakKeyDictionary()  # a tower (ModuleList) -> (model id, the entry name of each of its blocks)
JOINT_PASS_COMPUTE_SHARE = 0.5  # of one prediction's compute estimated at the probed BF16 rate: the transfers above which a joint pass saves time (INT8 GEMMs run about twice as fast)
_compute_rates = {}  # device name -> multiply-adds per second of a large BF16 GEMM (probed once)
_tower_params = weakref.WeakKeyDictionary()  # offload manager -> (model id, tower) -> (blocks, parameter count)
_joint_notices = set()


def _compute_rate(device):
    """Multiply-adds per second of a large BF16 GEMM on this device, probed once (a few milliseconds) and kept under ~/.triton/autotune."""
    import json
    from pathlib import Path
    name = torch.cuda.get_device_name(device)
    rate = _compute_rates.get(name)
    if rate is not None:
        return rate
    path = Path.home() / ".triton" / "autotune" / "mmgp_compute_rate.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    rate = saved.get(name)
    if rate is None:
        a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
        best = float("inf")
        for _ in range(4):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(4):
                torch.mm(a, a)
            end.record()
            end.synchronize()
            best = min(best, start.elapsed_time(end) / 4)
        del a
        rate = saved[name] = 4096 ** 3 / (best / 1000)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        except OSError:
            pass
    _compute_rates[name] = rate
    return rate


def joint_pass_useful(module, tokens, features, predictions=2, *, tower=None):
    """Whether computing the predictions of a step together, in one pass over the blocks of a managed model (WanGP's Boost: each
    block loaded once for all of them, their activations held together, a few GB at a hundred thousand tokens), still saves time with
    the model's current residency. It saves the transfers of the blocks streamed at each pass (not preloaded, not kept by its
    automatic preload), but only where they are not hidden behind the compute of one prediction (MMGP transfers the next block while
    one runs): a pass of many tokens is bound by its compute, and a model kept in VRAM transfers nothing. tokens: the tokens of one
    prediction; features: the model's width (self-attention's share of the compute: 2 x tokens^2 x features multiply-adds per block).
    The transfer rate is MMGP's measured host-to-GPU rate, the compute that of the blocks' linears (tokens x their parameters) and
    attention at a probed BF16 rate; the joint pass is kept while the transfers exceed JOINT_PASS_COMPUTE_SHARE of that compute.
    Expert banks (mmgp.experts) are left out of both: each bank call streams the experts it does not hold in VRAM, whatever the joint
    pass (models that call a bank once per prediction transfer its experts once per prediction). Unmanaged modules, or a single
    prediction: False. For a backbone split into independently executed towers, pass the ModuleList path
    in tower. Count its blocks only, with their current placement, even when other towers are fully streamed."""
    owner = _owner(module)
    if owner is None or predictions < 2:
        return False
    manager, model_id = owner
    from .offload import _pcie_rate
    per_model = _tower_params.setdefault(manager, {})
    cache_key = (model_id, tower)
    towers = per_model.get(cache_key)
    if towers is None:  # the blocks MMGP streams (entries model_id/name) and their parameters, tied ones and buffers once
        prefix = model_id + "/" + (tower + "." if tower else "")
        names = [name[len(model_id) + 1:] for name, size in manager.blocks_of_modules_sizes.items() if size and name.startswith(prefix)]
        params = sum(p.numel() for name in names for _, _, p, is_buffer, tied in manager.blocks_of_modules[model_id + "/" + name] if not is_buffer and tied is None)
        towers = per_model[cache_key] = (names, params)
    names, params = towers
    preloaded, plan = manager.preloaded_blocks_per_model[model_id], None if manager.auto_preload is None else manager.auto_preload.plans.get(model_id)
    streamed = sum(manager.blocks_of_modules_sizes[model_id + "/" + name] for name in names
                   if name not in preloaded and not (plan is not None and manager.auto_preload.own_buffer(model_id, name)))
    if streamed == 0:
        useful = False
    else:
        device = torch.device("cuda", torch.cuda.current_device())
        compute_s = (tokens * params + 2 * tokens * tokens * features * len(names)) / _compute_rate(device)  # multiply-adds
        transfer_s = streamed / _pcie_rate()
        useful = transfer_s > JOINT_PASS_COMPUTE_SHARE * compute_s
    label = model_id if tower is None else model_id + "/" + tower
    key = (label, tokens, predictions, useful)
    if not useful and key not in _joint_notices:
        _joint_notices.add(key)
        from tqdm import tqdm
        tqdm.write(f"[mmgp] Boost off for '{label}' ({tokens} tokens, {predictions} predictions): "
                   + ("its blocks stay in VRAM, nothing to save." if streamed == 0 else "its transfers hide behind the compute; the predictions run one after the other, with less VRAM."))
    return useful


def requires_staging(module, *, tower=None):
    """Whether any streamed weight block needs host staging before transfer to the GPU.

    A caller alternating towers can keep longer runs together when switching would
    replace work in the staging ring. Query at the boundary, outside graph capture.
    Uses the current preload and pin plan, without submitting transfers. Expert
    banks and state rings have their own schedules. Unmanaged modules return False.
    """
    owner = _owner(module)
    if owner is None:
        return False
    manager, model_id = owner
    prefix = model_id + "/" + (tower + "." if tower else "")
    preloaded = manager.preloaded_blocks_per_model[model_id]
    plan = None if manager.auto_preload is None else manager.auto_preload.plans.get(model_id)
    for entry, size in manager.blocks_of_modules_sizes.items():
        if not size or not entry.startswith(prefix):
            continue
        name = entry[len(model_id) + 1:]
        if name in preloaded or plan is not None and manager.auto_preload.own_buffer(model_id, name):
            continue
        if manager.needs_staging(entry):
            return True
    return False


def resident_runs(module, blocks):
    """The blocks of a tower of a managed model (a ModuleList of its blocks) as runs (start, stop, resident) that cover them in order:
    the blocks of a resident run are kept in VRAM now, the others are streamed when they run (all are resident while their model is
    loaded whole). The first block of a tower where an automatic preload starts its cycles is a run of its own, not resident, as are
    the blocks of a model not loaded yet. Query it at each pass: a dynamic preload changes the blocks kept between calls."""
    owner = _owner(module)
    if owner is None:
        return ((0, len(blocks), True),)
    manager, model_id = owner
    entries = _tower_entries.get(blocks)
    if entries is None or entries[0] != (id(manager), model_id):
        model = manager.models[model_id]
        prefix = next(name for name, submodule in model.named_modules() if submodule is blocks) + "."
        names = [prefix + str(index) for index in range(len(blocks))]
        entries = _tower_entries[blocks] = ((id(manager), model_id), [name if manager.blocks_of_modules_sizes.get(model_id + "/" + name) else None for name in names])
    names = entries[1]
    if model_id not in manager.active_models_ids:
        return ((0, len(blocks), False),)
    preloaded = manager.preloaded_blocks_per_model[model_id]
    flags = [name is None or name in preloaded for name in names]
    plan = None if manager.auto_preload is None else manager.auto_preload.plans.get(model_id)
    if plan is not None:
        from .auto_preload import LM_AHEAD
        plan.stages, plan.ahead = True, plan.ahead and LM_AHEAD  # stages of several blocks, whose graphs follow the blocks in VRAM: they wait for a settled plan
    if plan is not None and names and plan.first == names[0]:
        flags[0] = False
    runs, start = [], 0
    for index in range(1, len(flags) + 1):
        if index == len(flags) or flags[index] != flags[start] or not flags[start]:
            runs.append((start, index, flags[start]))
            start = index
    return tuple(runs)


def place_experts(module):
    """Place a managed model's optional GPU expert copies now, outside graph recording (e.g. at the first step of a decoding loop replayed
    as one graph, which MMGP's hooks never see): as many as its budget or the dynamic preload allows, ordinary blocks first; never
    shrinks them. Returns False while its ordinary blocks are not all resident yet (call again at a later step). Models without
    experts: True."""
    owner = _owner(module)
    if owner is None:
        return True
    manager, model_id = owner
    residency = manager.expert_residency.get(model_id)
    return residency is None or residency.place()


def adapt_experts(module):
    """To be called at each decoding pass of a model replayed by graphs, outside their recording: lets its GPU expert copies follow the routing (Residency.adapt)."""
    owner = _owner(module)
    if owner is not None:
        residency = owner[0].expert_residency.get(owner[1])
        if residency is not None:
            residency.adapt()


def plan_experts(module):
    """To be called while the host waits for a decoding pass: the numbers of a round of its GPU expert copies (Residency.plan_round), which the GPU then does not wait for."""
    owner = _owner(module)
    if owner is not None:
        residency = owner[0].expert_residency.get(owner[1])
        if residency is not None and residency.elastic:
            residency.plan_round()


_shared_memory = {}


def shared_memory(device=None):
    """True on a GPU that shares the system's memory (an integrated NVIDIA GPU: RTX Spark, DGX Spark, Jetson): its VRAM and the RAM are
    the same chips, so weights kept in reserved RAM are read in place nearly as fast as from VRAM, and moving them costs a copy within
    that memory. MMGP then fills VRAM first, keeps the rest in reserved RAM read in place, and moves parked models there instead of
    unloading them."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    index = torch.cuda._utils._get_device_index(device, optional=True)
    if index not in _shared_memory:
        _shared_memory[index] = bool(torch.cuda.get_device_properties(index).is_integrated)
    return _shared_memory[index]


def dedicated_memory(properties):
    """The GPU's own memory (NVML's total; CUDA's total adds the shared system memory Windows lends it), None without NVML."""
    try:
        import pynvml
    except ImportError:
        return None
    bus = f"{properties.pci_domain_id:08X}:{properties.pci_bus_id:02X}:{properties.pci_device_id:02X}.0"
    try:
        pynvml.nvmlInit()
        return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByPciBusId(bus)).total
    except pynvml.NVMLError:
        return None


_vram_capacity = {}


def vram_capacity(device=None):
    """The GPU's VRAM in bytes: CUDA's total, except on a shared-memory GPU, where CUDA's total adds the system memory Windows lends it
    (RTX Spark: 110 GiB for its own 62.5): its own memory there, an emulated card (--max-vram) being the smaller."""
    index = torch.cuda._utils._get_device_index(device, optional=True)
    properties = torch.cuda.get_device_properties(index)
    if not shared_memory(index):
        return properties.total_memory
    if index not in _vram_capacity:
        _vram_capacity[index] = dedicated_memory(properties)
    return properties.total_memory if _vram_capacity[index] is None else min(properties.total_memory, _vram_capacity[index])


def collect_if_needed():
    """For audited stage boundaries after dropping temporary tensors. Leave cycles to normal GC when VMM
    has headroom. Keep explicit collection for teardown, cancellation and known owners of cyclic storage."""
    from . import offload
    if offload._needs_gc(0):
        gc.collect()


def free_vram():
    """VRAM free now on the current GPU, in bytes: what an allocation can still take without pressure on a model running, the VRAM of parked
    models included (offload.park: they give it back first, as allocations need it)."""
    from . import allocator, memory_pressure
    if allocator.active == "vmm":
        state = allocator.stats()
        return allocator.room() + state["reserved"] - state["allocated"] + memory_pressure.reclaimable()
    return torch.cuda.mem_get_info()[0]


def reclaimable_vram():
    """VRAM allocated now that new allocations get back as they need it, in bytes: that of parked models (offload.park).
    To add to a reading of the free VRAM that counts it as used (free_vram() has it)."""
    from . import allocator, memory_pressure
    return memory_pressure.reclaimable() if allocator.active == "vmm" else 0


def lendable_experts(module):
    """VRAM of the GPU expert copies that a prompt pass may take over for its duration, in bytes: those of a placement that follows the routing, which gives them back in place while decoding."""
    owner = _owner(module)
    residency = None if owner is None else owner[0].expert_residency.get(owner[1])
    return residency.nbytes if residency is not None and residency.elastic else 0


def streamed_experts(module):
    """Bytes of the experts of a managed model that have no GPU copy now: what each of its passes of many tokens reads through its stream (stream_experts)."""
    owner = _owner(module)
    residency = None if owner is None else owner[0].expert_residency.get(owner[1])
    return 0 if residency is None else residency.streamed_bytes()


def resident_experts(module):
    """The share of the experts of a managed model that have a GPU copy now (0 to 1: the count "Experts on GPU" reports); None for a model
    without experts. Cheap enough for each pass. (Not nbytes: an elastic placement counts there its slabs, which stay when experts leave them.)"""
    owner = _owner(module)
    residency = None if owner is None else owner[0].expert_residency.get(owner[1])
    if residency is None:
        return None
    return len(residency.loaded) / len(residency.ranking) if residency.ranking else 1.0


def expert_ring(module, bank, tokens, maximum, *, initial=None, signature=()):
    """Return a GPU ring byte limit and optional timing key for stream_experts.
    Dense diffusion passes opt in. Keep explicit limits, LM prompt placement
    and short, sparsely routed calls independent of these samples."""
    from . import expert_stream, read_ahead, cuda_graphs
    from .auto_preload import token_model
    cold = maximum if initial is None else min(maximum, initial)
    if (tokens < expert_stream.AHEAD_TOKENS or maximum <= 2 * expert_stream.REGION_BYTES
            or not bank.dense_pass or read_ahead.direct_mode() != "auto" or not expert_stream.ENABLED):
        return cold, None
    owner = _owner(module)
    if owner is None:
        return cold, None
    manager, mid = owner
    residency = manager.expert_residency.get(mid)
    if (residency is None or residency.elastic or token_model(manager.models[mid], mid)
            or shared_memory() or cuda_graphs.recording() or torch.cuda.is_current_stream_capturing()):
        return cold, None
    count = min(bank.num_experts, expert_stream.batch_experts(bank))
    size = count * bank.expert_nbytes
    key = tokens, size, count, read_ahead.cache_first(), signature
    timing = residency.ring_timing
    if timing is None or timing.key != key or timing.sample is None:
        return cold, key
    regions = timing.sample.regions(size, maximum // expert_stream.REGION_BYTES)
    return regions * expert_stream.REGION_BYTES, key


def stream_experts(module, banks, tokens, nbytes=0, ring_bytes=None, *, ring_key=None):
    """A context for a pass of tokens over banks of experts (in their order of use) of a managed model: those out of VRAM stream ahead of their use through a ring instead of being uploaded by each bank (mmgp.expert_stream). nbytes: the VRAM the pass will allocate
    beside its ring, which a placement following the routing lends if it is not free; ring_bytes: the most VRAM the ring may take; a bank may come several times (the branches of a
    guidance). ring_key opts into a sparse measurement for expert_ring. A plain context for models without a residency."""
    from . import expert_stream
    owner = _owner(module)
    residency = None if owner is None else owner[0].expert_residency.get(owner[1])
    if residency is None or not expert_stream.ENABLED:
        return nullcontext()
    if ring_key is None:
        return residency.streaming(banks, tokens, nbytes, ring_bytes)
    return residency.streaming(banks, tokens, nbytes, ring_bytes, ring_key=ring_key)


def placement_generation():
    """A number that changes whenever MMGP installs a tensor in a managed module (a block loaded, released or moved). CUDA graphs a model records itself
    read its weights where they are: it compares this number with the one of their capture and records them again when it changed (MMGP's own graphs,
    cuda_graphs.run, follow the weights by themselves)."""
    from . import offload
    return offload._placement_generation


def dynamic_preload(module):
    """Whether an automatic VRAM preload manages this model's blocks: it keeps as many as fit and releases some when another allocation
    needs VRAM (a co-tenant loaded beside it then takes only what it needs), keeping them again later as they run."""
    owner = _owner(module)
    if owner is None:
        return False
    manager, model_id = owner
    return manager.auto_preload is not None and model_id in manager.auto_preload.plans


def requires_layer_offload(module):
    """Whether this owner's weights may move during execution or include CPU experts.

    Whole-model external CUDA graphs need stable weight addresses. A dynamic
    preload remains reclaimable even when it currently happens to fit entirely.
    MMGP's own block graphs support these models and share their release lifecycle.
    """
    owner = _owner(module)
    if owner is None:
        return False
    manager, model_id = owner
    if model_id in manager.expert_residency:
        return True
    if manager.auto_preload is not None and model_id in manager.auto_preload.plans:
        return True
    return any(name.startswith(model_id + "/") and size for name, size in manager.blocks_of_modules_sizes.items())


DISPOSABLE_PRIORITY = 2  # in the VRAM pressure order (mmgp.memory_pressure): after ring state (-1), expert copies (0) and preloaded blocks (1)


class Disposable:
    """VRAM held by a managed model's own code beside its weights (a cache, a workspace) that it can do without and rebuild: see
    disposable()."""

    def __init__(self, manager, model_id, name, release):
        self.manager, self.model_id, self.name, self._release = manager, model_id, name, release
        self.released, self.idle_thread, self.idle_depth = False, None, 0
        if manager is not None:
            from . import memory_pressure
            memory_pressure.register(self, DISPOSABLE_PRIORITY)

    def close(self):
        """The asset is gone (freed by its owner): no more release."""
        self.released = True
        if self.manager is not None:
            from . import memory_pressure
            memory_pressure.unregister(self)

    @contextmanager
    def idle(self):
        """Its owner does not use it meanwhile (code on this thread that runs other models): MMGP may release it if VRAM runs short."""
        import threading
        self.idle_thread, self.idle_depth = threading.get_ident(), self.idle_depth + 1
        try:
            yield
        finally:
            self.idle_depth -= 1

    def on_pressure(self, need, parked=False):
        """mmgp.memory_pressure: released when VRAM runs short, while its model's offload object is parked (any thread) or while its owner
        declared it idle (its thread), never during a CUDA graph capture. Returns the bytes the allocator got back."""
        import threading
        from . import allocator
        if need <= 0 or self.released or torch.cuda.is_current_stream_capturing() or not (parked or self.idle_depth and threading.get_ident() == self.idle_thread):
            return 0
        before = allocator.stats()["allocated"]
        self.close()
        try:
            self._release()
        except Exception as exc:  # the owner's code, inside an allocation: the allocation goes on with what was freed
            from tqdm import tqdm
            tqdm.write(f"VRAM short: the release of {self.name} failed: {exc}")
        freed = max(0, before - allocator.stats()["allocated"])
        if freed:
            from tqdm import tqdm
            tqdm.write(f"VRAM short, {freed / 2**20:0.0f} MB of {self.name} released")
        return freed


def disposable(module, name, release):
    """Declare VRAM that the code of a managed model holds beside its weights and can do without (e.g. the KV cache of a language model, a
    workspace): MMGP releases it, calling release(), only when an allocation finds the VRAM short (the automatic preloads of other models do
    not plan with it), in its pressure order: after the expert copies, the state kept in VRAM and the preloaded blocks, and only while it is
    not in use, i.e. while the model's offload object is parked (offload.park) or inside the returned Disposable's idle() scope on the
    owner's thread. release() frees the asset (it may copy it to RAM; it must not allocate VRAM) and runs at most once: the owner checks
    `released` before its next use and rebuilds it (declaring it again). close() when the owner frees it itself. Unmanaged modules get a
    Disposable that is never released."""
    owner = _owner(module)
    return Disposable(None, None, name, release) if owner is None else Disposable(owner[0], owner[1], name, release)


_reserved_caches = []  # (weak references of the module and of the cache) of reserved_cache(): neither is kept alive here


def reserved_cache(module, cache):
    """Declare a cache that module's code keeps in reserved RAM and can do without beyond a base size (e.g. a table's cache of rows read
    from the drive). On a GPU sharing the system's memory (shared_memory()), MMGP grows it into the Reserved RAM left once module's model is
    in memory, and shrinks it back to its base size first when reserved RAM runs short: the lowest priority of reserved RAM, below the
    overflow of the model running and the parked blocks of every model. Elsewhere it keeps its base size. The cache has reserved_bytes (its
    locked size now), base_bytes, wanted_bytes (the most it can use) and resize(nbytes) (False when the RAM was refused: it is then back at
    its base size). MMGP calls resize at a quiet point: on the owner's thread while its model loads, or while its offload object is parked."""
    _reserved_caches[:] = [(module_ref, cache_ref) for module_ref, cache_ref in _reserved_caches if module_ref() is not None and cache_ref() not in (None, cache)]
    _reserved_caches.append((weakref.ref(module), weakref.ref(cache)))
