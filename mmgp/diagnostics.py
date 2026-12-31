# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Diagnostics of a model's offload and CUDA graphs (a development tool): what a generation wasted, and what stays in VRAM between
generations, with what it takes to find the cause. On with MMGP_DIAGNOSTICS=1 or enable(); off, each record is one test of `enabled`.

Events, counted per model and cause since the last report:
- wasted load: a block loaded ahead that the model did not run next (the model's order changes between passes: runtime.next_block);
- slot flip: a block of a model with CUDA graphs that took another slot than its own (its graphs are captured once more per slot);
- capture: a graph captured for a module that already had one, with the part of its key that changed (weights moved, a new shape);
- graphs dropped: the graphs of a model that could not be kept when it unloaded, and why (a caller still holding one of their buffers);
- side pool kept: static buffers made after the first captures that stayed in VRAM while the graphs are suspended, and why.
- graph buffers: a warmup output moved into an existing destination, or a finished streamed block still present at pool restoration.
graph_summary() returns counts and reasons by model and block type. report() writes them and resets the interval.
report() adds the VRAM: allocated now against the level when diagnostics started, and the static buffers of suspended graphs still in VRAM,
and the CPU time of PyTorch's CPU thread pool, with what woke it under MMGP_CPU_OPS=1 (cpu_threads)."""
import collections
import dataclasses
import os
import time

trace_launches = os.environ.get("MMGP_GRAPH_LAUNCH_TRACE", "0") == "1"
compare_graphs = trace_launches or os.environ.get("MMGP_GRAPH_COMPARE", "0") == "1"
_comparison = None
enabled = compare_graphs or os.environ.get("MMGP_DIAGNOSTICS", "0") != "0" or os.environ.get("MMGP_CPU_OPS", "0") != "0"
_events = collections.Counter()  # (model, kind, detail) -> count
_baseline = None  # bytes allocated when the diagnostics started (before any model loaded)
_since = time.perf_counter()  # the start of the diagnostics or the last report: the time the generation took
MiB = 1 << 20


def enable():
    global enabled
    enabled = True
    _set_baseline()


def _set_baseline():
    global _baseline
    if _baseline is None:
        from . import allocator
        _baseline = allocator.stats()["allocated"] if allocator.active == "vmm" else None


def note(model, kind, detail=""):
    _events[(model, kind, detail)] += 1


# Per-report totals. Keep only strings and integers, never graph keys, bound methods or tensors.
_releases = []
_graph_buffers = []


def graph_memory(graphs):
    """Host counters only. Never reset a peak or retain a manager, tensor or frame."""
    from . import allocator
    stats = allocator.stats()
    manager = graphs.manager() if graphs.manager is not None else None
    resident = frozenset(manager.preloaded_blocks_per_model.get(graphs.name, ())) if manager is not None else frozenset()
    return stats, resident


def streamed_weight_pointer(manager, model, block):
    # Plain weights and biases are views into the transferred block. Avoid inspecting a quantized tensor's private layout.
    import torch
    largest, pointer = 0, None
    for parent, key, *_ in manager.blocks_of_modules.get(model + "/" + block, ()):
        tensor = parent._parameters.get(key, parent._buffers.get(key))
        if type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.is_cuda and tensor.layout == torch.strided:
            storage = tensor.untyped_storage()
            if storage.nbytes() > largest:
                largest, pointer = storage.nbytes(), storage.data_ptr()
    return pointer


def graph_buffer(graphs, reason, before, pointer=None):
    """Read the origin while the warmup allocation still exists, before _move releases it."""
    from .allocator import debug
    site = debug.allocation_sites({pointer}, stacks=True).get(pointer, {}) if pointer else {}
    stack = site.get("stack")
    if not stack:
        import traceback
        stack = [f"{frame.filename}:{frame.lineno} in {frame.name}" for frame in reversed(traceback.extract_stack(limit=16)[:-1])]
    _graph_buffers.append(dict(graph=id(graphs), model=graphs.name, reason=reason, before=before, after=graph_memory(graphs),
                               origin="Allocation" if site.get("stack") else "Detection", stack=stack))


def finish_graph_buffers(manager, unloaded):
    # A later weight transfer or the graph's consumer can reach a higher peak than the warmup itself.
    for event in _graph_buffers:
        if "end" not in event and event["model"] in unloaded:
            graphs = manager.cuda_graphs.get(event["model"])
            if id(graphs) == event["graph"]:
                event["end"] = graph_memory(graphs)


def _graph_buffer_report():
    if not _graph_buffers:
        return []
    lines = ["## CUDA graph buffer warnings", ""]
    for event in _graph_buffers:
        before, initial = event["before"]
        after, resident = event["after"]
        end, final = event.get("end", event["after"])
        lines += [f"- {event['model']} / {event['reason']}"]
        for key, title in (("graph_pools", "Graph pools"), ("reserved", "Reserved VRAM")):
            lines.append(f"  - {title} {before[key] / MiB:,.1f} -> {after[key] / MiB:,.1f} MiB ({(after[key] - before[key]) / MiB:+,.1f} MiB)")
        peak = max(stats["peak_reserved"] for stats in (before, after, end))
        lines.append(f"  - Highest observed reserved peak {peak / MiB:,.1f} MiB. Allocator recoveries since start of event {end['recoveries'] - before['recoveries']}.")
        lines.append(f"  - Preloaded blocks before and after {len(initial)} -> {len(resident)}" + (f" -> {len(final)} at unload" if "end" in event else ""))
        for label, blocks in (("Lost", initial - final), ("Added", final - initial)):
            if blocks:
                lines.append(f"    - {label} {', '.join(sorted(blocks)[:8])}" + (" ..." if len(blocks) > 8 else ""))
        lines.append(f"  - {event['origin']} stack, innermost first")
        lines.extend(f"    - {frame}" for frame in event["stack"])
    _graph_buffers.clear()
    return lines + [""]


def collect_release(model, point):
    """Replace one unconditional release collection. No audit on a switch, park or suspend."""
    import gc
    import threading
    from tqdm import tqdm

    # Inspect the heap *inside* the start callback, while recursive GC is inhibited.
    # No DEBUG_SAVEALL, strong owners, or second collection to dispose of the evidence.
    thread = threading.get_ident()
    samples = []
    errors = []

    def observe(phase, info):
        if phase != "start" or info["generation"] != 2 or threading.get_ident() != thread:
            return
        if gc.get_debug() & gc.DEBUG_SAVEALL:
            errors.append("gc.DEBUG_SAVEALL keeps unreachable objects alive")
            return
        try:
            from .allocator import ram_debug
            samples.append(ram_debug.release_snapshot())
        except Exception as error:
            errors.append(str(error))

    gc.callbacks.append(observe)
    try:
        gc.collect()
    finally:
        gc.callbacks.remove(observe)
    try:
        if not samples:
            raise RuntimeError(errors[0] if errors else "collector already busy")
        from .allocator import ram_debug
        result = ram_debug.released_storage(samples[0])
    except Exception as error:
        _releases.append((model, point, None, str(error)))
        tqdm.write(f"[MMGP] Release audit unavailable ({point}): {error}")
        return
    _releases.append((model, point, result, ""))
    if max(result["cpu"], result["cuda"]) >= MiB:
        tqdm.write(f"[MMGP] Warning: reference cycles at release of {model} ({point}) freed "
                   f"{result['cpu'] / MiB:.1f} MiB CPU and {result['cuda'] / MiB:.1f} MiB CUDA during GC.")
        for chain in result["chains"]:
            tqdm.write(f"  {chain}")


def _release_report():
    if not _releases:
        return []
    lines = ["## Reference cycles at permanent release", "",
             "Tensor storage that lost its last owner during the scheduled collection. These are process-wide observations.", ""]
    for model, point, result, error in _releases:
        if result is None:
            lines.append(f"- Release audit unavailable ({point}, {model}): {error}")
            continue
        lines.append(f"- Release cycles ({point}, {model}): CPU {result['cpu'] / MiB:.3f} MiB, "
                     f"CUDA {result['cuda'] / MiB:.3f} MiB, {result['storages']} storages")
        lines.extend(f"  - {chain}" for chain in result["chains"])
    _releases.clear()
    return lines + [""]


_graphs = collections.defaultdict(collections.Counter)
_reasons = collections.defaultdict(collections.Counter)
_COLUMNS = ("recorded", "copied", "early", "replayed", "relocated", "recaptured", "checked", "eager",
            "warmups", "late", "unscoped")


def graph(model, module, event, reason=None):
    """Count a block decision. Early replays are included in both copied and replayed."""
    key = model, type(module).__name__
    if event:
        _graphs[key][event] += 1
    if reason:
        _reasons[key][reason] += 1


def graph_summary():
    """Per-block-class counts and reasons since report(). Reading the snapshot does not reset it."""
    return [dict(model=model, block=kind, **{c: _graphs[model, kind][c] for c in _COLUMNS},
                 reasons=dict(_reasons[model, kind].most_common()))
            for model, kind in sorted(set(_graphs) | set(_reasons))]


# Executable events include Graph users outside BlockGraphs (for example a decoder's prefill).
_executables = collections.defaultdict(collections.Counter)


def executable(graph, decision):
    owner = graph.owner() if graph.owner is not None else None
    name = getattr(owner, "name", None) or (type(owner).__name__ if owner is not None else "unmanaged")
    _executables[str(name)][decision] += 1


def executable_summary():
    """Executable creation, reuse and fallback events by owner since the last report. Counts are cumulative, not live handles."""
    return {name: dict(counts.most_common()) for name, counts in sorted(_executables.items())}


def _executable_report():
    if not _executables:
        return []
    lines = ["## CUDA graph executables", "", "Events since the previous report. One executable can change hands many times.", ""]
    for name, counts in executable_summary().items():
        lines.append(f"### {name}")
        lines.extend(f"- {count}x {detail}" for detail, count in counts.items())
        lines.append("")
    _executables.clear()
    return lines


def compare_recording(manager, module, key, entry, weights, sample=None):
    global _comparison
    if _comparison is None:
        from .graph_compare import Comparison
        _comparison = Comparison()
    _comparison.observe(manager, module, key, entry, weights, sample[0] if sample is not None else None)


def _graph_report():
    global _comparison
    comparison, _comparison = _comparison, None
    rows = graph_summary()
    if not rows:
        return []
    lines = ["## CUDA graph decisions", "",
             "Early replays count as copies and replays. Recaptures record a previously seen call again, including after eviction or a change in storage.",
             "Warmups count eager preparations. Late copies ran a warmup before copying. Early copies used the recording immediately.",
             "Eager counts fallbacks inside graph dispatch. Unscoped counts wrapped blocks called outside a graph scope.",
             "", "| Model | Block | " + " | ".join(_COLUMNS) + " |", "|---|---|" + "---:|" * len(_COLUMNS)]
    for row in rows:
        lines.append(f"| {row['model']} | {row['block']} | " + " | ".join(str(row[c]) for c in _COLUMNS) + " |")
    for row in rows:
        if row["reasons"]:
            lines += ["", f"### {row['model']} / {row['block']}", ""]
            causes = sorted(row["reasons"].items(), key=lambda item: not item[0].startswith("Recorded again"))
            lines.extend(f"- {count}x {detail}" for detail, count in causes[:12])
    _graphs.clear()
    _reasons.clear()
    return (comparison.report() if comparison else []) + lines + [""]


def argument_path(tree, index):
    """Location of a signature leaf, including scalar fields repeated in several argument dataclasses."""
    def paths(value, path):
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                yield from paths(getattr(value, field.name), f"{path}.{field.name}")
        elif isinstance(value, dict):
            for k, item in value.items():
                yield from paths(item, f"{path}[{k!r}]")
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                yield from paths(item, f"{path}[{i}]")
        else:
            yield path
    return next((path for i, path in enumerate(paths(tree, "call")) if i == index), None)


def _logical_key(key):
    # The same operation may need new weights or static buffers. A new shape, LoRA, method or policy is a different call.
    weights = key[4]
    policy = weights[1:] if isinstance(weights, tuple) else ()
    return key[0], hash((key[1:4], policy, key[5], key[7:]))


def discarded(manager, key, reason):
    """Keep a bounded history across reports and clear(), without extending a graph or tensor's lifetime."""
    if not hasattr(manager, "_discarded"):
        manager._discarded = collections.OrderedDict()
    history = manager._discarded
    tag = _logical_key(key)
    history[tag] = reason
    history.move_to_end(tag)
    if len(history) > 2048:
        history.popitem(last=False)


def created(manager, module, key, keys, parts, copied):
    history = getattr(manager, "_discarded", None)
    reason = history.pop(_logical_key(key), None) if history else None
    if copied:
        graph(manager.name, module, "copied")
        return
    if not reason and any(other != key and _logical_key(other) == _logical_key(key) for other in keys):
        reason = "placement or static buffers changed while an equivalent call was cached"
    detail = key_change(key, [other for other in keys if other != key], parts)
    if reason:
        graph(manager.name, module, "recaptured", "Recorded again after " + reason)
        detail = "again: same key family after " + reason + (", " + detail[7:] if detail.startswith("again: ") else "")
    graph(manager.name, module, "recorded")
    note(manager.name, "capture", f"{detail} ({type(module).__name__})")


def shapes(tensors, top=4):
    """A short text of tensors' shapes and dtypes, the largest first."""
    tensors = sorted(tensors, key=lambda t: -t.untyped_storage().nbytes())
    text = ", ".join(f"{tuple(t.shape)} {str(t.dtype).replace('torch.', '')}" for t in tensors[:top])
    return text + (f" and {len(tensors) - top} more" if len(tensors) > top else "")


def _kept_statics():
    # per suspended graph manager: its static buffers outside the pools it suspended (bytes, the buffers), and its registered state
    from . import allocator, cuda_graphs
    found = []
    for manager in list(cuda_graphs._managers):
        if not manager.suspended:
            continue
        state = {cuda_graphs._storage(t) for tensors in manager.state.values() for t in tensors}
        kept = {}
        for buffer in manager.static.values():
            try:
                key = cuda_graphs._storage(buffer)
            except RuntimeError:  # an emptied storage (moved to RAM)
                continue
            if key in state or allocator.in_pool(buffer, manager.pool) or manager.side_suspended and allocator.in_pool(buffer, manager.side_pool):
                continue
            kept[key] = buffer
        state_bytes = sum(t.untyped_storage().nbytes() for tensors in manager.state.values() for t in tensors)
        if kept or state_bytes:
            found.append((manager.name, sum(b.untyped_storage().nbytes() for b in kept.values()), list(kept.values()), state_bytes))
    return found


def _describe(holder, target, depth=2):
    # what a referrer of target is: the attribute of an object, a module's global, a closure, a container (and what holds it)
    import gc
    import inspect
    import types
    if isinstance(holder, dict):
        key = next((k for k, v in holder.items() if v is target), "?")
        owners = [o for o in gc.get_referrers(holder) if getattr(o, "__dict__", None) is holder]
        if owners:
            owner = owners[0]
            return f"global {key!r} of {owner.__name__}" if isinstance(owner, types.ModuleType) else f"{type(owner).__module__}.{type(owner).__qualname__}.{key}"
        for owner in gc.get_referrers(holder):  # a module's global dict (a library's cache): its name
            if isinstance(owner, dict) and owner is not holder:
                name = next((k for k, v in owner.items() if v is holder), None)
                module = next((m for m in gc.get_referrers(owner) if isinstance(m, types.ModuleType) and m.__dict__ is owner), None) if name else None
                if module is not None:
                    return f"{module.__name__}.{name}[{key!r}]"
        return f"dict key {key!r}"
    if type(holder).__name__ == "cell":
        functions = [f for f in gc.get_referrers(holder) if isinstance(f, tuple)]
        functions = [g for t in functions for g in gc.get_referrers(t) if inspect.isfunction(g)]
        return f"closure variable of {functions[0].__qualname__}" if functions else "closure variable"
    if isinstance(holder, (list, tuple, set)):
        if depth == 0:
            return type(holder).__name__
        referrers, parent = gc.get_referrers(holder), None
        for ref in referrers:  # an owning dict (an object's attributes, a module's globals) before other containers
            if ref is not referrers and ref is not holder and not inspect.isframe(ref) and isinstance(ref, (dict, list, tuple)) and (parent is None or isinstance(ref, dict)):
                parent = ref
        return f"{type(holder).__name__} of {len(holder)} in " + (_describe(parent, holder, depth - 1) if parent is not None else "?")
    return f"{type(holder).__module__}.{type(holder).__qualname__}"


def _python_holders(floor=MiB):
    """The CUDA tensors of floor bytes and more that Python still holds, the largest first, with what holds them; and their bytes."""
    import gc
    import inspect
    import torch
    import warnings
    tensors = {}
    with warnings.catch_warnings():  # isinstance on deprecated module attributes warns
        warnings.simplefilter("ignore")
        for obj in gc.get_objects():
            try:
                if isinstance(obj, torch.Tensor) and obj.is_cuda and obj.untyped_storage().nbytes() >= floor:
                    tensors.setdefault(obj.untyped_storage().data_ptr(), obj)
            except Exception:  # a tensor without storage (meta, a subclass)
                pass
    found = sorted(tensors.values(), key=lambda t: -t.untyped_storage().nbytes())
    total, lines = sum(t.untyped_storage().nbytes() for t in found), []
    tensors = None
    while found and len(lines) < 10:  # (no comprehension or slice: their own references would be listed as holders)
        tensor = found.pop(0)
        holders = {}
        for ref in gc.get_referrers(tensor):
            if ref is not found and not inspect.isframe(ref):
                holders[_describe(ref, tensor)] = None
        lines.append(f"{tensor.untyped_storage().nbytes() / MiB:.1f} MiB {tuple(tensor.shape)} {str(tensor.dtype).replace('torch.', '')}: held by "
                     + ("; ".join(holders) or "nothing found (a C++ owner)"))
        tensor = None
    return lines, total


def report(label="", *, vram_report=None):
    """The diagnostics since the last report, as Markdown lines, and the short lines worth printing (flags); the events start again."""
    from . import allocator
    global _since
    now = time.perf_counter()
    lines, flags = [f"# Offload diagnostics{(' - ' + label) if label else ''}", "", f"{now - _since:.1f} s since the previous report (load and generation)."], []
    _since = now
    if allocator.active == "vmm":
        from .allocator import debug
        from .allocator.idle_graphs import describe
        _set_baseline()
        stats = allocator.stats()
        delta = stats["allocated"] - (_baseline or 0)
        lines.append(f"VRAM allocated now {stats['allocated'] / MiB:.1f} MiB, {delta / MiB:+.1f} MiB against the start of the diagnostics "
                     f"(reserved {stats['reserved'] / MiB:.1f} MiB, graph pools {stats['graph_pools'] / MiB:.1f} MiB).")
        idle_graphs = debug.graph_overlap() if vram_report is None else vram_report.get("idle_graphs")
        from . import offload
        loaded = [f"{model_id}{' (parked)' if manager.parked else ''}" for manager in list(offload._managers) if manager.models is not None for model_id in manager.active_models_ids]
        if loaded:  # a model kept loaded for the next task (no_model_swap, parking): its weights and graphs count, not a leak
            lines.append(f"Models still loaded: {', '.join(loaded)}: their weights and graph pools are in these figures.")
        for name, nbytes, buffers, state_bytes in _kept_statics():
            if nbytes:
                lines.append(f"- '{name}': {nbytes / MiB:.1f} MiB of static buffers of its suspended CUDA graphs stay in VRAM: {shapes(buffers)}")
                flags.append(f"'{name}': {nbytes / MiB:.1f} MiB of suspended CUDA graph buffers stay in VRAM ({shapes(buffers, 2)})")
            if state_bytes:
                lines.append(f"- '{name}': {state_bytes / MiB:.1f} MiB of registered graph state kept by contract (register_state)")
        if label.startswith("model_release") and delta > MiB:  # a model released: what still holds VRAM, from Python
            held, total = _python_holders()
            flags.append(f"{delta / MiB:.1f} MiB still allocated after the release" + (f", {total / MiB:.1f} MiB of it in Python tensors: {held[0]}" if held else
                                                                                       ": held by no Python tensor (a library's or kernel's own buffer)"))
            lines += [f"- {delta / MiB:.1f} MiB still allocated after the release; Python tensors on the GPU ({total / MiB:.1f} MiB):"] + [f"  - {line}" for line in held]
        lines.append("")
        if idle_graphs is not None:
            details, alerts = describe(idle_graphs)
            lines += details or ["No qualifying eager overlap at the recorded CUDA graph memory peaks.", ""]
            flags += alerts
    lines += _graph_buffer_report()
    by_model = collections.defaultdict(lambda: collections.defaultdict(list))
    for (model, kind, detail), count in _events.items():
        by_model[model][kind].append((count, detail))
    for model, kinds in sorted(by_model.items()):
        lines.append(f"## {model}")
        for kind, details in sorted(kinds.items()):
            total = sum(count for count, _ in details)
            details.sort(key=lambda item: -item[0])
            lines.append(f"- {kind}: {total}")
            lines += [f"  - {count}x {detail}" for count, detail in details[:8] if detail]
            # a capture for new argument shapes is a new setting (a second stage, a CFG branch of another length); weights that moved, an
            # evicted key or a held buffer are faults
            faults = [(count, detail) for count, detail in details if kind != "relocated" and (kind != "capture" or any(word in detail for word in ("weights", "same key", "overwrite")))]
            if faults:
                top = next((detail for _, detail in faults if detail), "")
                flags.append(f"'{model}' {kind}: {sum(count for count, _ in faults)}" + (f" (e.g. {top[:160]})" if top else ""))
        lines.append("")
    _events.clear()
    from . import cpu_threads
    more, more_flags = cpu_threads.report()
    return lines + _release_report() + _graph_report() + _executable_report() + more, flags + more_flags


def key_change(new, old_keys, parts):
    """Which parts of a graph key differ from the closest key of the same module (parts: the names of the key's fields)."""
    if not old_keys:
        return "first"
    best = min(old_keys, key=lambda key: sum(a != b for a, b in zip(key, new)) + abs(len(key) - len(new)))
    changed = []
    for name, a, b in zip(parts, best, new):
        if a != b and name.startswith("weights") and isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) == 3:  # (tensor serials, LoRA adapters, their multipliers)
            changed += (["weights (moved or reloaded)"] if a[0] != b[0] else []) + (["LoRA adapters or multipliers"] if a[1:] != b[1:] else [])
        elif a != b:
            changed.append(name)
    changed += ["lifetimes"] if len(best) != len(new) else []
    return "again: " + ", ".join(changed or ["same key (evicted)"])
