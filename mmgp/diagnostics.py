# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Diagnostics of a model's offload and CUDA graphs (a development tool): what a generation wasted, and what stays in VRAM between
generations, with what it takes to find the cause. On with MMGP_DIAGNOSTICS=1 or enable(); off, each record is one test of `enabled`.

Events, counted per model and cause since the last report:
- wasted load: a block loaded ahead that the model did not run next (the model's order changes between passes: runtime.next_block);
- slot flip: a block of a model with CUDA graphs that took another slot than its own (its graphs are captured once more per slot);
- capture: a graph captured for a module that already had one, with the part of its key that changed (weights moved, a new shape);
- graphs dropped: the graphs of a model that could not be kept when it unloaded, and why (a caller still holding one of their buffers);
- side pool kept: static buffers made after the first captures that stayed in VRAM while the graphs are suspended, and why.
report() adds the VRAM: allocated now against the level when diagnostics started, and the static buffers of suspended graphs still in VRAM,
and the CPU time of PyTorch's CPU thread pool, with what woke it under MMGP_CPU_OPS=1 (cpu_threads)."""
import collections
import os
import time

enabled = os.environ.get("MMGP_DIAGNOSTICS", "0") != "0" or os.environ.get("MMGP_CPU_OPS", "0") != "0"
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
    gc.collect()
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


def report(label=""):
    """The diagnostics since the last report, as Markdown lines, and the short lines worth printing (flags); the events start again."""
    from . import allocator
    global _since
    now = time.perf_counter()
    lines, flags = [f"# Offload diagnostics{(' - ' + label) if label else ''}", "", f"{now - _since:.1f} s since the previous report (load and generation)."], []
    _since = now
    if allocator.active == "vmm":
        _set_baseline()
        stats = allocator.stats()
        delta = stats["allocated"] - (_baseline or 0)
        lines.append(f"VRAM allocated now {stats['allocated'] / MiB:.1f} MiB, {delta / MiB:+.1f} MiB against the start of the diagnostics "
                     f"(reserved {stats['reserved'] / MiB:.1f} MiB, graph pools {stats['graph_pools'] / MiB:.1f} MiB).")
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
            faults = [(count, detail) for count, detail in details if kind != "capture" or any(word in detail for word in ("weights", "same key", "overwrite"))]
            if faults:
                top = next((detail for _, detail in faults if detail), "")
                flags.append(f"'{model}' {kind}: {sum(count for count, _ in faults)}" + (f" (e.g. {top[:160]})" if top else ""))
        lines.append("")
    _events.clear()
    from . import cpu_threads
    more, more_flags = cpu_threads.report()
    return lines + more, flags + more_flags


def key_change(new, old_keys, parts):
    """Which parts of a graph key differ from the closest key of the same module (parts: the names of the key's fields)."""
    if not old_keys:
        return "first"
    best = min(old_keys, key=lambda key: sum(a != b for a, b in zip(key, new)) + abs(len(key) - len(new)))
    changed = []
    for name, a, b in zip(parts, best, new):
        if a != b and name.startswith("weights") and isinstance(a, tuple) and len(a) == 3:  # (tensor serials, LoRA adapters, their multipliers)
            changed += (["weights (moved or reloaded)"] if a[0] != b[0] else []) + (["LoRA adapters or multipliers"] if a[1:] != b[1:] else [])
        elif a != b:
            changed.append(name)
    changed += ["lifetimes"] if len(best) != len(new) else []
    return "again: " + ", ".join(changed or ["same key (evicted)"])
