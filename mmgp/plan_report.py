# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Verbose plan summaries. Read the planner's decisions without probing pages or timing CUDA work."""
import psutil
import torch
from tqdm import tqdm

from . import allocator, pinned, read_ahead, runtime


def _gib(size):
    return f"{size / 2**30:.2f}"


def machine(manager):
    ram = psutil.virtual_memory()
    mode = read_ahead.direct_mode()
    if mode == "auto":
        mode = "auto_cache" if read_ahead.cache_first() else "auto_direct"
    cap = manager.max_reservable_memory
    limit = f"{_gib(cap)} GiB" if cap > 0 else "uncapped"
    tqdm.write(f"[MMGP Plan] Profile {getattr(manager, 'profile_no', 'custom')} | {torch.cuda.get_device_name()} | "
               f"VRAM {_gib(runtime.vram_capacity())} GiB ({_gib(runtime.free_vram())} available) | "
               f"RAM {_gib(ram.total)} GiB ({_gib(ram.available)} available) | reserved RAM limit {limit} | "
               f"{allocator.active or 'torch'} | reads {mode} ({'cpp' if read_ahead._native_cache else 'mmap'})")


def blocks(manager, model_id, floor, takes=(), uncached=()):
    """One primary destination per block. A backing copy of a preloaded block is not a second block."""
    prefix = model_id + "/"
    kept = manager._kept_blocks(model_id)
    cached = manager.cached_blocks.get(model_id, {})
    uncached = set(uncached)
    places = {}
    for entry, size in manager.blocks_of_modules_sizes.items():
        if not size or not entry.startswith(prefix):
            continue
        if entry[len(prefix):] in kept:
            place = "VRAM"
        elif entry in manager.in_place_views:
            place = "in place"
        elif entry in takes or manager._promised(entry):
            place = "reserved RAM"
        elif entry in cached:
            place = "cache"
        elif entry in uncached:
            place = "reread"
        elif model_id in manager.pinned_models and manager.staged_entries.get(entry) is False:
            place = "reserved RAM"
        else:
            place = "other host"
        count, total = places.get(place, (0, 0))
        places[place] = count + 1, total + size
    key = ("blocks", model_id)
    if not places or manager.plan_reports.get(key) == places:
        return
    manager.plan_reports[key] = places
    window = manager.prefetch_windows.get(model_id, manager.planned_windows.get(model_id, "auto"))
    split = ", ".join(f"{place} {count} ({_gib(size)} GiB)" for place, (count, size) in places.items())
    tqdm.write(f"[MMGP Plan] {model_id} | {sum(n for n, _ in places.values())} blocks | {split} | "
               f"prefetch {window} | RAM floor {_gib(floor)} GiB")


def experts(owner, stream, tokens, policy=None):
    """Summarize the final routes, including changes made while this pass ran. Reread is a target, not physical I/O."""
    manager = owner.manager()
    key = ("experts", owner.model_id)
    number, previous = manager.plan_reports.get(key, (0, None))
    reserved = cache = reread = 0
    for batch in stream.batches:
        if batch.pinned is not None:
            reserved += batch.nbytes
        elif stream.file or (stream.file_banks is not None and batch.bank in stream.file_banks):
            reread += batch.nbytes
        else:
            cache += batch.nbytes
    ring = stream.regions * stream.region_bytes if stream.planned_count else 0
    slots = len(stream.armed)
    state = allocator.stats() if allocator.active == "vmm" else {}
    spill = state.get("spilled", 0) + state.get("driver_spilled", 0)
    current = (tokens, owner.nbytes, reserved, cache, reread, ring, slots, spill, state.get("recoveries"))
    manager.plan_reports[key] = number + 1, current
    # Show the cold and warm passes, then changes in placement or pressure only.
    if number >= 2 and previous == current:
        return
    rate = ""
    if stream.drive_seconds:
        rate += f" | reader {stream.drive_bytes / stream.drive_seconds / 1e9:.2f} GB/s"
    if getattr(stream, "sample_bytes", 0) and owner.ring_timing.sample:
        sample = owner.ring_timing.sample
        rate += f" | {sample.size / 2**20:.1f} MiB batch: H2D {sample.copy_ms:.2f} ms, GPU {sample.compute_ms:.2f} ms"
    if policy is not None and policy.gpu:
        rate += f" | GPU {policy.gpu * 1000:.1f} ms/block"
        if policy.pcie:
            rate += f" | PCIe {policy.pcie / 1e9:.1f} GB/s"
    pressure = ""
    if state:
        pressure = (f" | VMM peak {_gib(state['peak_allocated'])} GiB, spill {spill / 2**20:.0f} MiB, "
                    f"recoveries {state['recoveries']}")
    source = "cache" if stream.file_banks is not None else "host"
    tqdm.write(f"[MMGP Plan] {owner.model_id} | expert pass {number + 1}, {tokens} tokens | "
               f"streamed GiB by plan: reserved RAM {_gib(reserved)}, {source} {_gib(cache)}, reread {_gib(reread)} | "
               f"VRAM at end {len(owner.loaded)}/{len(owner.ranking)} experts ({_gib(owner.nbytes)} GiB)\n"
               f"[MMGP Plan] {owner.model_id} | GPU ring {ring / 2**20:.0f} MiB | host slots {slots} x {stream.region_bytes / 2**20:.0f} MiB | "
               f"reserved RAM now {_gib(pinned.total_bytes)} GiB{rate}{pressure}")
