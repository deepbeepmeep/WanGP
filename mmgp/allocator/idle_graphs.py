# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Find ordinary allocations beside idle graph scratch in one VMM snapshot at a time."""
import re

MiB = 1 << 20
MIN_MIB = 32  # one default VMM chunk, also the threshold for moving a graph input


def _stage(group, stacks):
    if group["kinds"] != ["chunk range"] or "weights loaded by mmgp" in group["where"]:
        return
    frames = stacks.get(str(group["stack"]), ())
    # The outer pooled() runs the function directly on fallback. A second pooled()
    # frame means the stage already used the main pool, escaping outputs deliberately.
    pooled = 0
    site = custom = None
    for frame in frames:
        path, _, name = frame.rpartition(" in ")
        path = path.rsplit(":", 1)[0].replace("\\", "/")
        if path.endswith("cuda_graphs.py"):
            if name == "pooled":
                pooled += 1
            elif name in ("graphed_forward", "_call", "_capture", "_eager_check", "_replay", "_move", "_resume"):
                return
        if path.endswith("offload.py") and name in ("to_gpu", "_take_slot", "_move_block", "copy_block", "cpu_to_gpu",
                                                   "driver_copy", "gpu_load", "gpu_load_blocks"):
            return
        if "mmgp/expert" in path or "mmgp/allocator/" in path:
            return
        if not site and "site-packages/" not in path and re.search(r"(?:^|/)(?:models|shared/llm_engines)/", path):
            site = frame
        if not custom and path.endswith(".py") and not re.search(r"(?:^|/)(?:mmgp|site-packages|torch)/", path):
            custom = frame
    site = site or custom
    if site and pooled < 2:
        reason = group.get("pooled_reason")
        return site, bool(pooled or reason), reason


def _snapshots(report):
    for kind, phases in (("allocated", report.get("phases", ())), ("reserved", report.get("reserved_peaks", ())),
                         ("OOM", [report["out_of_memory"]] if report.get("out_of_memory") else [])):
        for phase in phases:
            pools = [h for h in phase.get("heaps", ()) if h["kind"] == "graph" and h.get("owner") == phase["name"] and h["reserved"]]
            if pools:
                yield kind, phase, max(pools, key=lambda h: h["unused"])


def candidates(report, min_mib=MIN_MIB):
    """Only whole unused chunks in the same model's main pool. None means no matching main pool at a peak."""
    best = {}
    seen = False
    for kind, phase, pool in _snapshots(report):
        seen = True
        idle = min(pool["reserved"], pool["unused"])
        if idle < min_mib * MiB:
            continue
        # A weight prefetch may have set the peak while the eager activation was
        # still alive. Inspect each site independently, even in that case.
        sites = {}
        for group in phase["groups"]:
            size = group.get("released_ordinary_bytes", 0)
            stage = _stage(group, report["stacks"]) if size else None
            if stage:
                total, module = sites.get(stage, (0, group["module"]))
                sites[stage] = total + size, module
        for (site, fallback, reason), (ordinary, module) in sites.items():
            overlap = min(idle, ordinary)
            key = phase["name"], site, fallback, reason
            if overlap < min_mib * MiB or overlap <= best.get(key, {}).get("overlap_bytes", 0):
                continue
            best[key] = dict(model=phase["name"], peak=kind, module=module, site=site, pooled_fallback=fallback,
                             pool=[pool["pool_first"], pool["pool_second"]], idle_bytes=idle,
                             ordinary_bytes=ordinary, overlap_bytes=overlap)
            if reason:
                best[key]["pooled_reason"] = reason
    if not seen:
        return None
    return sorted(best.values(), key=lambda row: -row["overlap_bytes"])


def describe(rows):
    lines, flags = [], []
    for row in rows or ():
        stage = row["module"] or row["model"]
        action = "inspect pooled() fallback and graph readiness" if row["pooled_fallback"] else "test cuda_graphs.pooled()"
        detail = f"pooled() fallback ({row['pooled_reason']})" if row.get("pooled_reason") else f"Next, {action}"
        flags.append(f"Idle graph memory at {stage} ({row['site']}, {row['peak']} peak). "
                     f"{row['ordinary_bytes'] / MiB:.1f} MiB eager, {row['idle_bytes'] / MiB:.1f} MiB idle, "
                     f"{row['overlap_bytes'] / MiB:.1f} MiB overlap. {detail}.")
    if flags:
        lines = ["## Eager allocations beside idle CUDA graph memory", ""] + ["- " + flag for flag in flags] + [
            "", "Overlap bounds the observed opportunity. Verify the lifetime of each buffer and measure the reserved peak again. "
            "Use cuda_graphs.pooled() inside cuda_graphs.scope() for disposable scratch only. Keep caches and surviving outputs "
            "outside the pool with allocator.normal_allocations(). For inputs to the next block, try writing directly into "
            "cuda_graphs.free_buffer() when available.", ""]
    return lines, flags
