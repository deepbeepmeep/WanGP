# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Bounded machine probes. Run transfers only in a benchmark holding WanGP's GPU lock."""
from importlib import metadata
from statistics import median
import time

MiB = 1 << 20


def memory():
    import psutil
    import torch
    from mmgp import allocator, pinned
    data = {"Free RAM MiB": psutil.virtual_memory().available // MiB,
            "Process RAM MiB": psutil.Process().memory_info().rss // MiB, "Locked RAM MiB": pinned.total_bytes // MiB}
    if torch.cuda.is_initialized():
        allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
        free, total = torch.cuda.mem_get_info()
        if allocator.active == "vmm":
            stats = allocator.stats()
            allocated, reserved = stats["allocated"], stats["reserved"]
            data.update({"Graph pools MiB": stats["graph_pools"] // MiB, "Spilled MiB": stats["spilled"] // MiB,
                         "Allocator recoveries (process)": stats["recoveries"]})
        data.update({"Allocated MiB": allocated // MiB, "Reserved MiB": reserved // MiB, "Free VRAM MiB": free // MiB,
                     "Outside allocator MiB": max(0, total - free - reserved) // MiB})
    return data


def disk_reads():
    """System-wide bytes read from storage, including memory-mapped faults, when available."""
    import psutil
    disk = psutil.disk_io_counters()
    return disk.read_bytes if disk else None


def io_counters():
    import psutil
    process = psutil.Process()
    disk = disk_reads()
    return {"System disk reads MiB": disk / MiB if disk is not None else None,
            "Process reads MiB": process.io_counters().read_bytes // MiB,
            "Page faults (all kinds)": getattr(process.memory_info(), "num_page_faults", 0)}


def io_delta(before):
    return {k: round(v - before[k], 2) for k, v in io_counters().items()
            if v is not None and before[k] is not None and v >= before[k] and (v != before[k] or k == "System disk reads MiB")}


def describe(run, snapshot="Before tests"):
    import psutil
    import torch
    from mmgp import allocator, runtime, __version__
    from shared.cuda_memory import VRAM_ALLOCATOR_ERROR
    packages = {"mmgp": __version__}
    for package in ("wgpkernels", "triton-windows", "triton", "gguf"):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    info = {"RAM MiB": psutil.virtual_memory().total // MiB, "Torch": str(torch.__version__), "CUDA build": torch.version.cuda}
    if torch.version.hip is not None:
        info["HIP build"] = torch.version.hip
    elif VRAM_ALLOCATOR_ERROR:
        info["MMGP VRAM allocator error"] = VRAM_ALLOCATOR_ERROR
    if torch.cuda.is_available():
        info.update({"GPU": torch.cuda.get_device_name(), "VRAM MiB": torch.cuda.get_device_properties(0).total_memory // MiB,
                     "Usable capacity MiB": runtime.vram_capacity() // MiB})
    run.record("System", Allocator=allocator.active or "Torch", **info, **packages)
    run.record(snapshot, **memory())


def transfers(run, checkpoint=None):
    import numpy as np
    import torch
    from mmgp import pinned
    run.progress("Measuring RAM and GPU Transfers")
    n = 32 * MiB
    page = torch.empty(n, dtype=torch.uint8, device="cpu")
    page.numpy().fill(21)
    output = np.empty(n, dtype=np.uint8)

    def speed(fn):
        samples = []
        for _ in range(6):
            run.check()
            start = time.perf_counter()
            fn()
            samples.append(time.perf_counter() - start)
        return round(n / median(samples[1:]) / 1e9, 2)

    rates = {"RAM copy GB/s": speed(lambda: np.copyto(output, page.numpy()))}
    if checkpoint:
        from pathlib import Path
        if Path(checkpoint).is_file() and Path(checkpoint).stat().st_size >= n:
            with open(checkpoint, "rb", buffering=0) as f:
                # Read twice without flushing the user's file cache. A first read may already be cached.
                for label in ("First read", "Repeat read"):
                    io = disk_reads()
                    f.seek(0)
                    start = time.perf_counter()
                    size = f.readinto(output)
                    rates[label + " GB/s"] = round(size / (time.perf_counter() - start) / 1e9, 2)
                    after = disk_reads()
                    if io is not None and after is not None:
                        rates[label + " system disk MiB"] = (after - io) // MiB
    if "First read GB/s" not in rates:
        run.finding("Checkpoint read skipped", "No suitable local checkpoint file was identified.")
    if torch.cuda.is_available():
        target = torch.empty_like(page, device="cuda")
        stream = torch.cuda.current_stream()

        def upload(tensor):
            target.copy_(tensor, non_blocking=True)
            stream.synchronize()

        rates["Pageable to GPU GB/s"] = speed(lambda: upload(page))
        locked = pinned.empty(n, "diagnostics")
        if locked is not None:
            try:
                locked.numpy().fill(21)
                rates["Pinned to GPU GB/s"] = speed(lambda: upload(locked))
            finally:
                pinned.retire(locked)
                del locked
                pinned.collect()
        else:
            run.finding("Pinned transfer skipped", "No room for a 32 MiB registration in the current RAM budget.")
    run.record("Transfers · 32 MiB", **rates)
    if "Pinned to GPU GB/s" in rates:
        locked, page = rates["Pinned to GPU GB/s"], rates["Pageable to GPU GB/s"]
        if locked and page:
            run.finding("Transfer cost per GiB", f"Pinned {1073.74 / locked:.0f} ms, pageable {1073.74 / page:.0f} ms.",
                        "These are isolated copies. Compute may overlap them during streaming.")
