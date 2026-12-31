# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Launch configurations of WanGP Triton kernels, tuned once per kernel, tuning identity and GPU.

A call that cannot be tuned (too small to time, during CUDA graph recording or PyTorch compilation) uses the static configuration, the
first candidate, without caching it. The first call that can be tuned times every candidate on scratch work prepared by the caller (never
in place on live tensors), skipping those that need more shared memory than the GPU has, and keeps the winner in a versioned cache file
shared by the sessions, so later sessions compile only it."""
import functools
import json
import threading
from pathlib import Path

import torch


def preload_kernel(kernel, *args, grid=(1,), **kwargs):
    """Resolve a loop-only specialization from dtypes and scalars. Triton's warmup compiles it, binding a grid loads the
    CUDA module. Neither runs the kernel or needs any real input buffers."""
    compiled = kernel.warmup(*args, grid=grid, **kwargs)
    _ = compiled[grid]


@functools.cache
def _device_name(device):
    return torch.cuda.get_device_name(device)


class LaunchTuner:
    def __init__(self, cache_name, version, label, *, graph_timing=False):
        """cache_name: file under ~/.triton/autotune; version: bumped when a kernel, its candidates or the benchmark change."""
        self.path = Path.home() / ".triton" / "autotune" / f"{cache_name}.json"
        self.version, self.label = version, label
        self.graph_timing = graph_timing
        self._tuned = None

    def _cache(self):
        if self._tuned is None:
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
                self._tuned = payload["configs"] if payload.get("version") == self.version else {}
            except (OSError, ValueError, KeyError):
                self._tuned = {}
        return self._tuned

    def config(self, name, identity, device, candidates, prepare_scratch, tunable, *, previous_identity=None):
        """Launch configuration of kernel `name` for `identity` (what changes its best configuration, such as a model width): the cached
        winner, else tuned now when `tunable`. prepare_scratch() returns launch(config) running the kernel on scratch work."""
        key = f"{name}|{identity}|{_device_name(device)}"
        config = self._cache().get(key)
        if config is None and previous_identity is not None:
            config = self._cache().get(f"{name}|{previous_identity}|{_device_name(device)}")
        if config is not None:
            return tuple(config)
        if not tunable or torch.cuda.is_current_stream_capturing() or torch.compiler.is_compiling():
            return candidates[0]
        from triton.runtime.errors import OutOfResources
        timings, compiled = [], []
        launch = prepare_scratch()
        for config in candidates:
            try:
                launch(config)  # compilation: Triton refuses a configuration needing more shared memory than the GPU has (64 KiB on AMD RDNA)
            except OutOfResources as error:
                refused = error
                continue
            if self.graph_timing and torch.version.hip is None:
                compiled.append(config)
                continue
            launch(config)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                launch(config)
            end.record()
            end.synchronize()
            timings.append((start.elapsed_time(end) / 10, config))
        if compiled:
            timings = _graph_timings(launch, compiled, device)
        if not timings:
            raise refused
        best_ms, best = min(timings)
        self._tuned[key] = list(best)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"version": self.version, "configs": self._tuned}, indent=1), encoding="utf-8")
        except OSError as error:
            print(f"[{self.label}] Could not save the Triton tuning cache {self.path}: {error}")
        return best


_timing = threading.local()


def _graph_timings(launch, configs, device):
    """For short kernels, host dispatch gaps can exceed the kernel time.
    Time the compiled candidates in alternating order on the same bounded scratch.
    Capture directly so tuning never clears the allocator or forces a Python GC.
    """
    from mmgp import allocator
    # cuBLAS retains a workspace per stream. Reuse the tuning stream across shapes on this thread.
    stream = getattr(_timing, "stream", None)
    if stream is None or stream.device != device:
        stream = _timing.stream = torch.cuda.Stream(device=device)
        # VMM defers pool release during an outer block warmup. Successive searches on
        # this stream finish and reset their graphs before the next one reuses the pool.
        # PyTorch's allocator requires a fresh handle once the last graph has reset.
        _timing.pool = torch.cuda.graph_pool_handle() if allocator.active == "vmm" else None
    stream.wait_stream(torch.cuda.current_stream(device))
    pool, graphs = _timing.pool or torch.cuda.graph_pool_handle(), []
    repeats = 8
    try:
        with torch.cuda.stream(stream):
            for config in configs:
                graph = torch.cuda.CUDAGraph()
                graphs.append((config, graph))
                graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                try:
                    for _ in range(repeats):
                        launch(config)
                finally:
                    graph.capture_end()
                graph.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            samples = {cfg: [] for cfg in configs}
            for i in range(6):
                for config, graph in (reversed(graphs) if i % 2 else graphs):
                    start.record()
                    graph.replay()
                    end.record()
                    end.synchronize()
                    samples[config].append(start.elapsed_time(end) / repeats)
            return [(min(times), cfg) for cfg, times in samples.items()]
    finally:
        stream.synchronize()
        for _, graph in graphs:
            graph.reset()


from shared.kernels.triton_compilation_log import install_triton_compilation_logger, log_compilation_tuning
install_triton_compilation_logger()
LaunchTuner.config = log_compilation_tuning(LaunchTuner.config)
