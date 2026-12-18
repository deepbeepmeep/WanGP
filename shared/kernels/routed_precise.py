# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Launch plan of the GGUF kernels' precise routed expert kernels (llamacpp_gguf_cuda.routed_iq.forward_precise) per GPU and expert shape: the warps per block of
the gate / up kernel and the rows per block of the down kernel (or, negative, its rows per warp: consecutive rows of an expert, with the libraries that offer it). Results do not depend on them; their speed depends on the GPU (its multiprocessors, its caches), so
they are probed once per GPU, expert formats and shape, on a synthetic bank whose experts change at every call (VRAM reads, as in a pass), timed in a CUDA graph of
their own, outside any CUDA graph recording, and saved under ~/.triton/autotune. While a recording runs, the first candidate is this session's (unsaved)."""
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

VERSION = 2  # bumped when the kernels, the candidates or the benchmark change
MAX_PAIRS = 65535  # the precise gate/up launch uses one CUDA grid row per (token, expert slot)
CANDIDATES = ((4, 1), (8, 1), (4, 2), (8, 2), (16, 1))  # (gate / up warps, down rows): RTX 5090, Qwen4: 13.6-14.1 us at one row, (16, 4) 16.2
# (gate / up warps, -down rows per warp) where the library has the multi-row down kernel: RTX 5090, Qwen4 from VRAM: the same at one row, 6-10 % less at 2-4 rows
MANY_CANDIDATES = ((4, -2), (4, -4), (8, -4), (4, -8))
PROBE_ROWS = (1, 3)  # plain decoding and the verification of two drafts
CALLS, EXPERTS = 8, 64  # calls per replay, each routed to other experts of a bank larger than the caches of the probed GPUs
_PATH = Path.home() / ".triton" / "autotune" / "wan2gp_routed_precise.json"
_plans, _saved = {}, None


def _recording():
    from mmgp import cuda_graphs
    return torch.cuda.is_current_stream_capturing() or cuda_graphs.recording() or cuda_graphs.capturing()


def _graph_us(launches):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for launch in launches:
            launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            for launch in launches:
                launch()
        graph.replay()
        best = float("inf")
        for _ in range(4):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            best = min(best, start.elapsed_time(end) * 1000 / len(launches))
        return best
    finally:
        del graph


BLOCKS = {8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 23: (256, 136), 16: (256, 66), 17: (256, 74), 22: (256, 82), 18: (256, 98), 21: (256, 110)}  # ggml types of the precise kernels: values and bytes per block


def row_bytes(type, columns):
    values, size = BLOCKS[type]
    return columns // values * size


def _probe(routed, types, hidden, intermediate, topk, device):
    gate = torch.zeros(EXPERTS, intermediate, row_bytes(types[0], hidden), dtype=torch.uint8, device=device)
    up = torch.zeros_like(gate)
    down = torch.zeros(EXPERTS, hidden, row_bytes(types[2], intermediate), dtype=torch.uint8, device=device)
    pointers = torch.tensor([[gate[e].data_ptr(), up[e].data_ptr(), down[e].data_ptr()] for e in range(EXPERTS)], dtype=torch.int64, device=device)
    generator = torch.Generator(device=device).manual_seed(0)
    candidates = CANDIDATES + (MANY_CANDIDATES if getattr(routed, "supports_down_many", lambda: False)() else ())
    scores = {}
    for rows in PROBE_ROWS:
        calls = []
        for _ in range(CALLS):
            ids = torch.stack([torch.randperm(EXPERTS, device=device, generator=generator)[:topk] for _ in range(rows)]).to(torch.int32)
            calls.append((torch.randn(rows, hidden, device=device, generator=generator).to(torch.bfloat16), ids, torch.full((rows, topk), 1.0 / topk, device=device),
                          torch.empty(rows, hidden, device=device), torch.empty(rows * topk, intermediate, device=device)))
        for warps in candidates:
            scores[warps] = scores.get(warps, 0.0) + _graph_us([lambda c=c, w=warps: routed.forward_precise(c[0], c[1], c[2], pointers, intermediate, types, out=c[3], mid=c[4], warps=w) for c in calls])
    return min(candidates, key=lambda warps: scores[warps])


def warps(types, hidden, intermediate, topk, device):
    """(gate / up warps, down rows) of forward_precise for these formats and shape on `device`: of this session, saved, or probed now."""
    global _saved
    index = torch.cuda.current_device() if device.index is None else device.index
    plan = _plans.get((types, hidden, intermediate, topk, index))
    if plan is not None:
        return plan
    from llamacpp_gguf_cuda import routed_iq
    key = f"{tuple(int(t) for t in types)}|{hidden}|{intermediate}|{topk}|{torch.cuda.get_device_name(index)}"
    if getattr(routed_iq, "supports_down_many", lambda: False)():  # a plan probed with the multi-row down kernel is another library's: GGUF kernels before 1.0.34 refuse it
        key += "|down rows"
    if _saved is None:
        try:
            payload = json.loads(_PATH.read_text(encoding="utf-8"))
            _saved = payload["plans"] if payload.get("version") == VERSION else {}
        except (OSError, ValueError, KeyError):
            _saved = {}
    if key in _saved:
        plan = tuple(_saved[key])
    elif _recording():
        plan = CANDIDATES[0]
    else:
        started = time.time()
        with torch.cuda.device(index):
            plan = _probe(routed_iq, tuple(int(t) for t in types), hidden, intermediate, topk, torch.device("cuda", index))
        _saved[key] = list(plan)
        down = f"{-plan[1]} rows per down warp" if plan[1] < 0 else f"{plan[1]} rows per down block"
        tqdm.write(f"[Kernels] Precise routed experts probed for formats {tuple(int(t) for t in types)}: {plan[0]} warps per gate / up block, {down} ({time.time() - started:.1f} s).")
        try:
            _PATH.parent.mkdir(parents=True, exist_ok=True)
            _PATH.write_text(json.dumps({"version": VERSION, "plans": _saved}, indent=1), encoding="utf-8")
        except OSError as error:
            tqdm.write(f"[Kernels] Could not save the precise routed experts probe {_PATH}: {error}")
    _plans[(types, hidden, intermediate, topk, index)] = plan
    return plan
