# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Replay a CUDA Graph crash from one WanGP task. Close WanGP first, then use its Python:

    python scripts/diagnose_cuda_graph.py error_queue.zip
    python scripts/diagnose_cuda_graph.py settings.json --profile 4 --cases baseline trace off

The default test runs through two denoising steps, including the first reuse of recorded
graphs. It preserves the original schedule. Use --steps 0 for the entire generation.
Runs offline. Share report.txt only. The adjacent private logs may contain prompts and paths.
"""
import argparse
import collections
import faulthandler
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

if __package__:
    from . import cuda_graph_probe as probe
else:
    import cuda_graph_probe as probe


CASES = {
    "baseline": {},
    "repeat": {},
    "audit": {},
    "locate": {},
    "weights": {},
    "pin-window": {},
    "fenced": {},
    "pin-gate": {},
    "reference": {},
    "torch-allocator": {},
    "flat-clone": {"MMGP_GRAPH_PATCH": "0"},
    "off": {},
    "trace": {},
    "blocking": {"CUDA_LAUNCH_BLOCKING": "1"},
    "no-early": {"MMGP_GRAPH_EARLY_REPLAY": "0"},
    "no-patch": {"MMGP_GRAPH_PATCH": "0"},
    "no-update": {"MMGP_GRAPH_UPDATE": "0", "MMGP_GRAPH_RELOCATE_UPDATE": "0"},
    "no-relocate": {"MMGP_GRAPH_RELOCATE": "0"},
    "no-loops": {},
    "torch-graph": {"MMGP_GRAPH_DROP": "0"},
    "pin-at-load": {"MMGP_PIN_AT_LOAD": "1"},
    "sdpa": {},
    "triton-int8": {},
    "check": {"MMGP_GRAPH_TEMPLATE_CHECK": "64", "MMGP_GRAPH_RELOCATE_CHECK": "64"},
}
PASSED = ("STEPS OK", "COMPLETED")
SCRIPT = Path(__file__).resolve()
ILLEGAL = re.compile(r"illegal memory access|cudaErrorIllegalAddress|CUDA_ERROR_ILLEGAL_ADDRESS|cudaGraphLaunch failed:.*\b700\b", re.I)


def prepare_task(source, folder, index, profile, *, sdpa=False):
    """Keep the original file and its media untouched, including a queue's remaining tasks."""
    from shared.utils.generation_overrides import parse_overrides, format_overrides

    zipped = source.suffix.lower() == ".zip"
    if zipped:
        with zipfile.ZipFile(source) as archive:
            data = json.loads(archive.read("queue.json"))
    else:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    items = data if isinstance(data, list) else [data]
    if not 1 <= index <= len(items):
        raise ValueError(f"Task {index} is outside the queue ({len(items)} tasks).")
    task = items[index - 1]
    if not isinstance(task, dict) or not isinstance(task.get("params", task), dict):
        raise ValueError("Expected WanGP settings or a queue of tasks.")
    task.pop("workspace_id", None)
    params = task.get("params", task)
    params.pop("workspace_id", None)
    overrides = parse_overrides(params.get("overrides") or "")
    saved = overrides.pop("memory_profile", params.pop("override_profile", -1))
    if profile is None and saved not in (None, "", -1, "-1"):
        profile = float(saved)
    # A per-task override wins over the CLI and would invalidate the graph-off control.
    overrides.pop("compilation", None)
    params.pop("override_compile", None)
    if sdpa:
        params.pop("override_attention", None)
        overrides["attention_mode"] = "sdpa"
    params["overrides"] = format_overrides(overrides)
    if params.get("seed") in (None, "", -1, "-1"):
        params["seed"] = 42
    target = folder / ("task.zip" if zipped else "task.json")
    if zipped:
        with zipfile.ZipFile(source) as archive, zipfile.ZipFile(target, "w") as copy:
            copy.writestr("queue.json", json.dumps([task]))
            for entry in archive.infolist():
                if entry.filename != "queue.json" and not entry.is_dir():
                    with archive.open(entry) as src, copy.open(entry.filename, "w") as dest:
                        shutil.copyfileobj(src, dest)
    else:
        target.write_text(json.dumps([task]), encoding="utf-8")
    return target, params, profile


def trace_blocks(graphs, mark):
    """Fence only outside capture. Keep no tensors or returned objects in the trace."""
    import torch
    from mmgp import offload

    original = graphs.BlockGraphs.call
    counters = collections.Counter()
    paths = {}
    current = None

    def fence(where):
        location = f"{current} {where}" if current else where
        mark("begin", location)
        torch.cuda.synchronize()
        mark("ok", location)

    load = offload.offload._load_pipelined

    def transfer(manager, model_id, entry_name, *args, **kwargs):
        if model_id != "transformer" or graphs._recording_here():
            return load(manager, model_id, entry_name, *args, **kwargs)
        fence(f"before load/prefetch {entry_name}")
        mark("begin", f"load/prefetch {entry_name}")
        result = load(manager, model_id, entry_name, *args, **kwargs)
        fence(f"after load/prefetch {entry_name}")
        return result

    def call(owner, module, forward, args, kwargs):
        nonlocal current
        if current or owner.name != "transformer" or graphs._recording_here():
            return original(owner, module, forward, args, kwargs)
        name = type(module).__name__
        if id(owner) not in paths:
            manager = owner.manager() if getattr(owner, "manager", None) else None
            model = manager.models.get(owner.name) if manager else None
            paths[id(owner)] = {id(child): path for path, child in model.named_modules()} if model is not None else {}
        block = paths[id(owner)].get(id(module), "unregistered")
        counters[name] += 1
        current = f"{name} call={counters[name]} block={block}"
        try:
            fence("before block")
            mark("begin", current + " block body")
            result = original(owner, module, forward, args, kwargs)
            fence("after block")
            return result
        finally:
            current = None

    def wrap(cls, method, label):
        run = getattr(cls, method)

        def fenced(obj, *args, **kwargs):
            if not current or torch.cuda.is_current_stream_capturing():
                return run(obj, *args, **kwargs)
            phase = label
            if method == "_replay":
                phase += " " + type(args[0].graph).__name__ + f" early={obj.early} moved={obj.relocated}"
            if method == "replay":
                phase += " with loop" if getattr(obj, "_looped", False) else ""
            fence("before " + phase)
            mark("begin", current + " " + phase)
            result = run(obj, *args, **kwargs)
            fence("after " + phase)
            return result

        setattr(cls, method, fenced)

    offload.offload._load_pipelined = transfer
    graphs.BlockGraphs.call = call
    wrap(graphs.BlockGraphs, "_capture", "capture")
    wrap(graphs.BlockGraphs, "_replay", "replay")
    wrap(graphs.Graph, "replay", "graph launch")


def worker(case, limit, events, stacks, argv):
    """Install probes after WanGP's allocator and device startup, in this child only."""
    from shared import startup_imports

    event_lock = threading.Lock()

    def mark(key, value):
        with event_lock:
            print(json.dumps([key, value]), file=events, flush=True)

    def install_pin_window(offload):
        # Preserve on-demand pinning AND the ring's Future. Only cut speculative
        # look-ahead after the requested entry. Do this before any model loads.
        original = offload.offload._queue_pins
        counts = collections.Counter()

        def one(manager, entry_name, following=None):
            if entry_name and (entry_name == "transformer" or entry_name.startswith("transformer/")):
                counts["calls"] += 1
                if counts["calls"] in (1, 2, 4, 8, 16, 32):
                    mark("pin_requests", counts["calls"])
                following = ()
            return original(manager, entry_name, following)
        offload.offload._queue_pins = one

    def install(policy):
        original = policy.set_denoising_step
        started = stopped = False

        def step(value, steps=0):
            nonlocal started, stopped
            original(value, steps)
            if value is None or stopped:
                return
            import torch
            from mmgp import cuda_graphs as graphs, graph_loop
            if not started:
                started = True
                # The native watchdog can still run when a driver call holds the GIL.
                faulthandler.dump_traceback_later(int(os.environ["GRAPH_STACK_INTERVAL"]), repeat=True, file=stacks)
                mark("step", [value, steps])
                mark("versions", probe.versions(torch, graphs))
                if case == "trace":
                    trace_blocks(graphs, mark)
                if case in ("no-loops", "flat-clone", "locate", "reference"):
                    graphs.GRAPH_LOOPS = False
                if case in ("weights", "audit", "locate", "flat-clone", "pin-window", "sdpa", "triton-int8",
                            "no-loops", "pin-at-load", "reference", "torch-allocator", "fenced", "pin-gate"):
                    probe.install(case, graphs, mark, Path(events.name).with_suffix(".page"))
                mark("allocator", getattr(sys.modules.get("shared.cuda_memory"), "VRAM_ALLOCATOR", None))
                mark("gpu", f"{torch.cuda.get_device_name()} / sm{''.join(map(str, torch.cuda.get_device_capability()))}")
                offload = sys.modules.get("mmgp.offload")
                local = {name: Path(mod.__file__).resolve() == Path("mmgp", name+".py").resolve()
                         for name, mod in (("cuda_graphs", graphs), ("offload", offload)) if mod}
                mark("runtime", dict(local=local, pin_fix=hasattr(getattr(offload, "offload", None), "_promised"),
                                     pin_at_load=getattr(offload, "PIN_AT_LOAD", None)))
                attention = getattr(offload, "shared_state", {}).get("_attention")
                backend = getattr(sys.modules.get("shared.kernels.int8_backend"), "_backend", None)
                mark("backends", {"attention": attention, "int8": backend})
                mark("flags", {name: getattr(graphs, name, None) for name in
                               ("KEEP_TEMPLATES", "EARLY_REPLAY", "PATCH_BLOCKS", "UPDATE_BLOCKS", "RELOCATE", "GRAPH_LOOPS")})
            else:
                mark("step", [value, steps])
            if value > 0:
                for owner in graphs._managers:
                    if owner.name == "transformer":
                        mark("graphs", dict(recorded=owner.captured, copied=owner.copied, early=owner.early,
                                            relocated=owner.relocated, loops=graph_loop.stats["loops"]))
                if limit and value >= limit:
                    # Preserve the task's sigmas, resolution and all conditioning. Use the normal model abort flag.
                    torch.cuda.synchronize()
                    sys.modules["__main__"].wan_model._interrupt = True
                    stopped = True
                    mark("stopped", value)

        policy.set_denoising_step = step

    if case == "pin-window":
        startup_imports.after_import("mmgp.offload", install_pin_window)
    startup_imports.after_import("shared.kernels.kernel_policy", install)
    sys.argv = ["wgp.py", *argv]
    os.environ["_WANGP_LAUNCH_CHILD"] = "initial"
    try:
        runpy.run_path("wgp.py", run_name="__main__")
    except Exception as exc:
        mark("worker_exception", type(exc).__name__)
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()


def classify(case, code, log, events):
    if events.get("tables", {}).get("differences"):
        return "INPUT TABLE MISMATCH"
    if events.get("weights", {}).get("differences"):
        return "WEIGHT MISMATCH"
    if events.get("binding", {}).get("stale"):
        return "STALE BINDING"
    setters = events.get("setters", {})
    if setters.get("differences") or setters.get("missing"):
        return "PATCH MISMATCH"
    if ILLEGAL.search(log):
        return "ILLEGAL ACCESS"
    if code is None:
        return "TIMEOUT"
    if re.search(r"\[MMGP\] (template|relocation) check .*MISMATCH|CUDA graph check of .* failed", log):
        return "MISMATCH"
    if re.search(r"CUDA out of memory|CUDA error: out of memory|OutOfMemoryError", log, re.I):
        return "OUT OF MEMORY"
    if code and events.get("step") and "[SKIP]" not in log and not events.get("worker_exception"):
        return "WORKER FAILED"
    if "[SKIP]" in log or "[ERROR]" in log or code:
        return "ERROR"
    if not events.get("step") or "Queue completed: 1/1" not in log:
        return "INCOMPLETE"
    if case == "reference" and not events.get("reference"):
        return "NO INDEPENDENT CAPTURE"
    if case == "torch-allocator" and events.get("allocator") != "default":
        return "ALLOCATOR NOT SELECTED"
    if case == "sdpa" and events.get("backends", {}).get("attention") != "sdpa":
        return "SDPA NOT SELECTED"
    if case == "triton-int8" and events.get("backends", {}).get("int8") != "triton":
        return "TRITON NOT SELECTED"
    if case in ("audit", "locate") and not events.get("verified_launch"):
        return "NO AUDITED REPLAY"
    if case == "weights" and not events.get("weights", {}).get("bytes"):
        return "NO WEIGHTS CHECKED"
    if case == "weights" and "tables" not in events:
        return "INPUT CHECK SKIPPED"
    if case == "pin-window" and not events.get("pin_requests"):
        return "NO PIN REQUESTS"
    if case in ("fenced", "pin-gate"):
        if not events.get("registration", {}).get("replays"):
            return "NO PATCHED REPLAY"
        if not events["registration"]["attempts"]:
            return "NO REGISTRATIONS"
    if case == "flat-clone" and events.get("early", {}).get("kind") != "_BlockCopy":
        return "NO EARLY CLONE"
    recorded = events.get("graphs", {}).get("recorded", 0)
    if case == "off":
        if recorded or "CUDA graphs of the blocks of 'transformer' are being captured" in log:
            return "GRAPHS STILL ON"
    elif not recorded:
        return "NO GRAPH OBSERVED"
    elif case in ("no-loops", "flat-clone", "locate") and events["graphs"].get("loops"):
        return "LOOPS STILL ON"
    elif case in ("sdpa", "triton-int8", "pin-window", "no-loops", "pin-at-load", "torch-allocator") and not events["graphs"].get("early"):
        return "NO EARLY REPLAY"
    return "STEPS OK" if "stopped" in events else "COMPLETED"


def blocked_threads(path):
    """Keep only relevant code positions from the final native watchdog snapshot."""
    if not path.exists():
        return []
    dump = path.read_text(encoding="utf-8", errors="replace")
    threads = re.split(r"(?m)^(?:Current thread|Thread) 0x[0-9a-fA-F]+.*$", dump.rsplit("Timeout (", 1)[-1])
    stacks = []
    for thread in threads:
        frames = re.findall(r'File "(?:.*[/\\])?([\w.]+\.py)", line (\d+),? in ([\w<>]+)', thread)
        if not any(f[0] in ("cuda_graphs.py", "graph_relocate.py", "pinned.py", "offload.py",
                            "cuda_graph_probe.py", "diagnose_cuda_graph.py") for f in frames):
            continue
        line = "Watchdog " + " <- ".join(f"{file}:{line} {function}" for file, line, function in frames[:7])
        if line not in stacks:
            stacks.append(line)
    return stacks[:6]


def summarize(case, code, log, events_file):
    events = {}
    trail = collections.deque(maxlen=10)
    fenced = collections.Counter()
    if events_file.exists():
        for line in events_file.read_text(encoding="utf-8").splitlines():
            try:
                key, value = json.loads(line)
            except json.JSONDecodeError:  # process died during a write
                break
            if key in ("begin", "ok"):
                trail.append(f"{key} {value}")
                if key == "ok":
                    for phase in ("load/prefetch", "capture", "graph launch", "replay", "block"):
                        if f"after {phase}" in value:
                            fenced[phase] += 1
                            break
            else:
                events[key] = value
    status = classify(case, code, log, events)
    details = []
    for pattern in (r"Applying MMGP Memory Profile [\d.]+", r"\d+ of its \d+ blocks processed at each step are pinned",
                    r"\d+ of its \d+ blocks to keep in VRAM \(\d+ MB of activations so far\)",
                    r"Reserved RAM planned for 'transformer': \d+ MB", r"WanGP v\d+\.\d+", r"mmgp \d+\.\d+\.\d+",
                    r"CUDA graphs of the blocks of 'transformer' are being captured"):
        match = re.search(pattern, log)
        if match:
            details.append(match[0])
    for key in ("gpu", "versions", "runtime", "step", "backends", "allocator", "graphs", "flags", "early", "memory", "binding",
                "weight_endpoints", "scan", "setters", "reference",
                "pin_requests", "registration", "overlap", "weights", "tables", "verified_launch", "probe_error", "worker_exception"):
        if key in events:
            details.append(f"{key} {events[key]}")
    if status == "PATCH MISMATCH":
        setters = events["setters"]
        rows = [e[0] for e in setters["examples"] if isinstance(e[0], int)] + setters["absent"]
        for i in dict.fromkeys(rows):
            details.append(f"Unexpected binding at node {i} {events['nodes'][i-1][0]}")
    if case == "locate" and events.get("markers") and events.get("setters") and status != "PATCH MISMATCH":
        nodes = events["nodes"]
        message, index = probe.progress(events_file.with_suffix(".page").read_bytes(), nodes)
        details.append(message)
        if status in PASSED and (index is not None or not message.startswith("All ")):
            status = "MARKERS INCOMPLETE"
        if index is not None:
            for i in range(max(0, index-2), min(len(nodes), index+3)):
                symbol, shape, refs = nodes[i]
                details.append(f"node {i+1} {symbol} grid/block/shared={shape} weight references={len(refs)}")
                if i == index:
                    for arg, off, role, delta, align in refs[:12]:
                        _, name, size, before, after = events["roles"][role]
                        details.append(f"arg {arg}+{off} role {role} {name} +{delta}/{size} alignment mod 256 {(before+delta)%256}->{align}")
    if status in ("ERROR", "WORKER FAILED"):
        errors = re.findall(r"probe (?:kernel|type|marker|edge|context|parameter|loop) driver result \d+", log)
        details.extend(errors[:1])
    if case == "trace":
        details.append(f"Successful CUDA synchronizations after each phase {dict(fenced)}")
        if status in PASSED and not fenced["graph launch"]:
            status = "NO LAUNCH TRACED"
    if case == "reference" and events.get("reference"):
        changed = events["reference"]["differences"]
        if changed.keys() & {"dependencies", "function", "launch-or-copy", "parameter-count", "roles"}:
            details.append("Review independent capture differences before assuming these blocks are interchangeable.")
        if changed.keys() & {"untyped", "small-argument"}:
            details.append("Argument byte differences can include scratch addresses and padding.")
    if case == "check":
        matched = log.count("outputs identical to the eager call")
        details.append(f"{matched} comparisons matched" if matched else "No successful eager comparison recorded")
        mismatch = re.search(r"(template|relocation) check .*?(MISMATCH in \d+ of \d+ outputs \(max difference [\w.+-]+\))", log)
        if mismatch:
            details.append(" ".join(mismatch.groups()))
        if not matched and status in PASSED:
            status = "NO COMPARISON"
    if status == "ERROR":
        if "[SKIP]" in log:
            details.append("Task validation failed. See the private log for the missing input or setting.")
        elif "offline" in log.lower() and re.search("missing|not found|cannot download", log, re.I):
            details.append("Check local model and LoRA availability in the private log.")
    if status not in PASSED:
        # Restrict the shareable report to locations and error categories. Log lines include user prompts.
        first = ILLEGAL.search(log)
        before = log[:first.start()] if first else log
        frames = re.findall(r'File "(?:.*[/\\])?([\w.]+\.py)", line (\d+),? in ([\w<>]+)', before)
        details.extend(f"{file}:{line} {function}" for file, line, function in frames[-7:])
        if first and "cudaGraphLaunch" in before[-100:]:
            details.append("First CUDA error observed at cudaGraphLaunch")
        details.extend(trail)
        if code is None:
            details.extend(blocked_threads(events_file.with_suffix(".stacks")))
    return status, details


def run_case(args, case, config, task, profile, folder):
    private = folder / "private"
    private.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=private) as temp:
        path = Path(temp)
        (path / "settings").mkdir()
        (path / "workspaces").mkdir()
        settings = dict(config, compile="disabled" if case == "off" else "cudagraph", save_queue_if_crash=0)
        if profile is not None:
            settings.update(profile=profile, video_profile=profile)
        if case == "triton-int8":
            settings["int8_kernels"] = "triton"
        if case == "torch-allocator":
            settings["vram_allocator"] = "default"
        if case == "sdpa":
            task, _, _ = prepare_task(task, path, 1, profile, sdpa=True)
        (path / "wgp_config.json").write_text(json.dumps(settings), encoding="utf-8")
        log_file, events = private / f"{case}.log", private / f"{case}.jsonl"
        cmd = [sys.executable, "-u", str(SCRIPT), "--worker", case, str(args.steps), str(events),
               "--offline", "--process", str(task), "--config", temp, "--output-dir", str(private / case),
               "--workspaces-dir", str(path / "workspaces"), "--settings", str(path / "settings"), "--verbose", "1"]
        for key in ("max_vram", "max_ram"):
            if (value := getattr(args, key)) is not None:
                cmd.extend(["--" + key.replace("_", "-"), str(value)])
        env = {k: v for k, v in os.environ.items() if not k.startswith("MMGP_GRAPH_") and
               k not in ("CUDA_LAUNCH_BLOCKING", "MMGP_PIN_AT_LOAD", "MMGP_DIAGNOSTICS")}
        env.update(CASES[case], PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                   GRAPH_STACK_INTERVAL=str(max(1, min(30, args.stall // 3))))
        with log_file.open("wb") as stream:
            code = supervise(cmd, env, stream, events, args.timeout, args.stall)
        status, details = summarize(case, code, log_file.read_text(encoding="utf-8", errors="replace"), events)
        return status, [f"exit {code}", *details]


def supervise(cmd, env, stream, events, timeout, stall):
    """A graph fault can stick in synchronization or teardown without an exception."""
    start = last = time.monotonic()
    size = 0
    with subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL) as child:
        try:
            while True:
                try:
                    return child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    now = time.monotonic()
                    current = events.stat().st_size if events.exists() else 0
                    if current != size:
                        last, size = now, current
                    if now - start > timeout or (size and now - last > stall):
                        print("Worker timeout. Keeping the last recorded progress.", flush=True)
                        return None
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def cases_to_run(results):
    yield "baseline"
    if results["baseline"] in ("OUT OF MEMORY", "ERROR", "NO GRAPH OBSERVED"):
        return
    if results["baseline"] in PASSED:
        yield "repeat"
    checks = ("audit", "locate", "weights", "reference")
    if results.get("repeat") in PASSED:
        yield from ("check", *checks)
        if all(value in PASSED for value in results.values()):
            return
    yield "off"
    if results["off"] in ("ERROR", "OUT OF MEMORY"):
        return
    # Each control is independent. A successful no-early run must never suppress
    # the backend tests. Flat-clone still replays the template on the first step.
    for case in (*checks, "no-loops", "flat-clone", "pin-window", "sdpa", "triton-int8",
                 "torch-allocator", "pin-at-load", "no-early"):
        if case not in results:
            yield case
    if results.get("pin-at-load") in PASSED:
        yield from ("fenced", "pin-gate")
    if "check" not in results:
        yield "check"
    if "repeat" not in results:
        yield "repeat"
    if results["audit"] not in PASSED and results["locate"] not in PASSED:
        yield "trace"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", nargs="?", type=Path, default=Path("error_queue.zip"))
    parser.add_argument("--task", dest="index", type=int, default=1, help="1-based task number in a queue (default 1)")
    parser.add_argument("--profile", type=int, choices=(3, 4), help="Override the saved video memory profile in every case")
    parser.add_argument("--steps", type=int, default=2, help="Stop after this many steps (0 runs the full job)")
    parser.add_argument("--cases", choices=CASES, nargs="+", help="Run these cases instead of automatic diagnosis")
    parser.add_argument("--timeout", type=int, default=900, help="Seconds per child process")
    parser.add_argument("--stall", type=int, default=120, help="Seconds without diagnostic events after denoising starts")
    parser.add_argument("--config", type=Path, help="Folder containing wgp_config.json")
    parser.add_argument("--out", type=Path, default=Path("graph_diagnostics"))
    parser.add_argument("--max-vram", type=float)
    parser.add_argument("--max-ram", type=float)
    args = parser.parse_args()
    if args.steps < 0 or args.timeout < 1 or args.stall < 1:
        parser.error("Use nonnegative steps and a positive timeout.")
    if args.cases and len(args.cases) != len(set(args.cases)):
        parser.error("Choose each case only once.")
    if not args.task.is_file():
        parser.error("Supply the saved failing settings JSON or error_queue.zip.")
    source, output = args.task.resolve(), args.out.resolve()
    config_path = (args.config.resolve() if args.config else Path.cwd()) / "wgp_config.json"
    if args.config and not config_path.is_file():
        parser.error("No wgp_config.json in the selected folder.")
    config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.is_file() else {}
    output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=output))
    report = folder / "report.txt"

    def write(line):
        print(line, flush=True)
        with report.open("a", encoding="utf-8") as file:
            print(line, file=file)

    print(f"Share only {report} (private logs may include prompts and paths).")
    write(f"WanGP CUDA Graph diagnostic v2 / {platform.system()} / Python {platform.python_version()}")
    try:
        import psutil
        ram = psutil.virtual_memory()
        write(f"System RAM {ram.total // 2**20} MiB / available at start {ram.available // 2**20} MiB")
    except (ImportError, OSError):
        pass
    for relative in ("wgp.py", "mmgp/offload.py", "mmgp/cuda_graphs.py", "mmgp/graph_relocate.py",
                     "mmgp/allocator/graph_relocate_win_amd64.dll"):
        p = Path(relative)
        if p.is_file():
            contents = p.read_bytes()
            if p.suffix == ".py":
                contents = contents.replace(b"\r\n", b"\n")
            write(f"{relative} SHA256 {hashlib.sha256(contents).hexdigest()[:16]}")
    for package in ("torch", "triton-windows", "triton", "wgpkernels", "sagegp", "sparsegp"):
        try:
            write(f"{package} {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            pass
    try:
        drivers = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                           "--format=csv,noheader"], text=True, timeout=8)
        write("GPU, NVIDIA driver, VRAM")
        write(drivers.strip())
    except (OSError, subprocess.SubprocessError):
        write("nvidia-smi unavailable")
    results = {}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        try:
            task, params, profile = prepare_task(source, Path(temp), args.index, args.profile)
        except (ValueError, KeyError, zipfile.BadZipFile) as exc:
            parser.error(f"Cannot read the WanGP task ({exc}).")
        family = str(params.get("model_type", "")).lower()
        family = next((name for name in ("minimax_h3", "ltx2") if family.startswith(name)), "other")
        write(f"Family {family}")
        write(f"Task {args.index} / profile {profile if profile is not None else config.get('video_profile', 'default')} / "
              f"test steps {args.steps or 'full'} / max VRAM {args.max_vram} / max RAM {args.max_ram}")
        for key in ("resolution", "video_length", "num_inference_steps", "seed"):
            if re.fullmatch(r"[0-9]+(?:x[0-9]+)?", str(params.get(key))):
                write(f"{key} {params[key]}")
        write(f"LoRAs {len(params.get('activated_loras') or [])}")
        for key in ("attention_mode", "int8_kernels", "transformer_quantization", "vram_allocator", "ram_allocator", "perc_reserved_mem_max"):
            if key in config and re.fullmatch(r"[\w.\-]+", str(config[key])):
                write(f"Config {key} {config[key]}")
        for case in args.cases or cases_to_run(results):
            write(f"\nRunning {case} {CASES[case]}")
            start = time.monotonic()
            try:
                status, details = run_case(args, case, config, task, profile, folder)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                status, details = "DIAGNOSTIC ERROR", [type(exc).__name__]
                print(f"Local diagnostic error in {case}: {exc}")
            results[case] = status
            write(f"{case}  {status}  {time.monotonic() - start:.1f}s\n  " + "\n  ".join(details))
    write("\nSummary")
    for case, status in results.items():
        write(f"{case:15s} {status}")
    if "baseline" in results and "repeat" in results and results["baseline"] != results["repeat"]:
        write("Different baseline outcomes. The failure may depend on timing.")
    if results.get("baseline") in ("ILLEGAL ACCESS", "TIMEOUT", "WORKER FAILED"):
        if results.get("off") in PASSED:
            write("The baseline failed with graphs on and passed with graphs off.")
            if results.get("trace") in PASSED:
                write("Adding synchronization hid the failure. Investigate ordering and buffer reuse.")
            if results.get("no-early") in PASSED:
                write("Test first-call template replay and its parameter staging.")
            if results.get("flat-clone") in PASSED and results.get("no-loops") == "ILLEGAL ACCESS":
                write("Flat early replay passed via a clone but failed with direct executable patches.")
            if results.get("pin-window") in PASSED:
                write("Limiting pin look-ahead passed with progressive pinning and early replay.")
            if results.get("no-loops") in PASSED:
                write("Inspect graph loops and patching of their body nodes.")
            if results.get("pin-at-load") in PASSED:
                write("Check overlap of first-use pinning with block transfers.")
            if results.get("fenced") == "ILLEGAL ACCESS" and results.get("pin-gate") in PASSED:
                write("Preventing host registration during synchronized patch and replay changed the outcome.")
            write("A passing variant narrows the search. Several switches also change graph sharing and timing.")
        elif results.get("off") in ("ILLEGAL ACCESS", "TIMEOUT", "WORKER FAILED"):
            write("Both runs failed. Check the first common CUDA operations.")
    elif results.get("baseline") in PASSED:
        write("The first baseline passed for the tested interval.")
    if "ILLEGAL ACCESS" in results.values():
        write("Restart WanGP after an illegal memory access. Unloading models cannot recover that process.")
    print(f"Done. Report: {report}")
    return int(any(status not in PASSED for status in results.values()))


if __name__ == "__main__":
    root = next((p for p in (Path.cwd(), SCRIPT.parent, SCRIPT.parent.parent) if (p / "wgp.py").is_file()), None)
    if root is None:
        sys.exit("Run from the WanGP folder containing wgp.py.")
    os.chdir(root)
    sys.path.insert(0, str(root))
    if sys.argv[1:2] == ["--worker"]:
        path = Path(sys.argv[4])
        with path.open("w", encoding="utf-8") as events, path.with_suffix(".stacks").open("wb") as stacks:
            worker(sys.argv[2], int(sys.argv[3]), events, stacks, sys.argv[5:])
    else:
        sys.exit(main())
