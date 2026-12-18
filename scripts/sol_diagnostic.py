# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Sol / Sol3 attention diagnostic: finds where black (NaN) frames come from on this PC.

Run it with the Python environment of WanGP, from the WanGP folder:

    python scripts/sol_diagnostic.py                   # 1. kernel tests (2 to 5 minutes, no model needed)
    python scripts/sol_diagnostic.py --generate X      # 2. replays a generation (settings .json or saved queue .zip) and
                                                       #    stops on the first NaN to tell which layer produced it

Close WanGP first (the tests need the GPU). Everything goes to the folder sol_diag: send the report_*.txt file it writes.
Options: --quick (fewer kernel tests), --keep-graphs (keep CUDA graphs on in --generate), --no-capture (--generate without
keeping the inputs of the failing call: closest to a normal run, less detail).
"""
import argparse
import gc
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path


def _wangp_root():
    for folder in (Path.cwd(), Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
        if (folder / "wgp.py").is_file() and (folder / "shared").is_dir():
            return folder
    sys.exit("Run this script from the WanGP folder (the one with wgp.py), with WanGP's Python environment.")


ROOT = _wangp_root()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
OUT = ROOT / "sol_diag"
OUT.mkdir(exist_ok=True)
STAMP = os.environ.get("SOL_DIAG_STAMP") or datetime.now().strftime("%Y%m%d_%H%M%S")
_PRIVATE = [(str(ROOT), "<WanGP>"), (str(Path.home()), "~")]


class Report:
    def __init__(self, path):
        self.path, self.findings = path, []
        self.lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []

    def __call__(self, text=""):
        for old, new in _PRIVATE:
            text = text.replace(old, new).replace(old.replace("\\", "/"), new)
        print(text, flush=True)
        self.lines.append(text)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")

    def finding(self, text):
        self.findings.append(text)
        self(f"  >>> {text}")


report = Report(OUT / f"report_{STAMP}.txt")


# ----------------------------------------------------------------------------------------------------------------- environment
def environment():
    import torch
    report(f"Sol diagnostic, {datetime.now():%Y-%m-%d %H:%M}")
    report(f"OS {platform.system()} {platform.release()} ({platform.version()}), Python {platform.python_version()}")
    wgp = (ROOT / "wgp.py").read_text(encoding="utf-8", errors="ignore")
    version = re.search(r'^WanGP_version\s*=\s*"([^"]+)"', wgp, re.M)
    report(f"WanGP {version.group(1) if version else '?'}, torch {torch.__version__} (CUDA {torch.version.cuda}, HIP {torch.version.hip})")
    for name in ("mmgp", "sparsegp", "sagegp", "triton", "wgpkernels"):
        try:
            module = __import__(name)
            report(f"  {name} {getattr(module, '__version__', '?')}")
        except Exception as error:
            report(f"  {name}: not importable ({type(error).__name__}: {error})")
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,pstate,power.limit,clocks.max.sm",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        report(f"nvidia-smi: {smi}")
    except Exception as error:
        report(f"nvidia-smi unavailable ({error})")
    if not torch.cuda.is_available():
        report("No CUDA GPU visible to PyTorch: nothing to test.")
        sys.exit(1)
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    report(f"GPU {props.name}, compute capability {props.major}.{props.minor}, {props.multi_processor_count} SMs, "
           f"{total / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free")
    flags = {k: v for k, v in os.environ.items() if k.startswith(("WGP_", "MMGP_", "CUDA_", "PYTORCH_", "TRITON_")) and not k.startswith("CUDA_PATH")}
    report(f"Environment variables: {flags or 'none of WGP_/MMGP_/CUDA_/PYTORCH_/TRITON_'}")
    config = ROOT / "wgp_config.json"
    if config.is_file():
        try:
            c = json.loads(config.read_text(encoding="utf-8"))
            keys = ("attention_mode", "compile", "profile", "video_profile", "vram_allocator", "ram_allocator", "kernel_precision",
                    "mixed_precision", "transformer_quantization", "int8_kernels", "fp8_kernels", "vae_config", "boost",
                    "sage2_first_step_precise", "smart_memory_pinning", "video_preload_in_VRAM", "perc_reserved_mem_max")
            report("wgp_config.json: " + ", ".join(f"{k}={c[k]!r}" for k in keys if k in c))
        except Exception as error:
            report(f"wgp_config.json unreadable: {error}")
    return device


def sol_modules(device):
    import torch
    from shared import sol_core, sparse_kernels
    native = sparse_kernels.native(device)
    triton = None
    if sparse_kernels.triton_available(device):
        from shared.kernels import sol_mixed_triton as triton
    try:
        from sparsegp import packed_cuda
    except Exception as error:
        packed_cuda = None
        report(f"sparsegp.packed_cuda not importable: {error}")
    with torch.inference_mode():
        report(f"SparseGP native kernels: {'yes' if native is not None else 'no'}, Triton Sol kernels: {'yes' if triton is not None else 'no'}, "
               f"packed CUDA kernels for this GPU: {'yes' if packed_cuda is not None and packed_cuda.supported(device) else 'no'}")
        for tokens in (67_184, 268_736):
            for mode in ("sol", "sol3"):
                s = sol_core.staged_settings(device, 128, torch.bfloat16, tokens, classic=mode == "sol", tau=0.8)
                report(f"  WanGP {mode} at {tokens} tokens uses: {path_name(s, device)}")
    return sol_core, sparse_kernels, native, triton, packed_cuda


def arch_name(device):
    import torch
    return {(8, 9): "sm89", (12, 0): "sm120a", (12, 1): "sm121a"}.get(torch.cuda.get_device_capability(device), "?")


def path_name(s, device):
    if s is None:
        return "unavailable (WanGP falls back to another attention)"
    if s["packed"] is not None:
        return f"packed CUDA kernels ({arch_name(device)} {'fp4' if s['fp4'] else 'int8'}{' + mixed routing' if s['mixed'] else ''})"
    engine = s["engine"]
    if engine is not None:
        return f"{'SparseGP native' if engine.__name__.startswith('sparsegp') else 'Triton'} engine (FP16 tiles{', mixed routing' if s['mixed'] else ''})"
    return "classic Sol kernels (shared.sol_attn)" + (" full" if s.get("full_classic") else "")


# ------------------------------------------------------------------------------------------------------- packed kernel sources
class KernelSource:
    """Switches SparseGP's packed kernels between the precompiled images (cubin) and the driver compiling the shipped PTX."""

    def __init__(self, packed_cuda):
        from sparsegp import native
        from sparsegp.packed_cuda import packed_routing
        self.pc, self.routing, self.native = packed_cuda, packed_routing, native
        self.original, self.cache, self.mode = packed_cuda._kernels, {}, "cubin"
        self.ptx = Path(packed_cuda.__file__).with_name("ptx")
        packed_cuda._kernels = packed_routing._kernels = self.kernels

    def available(self, device):
        return self.ptx.is_dir() and any(self.ptx.glob(f"*_{arch_name(device)}.ptx"))

    def use(self, mode):
        self.mode = mode
        self.routing._kernel.cache_clear()

    def kernels(self, device_index, image, names):
        path = self.ptx / f"{image}.ptx"
        if self.mode == "cubin" or not path.is_file():
            return self.original(device_index, image, names)
        key = (device_index, image, names)
        if key not in self.cache:
            import ctypes
            import torch
            device = torch.device("cuda", device_index)
            module = self.native.load_image(device, path)

            def launcher(name):
                module.function(name)

                def launch(grid, block, args, *, stream, shared_mem=0):
                    values = [ctypes.c_double(v) if isinstance(v, float) else v for v in args]
                    module.launch(name, grid, block, values, device, shared_mem)
                return launch
            self.cache[key] = {name: launcher(name) for name in names}
        return self.cache[key]


# ------------------------------------------------------------------------------------------------------------------- kernel tests
def clustered(tokens, heads, dim, seed, spread=(0.7, 0.7, 1.0)):
    import torch
    g = torch.Generator(device="cuda").manual_seed(seed)
    centres = torch.randn((tokens // 512 + 2, heads, dim), generator=g, device="cuda")
    index = torch.arange(tokens, device="cuda") // 512
    return [(centres[index] * 1.5 + s * torch.randn((tokens, heads, dim), generator=g, device="cuda"))[None].bfloat16() for s in spread]


def cases(tokens, heads, dim, full):
    """(name, q, k, v, prefix, tau, stress): realistic inputs first, then inputs beyond the usual ranges."""
    import torch
    q, k, v = clustered(tokens, heads, dim, tokens % 1000)
    yield "clustered", q, k, v, 0, 0.8, False
    if not full:
        return
    yield "clustered, tau 0 (dense-like routing)", q, k, v, 0, 0.0, False
    yield "clustered, protected prefix 1031 tokens", q, k, v, 1031, 0.8, False
    outlier_q, outlier_k = q.clone(), k.clone()
    outlier_q[..., :4] *= 40
    outlier_k[..., :4] *= 40
    yield "outlier channels (q, k x40 on 4 channels)", outlier_q, outlier_k, v, 0, 0.8, False
    del outlier_q, outlier_k
    yield "large values (q, k x8, v x300)", (q.float() * 8).bfloat16(), (k.float() * 8).bfloat16(), (v.float() * 300).bfloat16(), 0, 0.8, False
    peak = v.clone()
    peak[..., :16], peak[..., 16:32] = 3.0, -3.0
    yield "flat attention (q = 0), V channels at their peak", torch.zeros_like(q), k, peak, 0, 0.8, False
    peak[0, 5, :, :32] = 30.0
    yield "sharp attention (q x8), one peaked token", (q.float() * 8).bfloat16(), k, peak, 0, 0.8, False
    del peak
    zero_k, zero_v = k.clone(), v.clone()
    zero_v[..., :8] = 0
    zero_k[0, 64:192] = 0
    zero_v[0, 64:192] = 0
    zero_k[0, -100:] = 0
    yield "zero channels and zero token blocks in K/V", q, zero_k, zero_v, 0, 0.8, False
    del zero_k, zero_v
    yield "STRESS huge V (|v| up to ~1e5, beyond FP16)", q, k, (v.float() * 2e4).bfloat16(), 0, 0.8, True


def nonfinite(x):
    import torch
    return int((~torch.isfinite(x)).sum())


def sampled_reference(q, k, v, rows, scale):
    import torch
    out = []
    for h in range(q.size(2)):
        weights = torch.softmax(q[0, rows, h].float() @ k[0, :, h].float().T * scale, -1)
        out.append(weights @ v[0, :, h].float())
    return torch.stack(out, 1)


def relative_error(out, reference, rows):
    import torch
    x = out[0, rows].float()
    if not torch.isfinite(x).all():
        return float("nan")
    return float((x - reference).norm() / reference.norm().clamp_min(1e-30))


class Battery:
    def __init__(self, device, modules, source):
        self.device, self.source = device, source
        self.sol_core, self.kernels, self.native, self.triton, self.packed = modules
        self.broken = False
        self.results = []
        self.modes = ("sol", "sol3")

    def settings(self, mode, path, tokens, dim, prefix, tau):
        import torch
        s = self.sol_core.staged_settings(self.device, dim, torch.bfloat16, tokens, prefix=prefix, classic=mode == "sol", tau=tau)
        if s is None or path in ("default", "packed PTX (driver-compiled)"):
            return s
        engine = self.native if path == "SparseGP native engine" else self.triton
        return None if engine is None else dict(s, packed=None, engine=engine, full_classic=False)

    def run(self, mode, path, q, k, v, prefix, tau):
        import torch
        s = self.settings(mode, path, q.size(1), q.size(-1), prefix, tau)
        if s is None:
            return None, 0.0
        if path == "packed PTX (driver-compiled)":
            if s["packed"] is None:
                return None, 0.0
            self.source.use("ptx")
        try:
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = self.sol_core.attention([q, k, v], s)
            torch.cuda.synchronize()
            return out, time.perf_counter() - start
        finally:
            if self.source is not None:
                self.source.use("cubin")

    def paths(self, mode, dim):
        import torch
        s = self.sol_core.staged_settings(self.device, dim, torch.bfloat16, 70_000, classic=mode == "sol", tau=0.8)
        if s is None:
            return []
        result = ["default"]
        if s["packed"] is not None and self.source is not None and self.source.available(self.device):
            result.append("packed PTX (driver-compiled)")
        if self.native is not None and (s["packed"] is not None or s["engine"] is not self.native):
            result.append("SparseGP native engine")
        if self.triton is not None and (s["packed"] is not None or s["engine"] is not self.triton):
            result.append("Triton engine")
        return result

    def case(self, size, name, q, k, v, prefix, tau, stress, repeats):
        import torch
        if self.broken:
            return
        tokens = q.size(1)
        rows = torch.arange(0, tokens, max(1, tokens // 96), device=q.device)[:96]
        scale = q.size(-1) ** -0.5
        reference = sampled_reference(q, k, v, rows, scale)
        for mode in self.modes:
            label = f"[{size}] {mode:4s} {name}"
            paths = self.paths(mode, q.size(-1))
            if not paths:
                report(f"{label}: not available on this GPU")
                continue
            for path in paths:
                try:
                    out, seconds = self.run(mode, path, q, k, v, prefix, tau)
                except Exception as error:
                    report(f"{label} | {path}: ERROR {type(error).__name__}: {str(error)[:300]}")
                    self.results.append(dict(mode=mode, path=path, case=name, size=size, stress=stress, error=str(error)))
                    if "CUDA" in str(error) or "illegal" in str(error).lower():
                        self.broken = True
                        report.finding(f"CUDA error in {mode} {path} ({name}): the remaining kernel tests are skipped")
                        return
                    continue
                if out is None:
                    continue
                bad = nonfinite(out)
                error = relative_error(out, reference, rows)
                heads = sorted({int(h) for h in (~torch.isfinite(out)).any(-1).any(1)[0].nonzero().flatten()}) if bad else []
                text = f"{label} | {path}: nonfinite {bad}{f' (heads {heads[:8]})' if bad else ''}, error vs exact {error:.4f}, {seconds * 1000:.0f} ms"
                differs = 0
                if path == "default" and (repeats or bad):
                    for _ in range(3):
                        again, _ = self.run(mode, path, q, k, v, prefix, tau)
                        differs += not torch.equal(again, out)
                        del again
                    text += f", {differs}/3 repeats differ"
                report(text)
                self.results.append(dict(mode=mode, path=path, case=name, size=size, stress=stress, bad=bad, error=error, differs=differs))
                del out

    def verdict(self):
        report("\n=== Kernel test verdict")
        found = False
        for r in self.results:
            if "error" in r and isinstance(r["error"], str):
                found = True
                report.finding(f"{r['mode']} {r['path']} raised an error on '{r['case']}' [{r['size']}]")
        for r in self.results:
            if isinstance(r.get("error"), str):
                continue
            where = f"{r['mode']} {r['path']} on '{r['case']}' [{r['size']}]"
            others = [o for o in self.results if o is not r and o["mode"] == r["mode"] and o["case"] == r["case"] and o["size"] == r["size"]
                      and isinstance(o.get("error"), float) and not o.get("bad")]
            best = min((o["error"] for o in others if math.isfinite(o["error"])), default=None)
            if r["bad"] and r["stress"] and r["path"] != "default":
                report(f"  note: {where} overflows (FP16 tiles, expected beyond 65504; WanGP does not use this path on this GPU)")
            elif r["bad"]:
                found = True
                kind = "values beyond FP16: this GPU's normal Sol path overflows" if r["stress"] else "REALISTIC inputs"
                report.finding(f"NaN/inf from {where} ({kind})" + (", other paths finite" if others else ""))
            elif r["differs"]:
                found = True
                report.finding(f"{where}: results change between identical runs (race or hardware fault)")
            elif math.isfinite(r["error"]) and best is not None and r["error"] > max(0.3, 3 * best):
                found = True
                report.finding(f"{where}: error {r['error']:.3f} against {best:.3f} for another path (wrong results)")
        return found

    def conclude(self):
        if not self.verdict():
            report("All kernel paths gave finite, consistent results on this GPU. If WanGP still makes black frames with Sol, run:\n"
                   "    python scripts/sol_diagnostic.py --generate <settings .json or queue .zip of a failing generation>")


def kernel_tests(device, modules, full):
    import torch
    source = None
    with torch.inference_mode():
        packed = modules[4] is not None and modules[4].supported(device)
    if packed:
        try:
            source = KernelSource(modules[4])
        except Exception as error:
            report(f"PTX comparison unavailable: {error}")
    battery = Battery(device, modules, source)
    sizes = [("33k x16", 33_000, 16, 128, False, False), ("67k x32", 67_184, 32, 128, full, True),
             ("269k x8", 268_736, 8, 128, full, True), ("audio-like D64 9k x16", 9_000, 16, 64, False, False)]
    report("\n=== Kernel tests (synthetic inputs; 'error vs exact' is the relative error against exact attention on sampled rows)")
    with torch.inference_mode():
        for size, tokens, heads, dim, all_cases, repeats in sizes:
            free = torch.cuda.mem_get_info(device)[0]
            need = tokens * heads * dim * 2 * 14
            if free < need:
                report(f"[{size}] skipped: {free / 2**30:.1f} GiB free, about {need / 2**30:.1f} GiB needed")
                continue
            for name, q, k, v, prefix, tau, stress in cases(tokens, heads, dim, all_cases):
                battery.case(size, name, q, k, v, prefix, tau, stress, repeats and name == "clustered")
                del q, k, v
                gc.collect()
                torch.cuda.empty_cache()
            if battery.broken:
                break
    battery.conclude()


# --------------------------------------------------------------------------------------------------------------- generation trap
class Trap:
    """Checks every Sol attention call (inputs and output) and every module output of a real WanGP generation."""

    def __init__(self, capture):
        self.capture, self.calls, self.bad_calls, self.modules = capture, 0, 0, 0
        self.first_sol = self.first_nan_module = self.first_inf_module = None
        self.pending, self.steps, self.hook, self.stack = {}, {}, None, []
        self.saved = None

    def step(self):
        policy = sys.modules.get("shared.kernels.kernel_policy")
        return getattr(policy, "denoising_step", None)

    @staticmethod
    def capturing():
        import torch
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def patch(self, sol_core):
        trap = self
        quantize_v, quantize_k, staged_attention = sol_core.staged_quantize_v, sol_core.staged_quantize_k_with_v, sol_core.staged_attention

        def staged_quantize_v(v_list, settings, *args, **kwargs):
            if not trap.capturing():
                trap.pending["v"] = v_list[-1] if trap.capture and trap.first_sol is None else None
                trap.pending["v_stats"] = _minmax(v_list[-1])
            return quantize_v(v_list, settings, *args, **kwargs)

        def staged_quantize_k_with_v(k_list, values, settings, *args, **kwargs):
            if not trap.capturing():
                trap.pending["k"] = k_list[-1] if trap.capture and trap.first_sol is None else None
                trap.pending["k_stats"] = _minmax(k_list[-1])
            return quantize_k(k_list, values, settings, *args, **kwargs)

        def staged_attention_trap(out, stages, settings, *args, **kwargs):
            if trap.capturing():
                return staged_attention(out, stages, settings, *args, **kwargs)
            q = stages[0]
            q_stats = _minmax(q)
            keep_q = None
            if trap.capture and trap.first_sol is None and trap.pending.get("k") is not None:
                keep_q = q.clone() if out.data_ptr() == q.data_ptr() else q
            pending, trap.pending = trap.pending, {}
            result = staged_attention(out, stages, settings, *args, **kwargs)
            if trap.calls + 1 == int(os.environ.get("SOL_DIAG_INJECT", 0)):
                result.view(-1)[0] = float("nan")
            trap.inspect(q_stats, pending, result, settings, keep_q)
            return result

        sol_core.staged_quantize_v = staged_quantize_v
        sol_core.staged_quantize_k_with_v = staged_quantize_k_with_v
        sol_core.staged_attention = staged_attention_trap
        self.sol_core = sol_core

    def inspect(self, q_stats, pending, out, settings, keep_q):
        import torch
        self.calls += 1
        stats = [q_stats, pending.get("k_stats"), pending.get("v_stats"), _minmax(out)]
        values = torch.stack([torch.stack(s).float() if s is not None else torch.zeros(2, device=out.device) for s in stats]).cpu()
        finite = [bool(torch.isfinite(v).all()) for v in values]
        magnitude = [float(v.abs().max()) for v in values]
        step = self.step()
        record = self.steps.setdefault(step, [0, 0.0, 0.0, 0.0, 0.0])
        record[0] += 1
        for i in range(4):
            record[i + 1] = max(record[i + 1], magnitude[i]) if math.isfinite(magnitude[i]) else float("inf")
        if all(finite):
            return
        self.bad_calls += 1
        if self.first_sol is not None:
            return
        b, t, h, d = out.shape
        info = dict(call=self.calls, step=step, shape=(b, t, h, d), finite=dict(zip("qkvo", finite)), magnitudes=dict(zip("qkvo", magnitude)),
                    path=path_name(settings, out.device), mixed=settings["mixed"], classic=settings["classic"], fp4=settings["fp4"],
                    protected=(settings["start"], settings["protected"]), tau=settings["tau"], scale=settings["scale"])
        self.first_sol = info
        report(f"\n!!! First non-finite Sol attention: call {info['call']}, denoising step {step}, out shape {info['shape']}, "
               f"finite q/k/v/out {finite}, max |q|,|k|,|v|,|out| {[f'{m:.3g}' for m in magnitude]}, path {info['path']}")
        if all(finite[:3]):
            report.finding("Sol attention turned finite inputs into NaN/inf: the Sol kernels produced the black frames")
            heads = [i for i in range(h) if not torch.isfinite(out[:, :, i]).all()]
            info["heads"] = heads
            report(f"    heads with NaN/inf: {heads[:16]}{' ...' if len(heads) > 16 else ''} of {h}")
            if keep_q is not None and pending.get("k") is not None:
                self.save(keep_q, pending["k"], pending["v"], heads, settings, info)
        else:
            report.finding("Sol attention received NaN/inf inputs: the NaN appeared before the attention (see the module check below)")

    def save(self, q, k, v, heads, settings, info):
        import torch
        ratio = q.size(2) // k.size(2)
        chosen = heads[:4]
        kv = sorted({h // ratio for h in chosen})
        q_heads = [h for h in range(q.size(2)) if h // ratio in kv]
        data = dict(q=q[:, :, q_heads].cpu(), k=k[:, :, kv].cpu(), v=v[:, :, kv].cpu(), info=info,
                    settings={key: settings[key] for key in ("classic", "mixed", "fp4", "start", "protected", "scale", "tau")})
        path = OUT / f"capture_{STAMP}.pt"
        torch.save(data, path)
        self.saved = path
        report(f"    inputs of the failing heads saved to {path} ({path.stat().st_size / 2**20:.0f} MiB): replaying them now")
        try:
            replay(data)
        except Exception as error:
            report(f"    replay failed: {type(error).__name__}: {error}")

    def module_enter(self, module, inputs):
        self.stack.append(module)

    def module_hook(self, module, inputs, output):
        stack = self.stack[:]
        while self.stack and self.stack.pop() is not module:
            pass
        if self.first_nan_module is not None and self.first_inf_module is not None or self.capturing():
            return
        tensor = output if _is_float(output) else output[0] if isinstance(output, (tuple, list)) and output and _is_float(output[0]) else None
        if tensor is None or not tensor.numel() or not tensor.is_cuda:
            return
        self.modules += 1
        if self.modules == int(os.environ.get("SOL_DIAG_INJECT_MODULE", 0)):  # hidden test switch of the module check
            tensor.view(-1)[0] = float("nan")
        low, high = (float(x) for x in _minmax(tensor))
        nan, inf = math.isnan(low) or math.isnan(high), high == float("inf")  # -inf alone is usually an attention mask
        if not nan and not inf:
            return
        inputs_finite = all(not _is_float(x) or not x.numel() or all(math.isfinite(float(m)) for m in _minmax(x)) for x in inputs)
        while stack and stack[-1] is not module:
            stack.pop()
        info = dict(module=_stack_name(stack or [module]), step=self.step(), shape=tuple(tensor.shape), inputs_finite=inputs_finite)
        if nan and self.first_nan_module is None:
            self.first_nan_module = info
            report(f"\n!!! First module output with NaN: {info['module']} at denoising step {info['step']}, shape {info['shape']}, "
                   f"its inputs {'finite' if inputs_finite else 'already non-finite'}")
        elif inf and not nan and self.first_inf_module is None:
            self.first_inf_module = info
            report(f"\n!!! First module output with +inf: {info['module']} at denoising step {info['step']}, its inputs "
                   f"{'finite' if inputs_finite else 'already non-finite'}")

    def summary(self):
        report(f"\n=== Generation check: {self.calls} Sol attention calls checked, {self.bad_calls} with NaN/inf; {self.modules} module outputs checked")
        if self.steps:
            report("  step : calls, max |q|, |k|, |v|, |out| of the Sol attention inputs and outputs")
            for step, (count, *m) in sorted(self.steps.items(), key=lambda item: (item[0] is None, item[0] or 0)):
                report(f"  {str(step):>4} : {count}, " + ", ".join(f"{x:.3g}" for x in m))
        if self.calls == 0:
            report.finding("No Sol attention ran: the generation did not use sol / sol3 (check the attention mode of the settings)")
        for name, info in (("NaN", self.first_nan_module), ("+inf", self.first_inf_module)):
            if info:
                culprit = "this module produced it" if info["inputs_finite"] else "its inputs were already bad"
                report.finding(f"First {name} module output: {info['module']} (step {info['step']}): {culprit}")
        if not self.first_sol and not self.first_nan_module:
            report("  No NaN/inf seen anywhere during this generation.")


def _is_float(x):
    import torch
    return isinstance(x, torch.Tensor) and x.is_floating_point()


def _minmax(x):
    import torch
    return torch.aminmax(x.detach()) if x.numel() else (torch.zeros((), device=x.device), torch.zeros((), device=x.device))


def _stack_name(stack):
    """Dotted name of the innermost running module, from the chain of modules that called it."""
    names = [type(stack[0]).__name__] if stack else []
    for parent, child in zip(stack, stack[1:]):
        names.append(next((k for k, v in getattr(parent, "_modules", {}).items() if v is child), None)
                     or next((k for k, v in parent.named_modules() if v is child), f"<{type(child).__name__}>"))
    return ".".join(names) + (f" ({type(stack[-1]).__name__})" if len(stack) > 1 else "")


def describe_settings(path):
    try:
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                name = next(n for n in archive.namelist() if n.endswith(".json"))
                data = json.loads(archive.read(name).decode("utf-8"))
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
        tasks = data if isinstance(data, list) else [data]
        for task in tasks[:4]:
            task = task.get("params", task) if isinstance(task, dict) else {}
            keys = ("model_type", "resolution", "video_length", "num_inference_steps", "guidance_phases", "sample_solver", "overrides",
                    "attention_sparsity", "sol3_tau", "activated_loras", "loras_multipliers", "image_prompt_type", "seed")
            report("  task: " + ", ".join(f"{k}={task[k]!r}" for k in keys if k in task))
    except Exception as error:
        report(f"  (settings not summarized: {error})")


def unbound_queue(path):
    """A copy of a saved queue without its workspace: WanGP sends a workspace's videos to its gallery only, not to --output-dir.
    The workspace decides where the video is saved, nothing of the generation."""
    def strip(tasks):
        found = isinstance(tasks, list) and any(isinstance(t, dict) and t.pop("workspace_id", None) is not None for t in tasks)
        return tasks, found
    copy = OUT / f"queue_{STAMP}{path.suffix.lower()}"
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as source:
            tasks, found = strip(json.loads(source.read("queue.json").decode("utf-8"))) if "queue.json" in source.namelist() else (None, False)
            if not found:
                return path
            with zipfile.ZipFile(copy, "w", zipfile.ZIP_DEFLATED) as target:
                for item in source.infolist():
                    target.writestr(item, json.dumps(tasks, indent=1) if item.filename == "queue.json" else source.read(item))
    else:
        tasks, found = strip(json.loads(path.read_text(encoding="utf-8")))
        if not found:
            return path
        copy.write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    report(f"  the queue belongs to a workspace: running a copy without it ({copy.name}), so the video is saved in sol_diag")
    return copy


def fixed_kernels(pc, source="cubin"):
    """Serves SparseGP's Sol attention images from the folder sol_fix (corrected kernels to try) where it has them, else the installed ones.
    source: "cubin" (assembled) or "ptx" (compiled by this PC's driver)."""
    from sparsegp import native
    import ctypes
    import torch
    original, loaded = pc._kernels, {}
    folder = ROOT / "sol_fix"

    def kernels(device_index, image, names):
        path = folder / f"{image}.{source}"
        if not path.is_file():
            return original(device_index, image, names)
        key = (device_index, image, names)
        if key not in loaded:
            device = torch.device("cuda", device_index)
            module = native.load_image(device, path)
            report(f"  using the corrected image {path.name}")

            def launcher(name):
                module.function(name)

                def launch(grid, block, args, *, stream, shared_mem=0):
                    module.launch(name, grid, block, [ctypes.c_double(v) if isinstance(v, float) else v for v in args], device, shared_mem)
                return launch
            loaded[key] = {name: launcher(name) for name in names}
        return loaded[key]

    pc._kernels = kernels
    routing = sys.modules.get("sparsegp.packed_cuda.packed_routing")
    if routing is not None:  # it keeps its own reference
        routing._kernels = kernels
        routing._kernel.cache_clear()
    return kernels


def generate(settings_path, keep_graphs, capture, fixed=False):
    import importlib.abc
    import importlib.machinery
    import runpy
    import torch
    settings_path = Path(settings_path).resolve()
    if not settings_path.is_file():
        sys.exit(f"Settings file not found: {settings_path}")
    report(f"\n=== Generation with NaN checks: {settings_path.name}")
    describe_settings(settings_path)
    settings_path = unbound_queue(settings_path)
    trap = Trap(capture)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in patches:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            execute = spec.loader.exec_module

            def exec_module(module):
                execute(module)
                patches[name](module)
            spec.loader.exec_module = exec_module
            return spec

    patches = {"shared.sol_core": trap.patch}
    if fixed:
        report(f"  corrected Sol kernels from {ROOT / 'sol_fix'}: {', '.join(sorted(p.name for p in (ROOT / 'sol_fix').glob('attn_*')))}")
        patches["sparsegp.packed_cuda"] = fixed_kernels
    for name, patch in list(patches.items()):
        if name in sys.modules:
            patch(sys.modules[name])
    if set(patches) - set(sys.modules):
        sys.meta_path.insert(0, Finder())
    torch.nn.modules.module.register_module_forward_pre_hook(trap.module_enter)
    torch.nn.modules.module.register_module_forward_hook(trap.module_hook)
    argv = ["wgp.py", "--process", str(settings_path), "--output-dir", str(OUT / "videos")]
    config = ROOT / "wgp_config.json"
    if not keep_graphs and config.is_file():
        c = json.loads(config.read_text(encoding="utf-8"))
        report(f"  CUDA graphs turned off for this check (compile was {c.get('compile', 'cudagraph')!r}; use --keep-graphs to keep them)")
        c["compile"] = "disabled"
        folder = OUT / "config"
        folder.mkdir(exist_ok=True)
        (folder / "wgp_config.json").write_text(json.dumps(c, indent=1), encoding="utf-8")
        argv += ["--config", str(folder)]
    report(f"  memory: {'inputs of the first failing call are kept to replay them' if capture else 'nothing extra kept (--no-capture)'}")
    sys.argv = argv
    os.environ["_WANGP_LAUNCH_CHILD"] = "initial"  # this process runs WanGP: no restart supervisor relaunching the command line
    start = time.time()
    try:
        runpy.run_path(str(ROOT / "wgp.py"), run_name="__main__")
    except SystemExit:
        pass
    except BaseException:
        report("Generation raised:\n" + traceback.format_exc()[-3000:])
    report(f"  generation finished in {time.time() - start:.0f} s")
    trap.summary()
    check_videos(OUT / "videos", start)


def check_videos(folder, since):
    ffmpeg = next((p for p in (ROOT / "ffmpeg_bins" / "ffmpeg.exe", ROOT / "ffmpeg_bins" / "ffmpeg") if p.is_file()), "ffmpeg")
    for video in sorted(folder.glob("*.mp4")) if folder.is_dir() else []:
        if video.stat().st_mtime < since:
            continue
        try:
            text = subprocess.run([str(ffmpeg), "-hide_banner", "-i", str(video), "-vf", "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
                                   "-f", "null", "-"], capture_output=True, text=True, timeout=600).stdout
            luma = [float(x) for x in re.findall(r"YAVG=([\d.]+)", text)]
            dark = sum(y < 20 for y in luma)  # video range: black is 16
            report(f"  output video: {len(luma)} frames, mean brightness {sum(luma) / max(1, len(luma)):.1f}, black frames {dark}")
            if dark:
                report.finding(f"the output video has {dark} black frames out of {len(luma)}")
        except Exception as error:
            report(f"  output video not measured ({error})")


# ------------------------------------------------------------------------------------------------------------------------ replay
def replay(data):
    """Runs a saved failing call again through every available path, on this GPU."""
    import torch
    device = torch.device("cuda", torch.cuda.current_device())
    from shared import sol_core, sparse_kernels
    native = sparse_kernels.native(device)
    triton = None
    if sparse_kernels.triton_available(device):
        from shared.kernels import sol_mixed_triton as triton
    from sparsegp import packed_cuda
    with torch.inference_mode():
        source = KernelSource(packed_cuda) if packed_cuda.supported(device) else None
    battery = Battery(device, (sol_core, sparse_kernels, native, triton, packed_cuda), source)
    s = data["settings"]
    battery.modes = ("sol" if s["classic"] else "sol3",)
    q, k, v = (data[n].to(device) for n in "qkv")
    if k.size(2) != q.size(2):
        k, v = (x.repeat_interleave(q.size(2) // x.size(2), 2) for x in (k, v))
    prefix = s["protected"] if s["start"] == 0 else 0
    report(f"  replay of {tuple(q.shape)} ({'sol' if s['classic'] else 'sol3'}, tau {s['tau']}, protected {s['protected']} at {s['start']})")
    with torch.inference_mode():
        battery.case("captured call", "captured inputs", q, k, v, prefix, s["tau"], False, True)
    if not battery.verdict():
        report.finding("The failing call gives finite results when replayed on its own: the NaN depends on the state during the generation "
                       "(memory pressure, other programs, GPU stability: clocks, power, temperature), not on these inputs")
    return battery


def dump_stages(data):
    """Saves every stage of SparseGP's packed kernels on a captured call (packing, the five routing kernels, attention), for sol3 and sol,
    so that another GPU can compare them one by one."""
    import torch
    from sparsegp import packed_cuda as pc
    from sparsegp.packed_cuda import packed_routing as pr
    device = torch.device("cuda", torch.cuda.current_device())
    s = data["settings"]
    q, k, v = (data[n].to(device) for n in "qkv")
    cpu = lambda x: x.detach().cpu().clone() if isinstance(x, torch.Tensor) else x

    def rows(x):  # a checksum per block or token row of a single-head tensor: the large tensors are compared through these
        x = x.detach().cpu().contiguous()
        data = x.view(torch.uint8).reshape(x.shape[1], -1).to(torch.int64)
        weights = (torch.arange(data.shape[1], dtype=torch.int64) * 2654435761 + 1) % 2**31
        return {"rows": (data * weights).sum(1), "nonfinite_rows": (~torch.isfinite(x)).reshape(x.shape[1], -1).any(1) if x.is_floating_point() else None}
    stages = {"settings": s, "gpu": torch.cuda.get_device_name(device), "capability": torch.cuda.get_device_capability(device)}

    def select(q, keys, kc, kvar, disp, mean, between, scale, tau, sinks):  # sparsegp 1.2.0 packed_routing.select, keeping each stage
        heads, n, ratio, tokens = q.size(2), kc.size(1), q.size(2) // kc.size(0), q.shape[1]
        keys = pr._aligned(keys)
        qb = pr.pool(q, "query")
        flags = torch.empty((heads, n, n), device=q.device, dtype=torch.int8)
        pr._launch("classify", ((n + 15) // 16, (n + 63) // 64, heads), [qb, kc, kvar, disp, mean, between, kvar.mean(1), disp.mean(1), flags, n, scale, float(tau), *sinks, ratio])
        nt = (tokens + 255) // 256
        partial = torch.empty((heads, n, nt, 3), device=q.device, dtype=torch.float32)
        cut = torch.empty((heads, n), device=q.device, dtype=torch.float32)
        bits = torch.empty_like(flags, dtype=torch.int64)
        grid, args = ((n + 31) // 32, nt, heads), [qb, keys, flags, partial, cut, bits, tokens, n, nt, keys.stride(1), keys.stride(2), scale, ratio]
        pr._launch("moments", grid, args)
        torch.cuda.synchronize()
        stages["sol3"].update(query_pool=cpu(qb), flags=cpu(flags), partial=cpu(partial))
        pr._launch("cut", (heads * n, 1, 1), [partial, cut, nt])
        pr._launch("select", grid, args)
        torch.cuda.synchronize()
        stages["sol3"].update(cut=cpu(cut), bits=cpu(bits))
        return bits

    original = pr.select
    pr.select = select
    try:
        with torch.inference_mode():
            for mixed in (True, False):
                tag = "sol3" if mixed else "sol"
                stages[tag] = {}
                state = pc.allocate(k.shape[1], k.shape[2], device, mixed=mixed)
                pc.pack_values(state, v)
                torch.cuda.synchronize()
                stages[tag]["after_values"] = {key: rows(x) if key == "kv" else cpu(x) for key, x in state.items() if isinstance(x, torch.Tensor)}
                pc.pack_keys(state, k)
                torch.cuda.synchronize()
                stages[tag]["after_keys"] = {key: cpu(x) if key != "kv" else rows(x) | ({"full": cpu(x)} if mixed else {})
                                             for key, x in state.items() if isinstance(x, torch.Tensor) and x is not k}
                prepared = pc.finish(state)  # its records and centroids are the ones above
                stages[tag]["prepared"] = [cpu(x) for x in prepared[2:6]] + ([[cpu(x) for x in prepared[6][1:]]] if mixed else [])
                out = pc.attention(q, prepared, tau=s["tau"], scale=s["scale"])
                torch.cuda.synchronize()
                stages[tag]["out"] = rows(out)
                report(f"  {tag}: {int((~torch.isfinite(out)).sum())} non-finite values in the output")
    finally:
        pr.select = original
    path = OUT / f"stages_{STAMP}.pt"
    torch.save(stages, path)
    report(f"  stages saved to {path} ({path.stat().st_size / 2**20:.0f} MiB): please send this file")


def probe(data, fixed=False):
    """Runs SparseGP's Sol3 (mixed) attention kernel directly on a captured call in many variants (routing, records, compiler
    settings, inputs), to tell which part of it turns these inputs into NaN on this GPU. Everything is reported as text."""
    import ctypes
    import torch
    from sparsegp import native
    from sparsegp import packed_cuda as pc
    from sparsegp.packed_cuda import packed_routing as pr
    device = torch.device("cuda", torch.cuda.current_device())
    index = device.index
    capability = torch.cuda.get_device_capability(device)
    arch = "sm89" if capability == (8, 9) else "sm120a"
    s = data["settings"]
    q, k, v = (data[n].to(device) for n in "qkv")
    tokens, heads = q.shape[1], q.shape[2]
    blocks = (tokens + 63) // 64
    rows = torch.arange(0, tokens, max(1, tokens // 96), device=device)[:96]
    reference = sampled_reference(q, k, v, rows, s["scale"])
    name = "sol_attn_i8_mixed"
    report(f"\n=== Sol3 kernel probe on {torch.cuda.get_device_name(device)} ({arch}), {tokens} tokens, tau {s['tau']}")

    def launcher(module):
        module.function(name)
        def launch(grid, block, args, *, stream, shared_mem=0):
            module.launch(name, grid, block, [ctypes.c_double(x) if isinstance(x, float) else x for x in args], device, shared_mem)
        return launch

    def jit(level):  # the shipped PTX compiled by this PC's driver at an optimization level (CU_JIT_OPTIMIZATION_LEVEL)
        path = Path(pc.__file__).with_name("ptx") / f"attn_i8_mixed_{arch}.ptx"
        module = native.Module.__new__(native.Module)
        module.driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        module.launch_kernel, module.get_function, module.functions = module.driver.cuLaunchKernel, module.driver.cuModuleGetFunction, {}
        module.image, handle = path.read_bytes(), ctypes.c_void_p()
        options, values = (ctypes.c_int * 1)(7), (ctypes.c_void_p * 1)(ctypes.c_void_p(level))
        module.check(module.driver.cuModuleLoadDataEx(ctypes.byref(handle), ctypes.c_char_p(module.image), 1, options, values))
        module.handle = handle
        return launcher(module)

    def run(route, kv, c, mean, var, vscale, launch=None, query=None):
        query = q if query is None else query
        out = torch.empty_like(query)
        launch = launch or pc._kernels(index, f"attn_i8_mixed_{arch}", (name,))[name]
        args = [query, kv, c, mean, var, vscale, out, route, float(s["scale"]), float(s["tau"]), 0, 0, 0, 0, tokens, heads, blocks,
                query.stride(1) * 2, query.stride(2) * 2, out.stride(1) * 2, out.stride(2) * 2]
        per_launch = max(1, min(blocks, pc._MAX_LAUNCH // (64 * tokens * heads)))
        for first in range(0, blocks, per_launch):
            launch((min(per_launch, blocks - first), kv.size(0), heads // kv.size(0)), (128, 1, 1), [*args, first], shared_mem=pc._SHARED[False], stream=torch.cuda.current_stream())
        torch.cuda.synchronize()
        return out

    def with_fixed(call):
        original = pc._kernels
        fixed_kernels(pc)
        try:
            return call()
        finally:
            pc._kernels = original
            routing = sys.modules.get("sparsegp.packed_cuda.packed_routing")
            if routing is not None:
                routing._kernels = original
                routing._kernel.cache_clear()

    def describe(label, out, ref=None):
        bad = ~torch.isfinite(out[0, :, 0])
        total = int(bad.sum())
        if not total:
            report(f"  {label:58s} finite, error vs exact {relative_error(out, reference if ref is None else ref, rows):.4f}")
            return
        hit = bad.any(1)
        per_row = bad.sum(1)[hit]
        blocks_hit = torch.unique(hit.nonzero().flatten() // 64)
        quarters = bad.view(-1, 4, 32).sum((0, 2)).tolist()
        in_block = torch.bincount(hit.nonzero().flatten() % 64, minlength=64)
        warps = in_block.view(4, 16).sum(1).tolist()
        first = hit.nonzero().flatten()[:3].tolist()
        channels = [bad[r].nonzero().flatten().tolist() for r in first[:1]]
        report(f"  {label:58s} NaN/inf {total}: {int(hit.sum())} rows ({int((per_row == 128).sum())} entirely), {len(blocks_hit)} query blocks, "
               f"channel quarters {quarters}, warps {warps}, values per row {int(per_row.min())}-{int(per_row.max())}, "
               f"first rows {first} (channels {channels[0][:6]}...{channels[0][-2:]})")

    with torch.inference_mode():
        prepared = pc.prepare(k, v, mixed=True)
        kv, c, vscale, mean, var, _, routing = prepared
        bits = pr.select(q, *routing, mean, var, s["scale"], s["tau"], (0, 0))
        full, empty = bits == -1, bits == 0
        partial = ~(full | empty)
        report(f"  routing: {int(full.sum())} key blocks attended fully, {int(partial.sum())} partly, {int(empty.sum())} by their centroid only")
        base = (kv, c, mean, var, vscale)
        variants = [("as WanGP runs it (packed attention)", lambda: pc.attention(q, prepared, tau=s["tau"], scale=s["scale"]))]
        variants.append(("same kernel called directly", lambda: run(bits, *base)))
        if bits.shape == (1, 1050, 1050) and bits[0, 776, 642].item() & (2**64 - 1) == 0xa00000800000230:
            other = bits.clone()
            other[0, 776, 642] = 0xa80000800000230
            variants.append(("routing of the RTX 5090 (one bit differs)", lambda: run(other, *base)))
        variants += [
            ("every key block attended fully", lambda: run(torch.full_like(bits, -1), *base)),
            ("no key block attended (centroids only)", lambda: run(torch.zeros_like(bits), *base)),
            ("partly attended blocks made full", lambda: run(torch.where(partial, -1, bits), *base)),
            ("partly attended blocks made centroid-only", lambda: run(torch.where(partial, 0, bits), *base)),
            ("only partly attended blocks (others centroid-only)", lambda: run(torch.where(full, 0, bits), *base)),
        ]
        no_means = c.clone()
        no_means[..., 4096:6144] = 0  # E4M3 block means of the centroid records
        no_values = kv.clone()
        no_values[..., 8448:] = 0  # E4M3 values of the key/value records
        variants += [("centroid means zeroed", lambda: run(bits, kv, no_means, mean, var, vscale)),
                     ("values zeroed in the records", lambda: run(bits, no_values, c, mean, var, vscale))]
        for level in (0, 1, 2, 3, 4):
            variants.append((f"PTX compiled by the driver at -O{level}", lambda level=level: run(bits, *base, launch=jit(level))))
        classic = pc.prepare(k, v)
        variants.append(("classic Sol kernel (no mixed routing)", lambda: pc.attention(q, classic, tau=s["tau"], scale=s["scale"])))
        half = (q.float() * 0.5).bfloat16()
        variants.append(("queries x0.5 (new routing)", lambda: (pc.attention(half, pc.prepare(k, v, mixed=True), tau=s["tau"], scale=s["scale"]), sampled_reference(half, k, v, rows, s["scale"]))))
        g = torch.Generator(device=device).manual_seed(0)
        noise = (torch.randn(v.shape, generator=g, device=device) * v.float().std(1, keepdim=True)).bfloat16()
        variants.append(("random values, same keys and queries", lambda: (pc.attention(q, pc.prepare(k, noise, mixed=True), tau=s["tau"], scale=s["scale"]), sampled_reference(q, k, noise, rows, s["scale"]))))
        if fixed:
            for source in ("cubin", "ptx"):
                if not (ROOT / "sol_fix" / f"attn_i8_mixed_{arch}.{source}").is_file():
                    continue
                label = f"corrected kernel ({source})"
                launch = launcher(native.load_image(device, ROOT / "sol_fix" / f"attn_i8_mixed_{arch}.{source}"))
                variants.append((f"{label}, WanGP's routing", lambda launch=launch: run(bits, *base, launch=launch)))
                variants.append((f"{label}, every block attended fully", lambda launch=launch: run(torch.full_like(bits, -1), *base, launch=launch)))
                variants.append((f"{label}, partly attended blocks made full", lambda launch=launch: run(torch.where(partial, -1, bits), *base, launch=launch)))
                variants.append((f"{label}, partly attended blocks made centroid-only", lambda launch=launch: run(torch.where(partial, 0, bits), *base, launch=launch)))
            variants.append(("corrected classic Sol kernel", lambda: with_fixed(lambda: pc.attention(q, classic, tau=s["tau"], scale=s["scale"]))))
            variants.append(("corrected Sol3 kernel as WanGP runs it", lambda: with_fixed(lambda: pc.attention(q, pc.prepare(k, v, mixed=True), tau=s["tau"], scale=s["scale"]))))
        for label, make in variants:
            try:
                result = make()
                out, ref = result if isinstance(result, tuple) else (result, None)
                describe(label, out, ref)
                del out
            except Exception as error:
                report(f"  {label:58s} ERROR {type(error).__name__}: {str(error)[:200]}")
                if "CUDA" in str(error) or "illegal" in str(error).lower():
                    break
    report("  (send this report: it holds every result)")


# ------------------------------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generate", metavar="SETTINGS", help="settings .json or queue .zip of a generation that gave black frames")
    parser.add_argument("--quick", action="store_true", help="fewer kernel tests")
    parser.add_argument("--skip-kernels", action="store_true", help="only run --generate")
    parser.add_argument("--keep-graphs", action="store_true", help="keep CUDA graphs on during --generate (fewer checks)")
    parser.add_argument("--no-capture", action="store_true", help="do not keep the inputs of the first failing call")
    parser.add_argument("--replay", metavar="CAPTURE", help="replay a capture_*.pt file written by --generate")
    parser.add_argument("--dump", action="store_true", help="with --replay: save every stage of the packed kernels")
    parser.add_argument("--probe", action="store_true", help="with --replay: run the Sol3 kernel in many variants on the captured call")
    parser.add_argument("--fixed", action="store_true", help="use the corrected Sol kernels of the folder sol_fix (with --probe or --generate)")
    parser.add_argument("--phase", choices=("kernels", "generate", "replay"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase:  # one phase per process: the generation must start in a fresh process, as in WanGP
        device = environment() if args.phase != "generate" else None
        if args.phase == "kernels":
            kernel_tests(device, sol_modules(device), not args.quick)
        elif args.phase == "replay":
            import torch
            data = torch.load(args.replay, weights_only=True)  # tensors and plain values only: a capture can come from another PC
            dump_stages(data) if args.dump else probe(data, args.fixed) if args.probe else replay(data)
        else:
            generate(args.generate, args.keep_graphs, not args.no_capture, args.fixed)
        return
    if args.skip_kernels and not args.generate:
        sys.exit("Nothing to do: --skip-kernels needs --generate")
    phases = ["replay"] if args.replay else ([] if args.skip_kernels else ["kernels"]) + (["generate"] if args.generate else [])
    for phase in phases:
        code = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", phase, *sys.argv[1:]],
                              env=dict(os.environ, SOL_DIAG_STAMP=STAMP)).returncode
        report.lines = report.path.read_text(encoding="utf-8").splitlines() if report.path.is_file() else []
        if code:
            report(f"\n(the {phase} phase stopped with exit code {code})")
    findings = [line.split(">>>", 1)[1].strip() for line in report.lines if line.lstrip().startswith(">>>")]
    report("\n=== Summary")
    for line in findings or ["nothing abnormal found"]:
        report(f"  - {line}")
    report(f"\nReport written to {report.path}: please send this file.")

if __name__ == "__main__":
    main()
