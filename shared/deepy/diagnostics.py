# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One local, tool-free Deepy workload shared by Soulmancer and the standalone chat."""
from contextlib import contextmanager
from functools import wraps
import time

from shared import diagnostics
from shared.diagnostics import ms, probes


def settings(run, config):
    """Only export inference settings. The complete server configuration can contain credentials and prompts."""
    from . import config as cfg
    from shared.prompt_enhancer.assets import TERNARY_MODELS
    from shared.remote_llm.config import (DEEPY_ENGINE_CHOICES, ENGINE_INKLING2_MINI, ENGINE_QWEN38_27B,
                                          ENGINE_QWEN38_FLASH_NEXT, ENGINE_QWEN4_35B_A3B, is_remote_engine)
    engine, _, weights, context, kv, (method, tokens), edit = cfg.engine_key(config)
    if is_remote_engine(engine):
        run.record("Deepy", Engine="Remote", Provider=engine)
        return engine
    model = next((label.partition(" (")[0] for label, key in DEEPY_ENGINE_CHOICES if key == engine), engine)
    if engine == ENGINE_QWEN38_27B:
        model = TERNARY_MODELS.get(weights, model)
    keep = cfg.deepy_reserved_ram(config)
    options = {
        "KV caches kept": cfg.normalize_deepy_kept_kv_caches(config.get(cfg.DEEPY_KEPT_KV_CACHES_KEY)),
        "Fast context reading": bool(config.get(cfg.DEEPY_FAST_CONTEXT_READING_KEY, False)),
        "Compaction": cfg.normalize_deepy_compaction_type(config.get(cfg.DEEPY_COMPACTION_TYPE_KEY)),
        "Compaction thinking": cfg.normalize_deepy_compaction_thinking(config.get(cfg.DEEPY_COMPACTION_THINKING_KEY)),
        "Repetition penalty": cfg.normalize_deepy_repetition_penalty(config.get(cfg.DEEPY_REPETITION_PENALTY_KEY, cfg.DEEPY_REPETITION_PENALTY_DEFAULT)),
    }
    if engine in (ENGINE_QWEN38_FLASH_NEXT, ENGINE_QWEN4_35B_A3B):
        options["Faster CPU experts"] = bool(config.get(cfg.DEEPY_FAST_CPU_EXPERTS_KEY, False))
        options["Route tail skip"] = bool(config.get(cfg.DEEPY_ROUTE_TAIL_SKIP_KEY, False))
    if engine == ENGINE_QWEN38_27B and edit is not None:
        options["Qwen3.8 uncensored"] = edit
    if engine == ENGINE_QWEN4_35B_A3B:
        options["Qwen4 uncensored"] = bool(config.get(cfg.DEEPY_QWEN4_UNCENSORED_KEY, True))
    if engine == ENGINE_INKLING2_MINI:
        options["Loop contrast"] = bool(config.get(cfg.DEEPY_LOOP_CONTRAST_KEY, False))
    run.record("Deepy", Model=model, Engine=engine, Weights=weights,
               **{"Keep in Reserved RAM": keep, "Context limit": context, "KV cache": kv or "BF16", "Speculation": method,
                  "Draft length": tokens if tokens is not None else "Auto"}, **options)
    return engine


def loaded_settings(run, engine, model, section="Deepy"):
    """Read resolved Auto decisions once per engine, including a separate non-speculative comparison."""
    if "Loaded speculation" in run.details.get(section, {}):
        return
    enabled = bool(getattr(model, "_prompt_enhancer_speculative_decoding", False))
    method = "mtp" if enabled else "disabled"
    if enabled and getattr(model, "_block_draft", False):
        method = getattr(getattr(model, "mtp", None), "method", "block draft")
    values = {"VRAM policy": engine.vram_mode, "Thinking enabled": engine.thinking_enabled,
              "Speculation loaded": enabled, "Loaded speculation": method}
    for label, attr in (("Loaded variant", "_prompt_enhancer_variant"), ("Loaded weights", "_prompt_enhancer_quantization"),
                        ("CUDA graphs enabled", "_prompt_enhancer_enable_cudagraph"), ("Triton enabled", "_prompt_enhancer_allow_vllm_kernels"),
                        ("Dense prefill", "_prompt_enhancer_dense_prefill"), ("Context window", "_prompt_enhancer_min_model_len_hint")):
        if (value := getattr(model, attr, None)) is not None:
            values[label] = value
    if hasattr(model, "_deepy_kv_cache_layout"):
        values["Loaded KV cache"] = model._deepy_kv_cache_layout or "BF16"
    if enabled:
        values["Draft tokens"] = getattr(model, "_prompt_enhancer_speculative_tokens", None)
        values["Draft tokens for sampling"] = getattr(model, "_prompt_enhancer_speculative_sampling_tokens", None)
        values["Long draft tokens"] = getattr(model, "_prompt_enhancer_speculative_long_tokens", 0)
        values["Adaptive draft count"] = bool(getattr(model, "_lm_engine_measured_drafts", False))
    run.record(section, **values)
    if section == "Deepy" and "Model" in run.details[section]:
        row = run.details[section]
        drafts = f" ({row['Draft tokens']} draft tokens)" if row.get("Draft tokens") else ""
        run.finding("Deepy model", f"{row['Model']} · {row.get('Loaded weights', row['Weights'])} · {row['Context limit']:,} tokens · "
                    f"KV {row.get('Loaded KV cache', row['KV cache'])} · speculation {method}{drafts} · keep in Reserved RAM {row['Keep in Reserved RAM']}")


def counts(model):
    llm = getattr(getattr(model, "_prompt_enhancer_vllm_engine", None), "_llm", None)
    stats = getattr(getattr(llm, "model_runner", None), "speculative_stats", {})
    return {key: stats.get(key, 0) for key in ("drafted", "accepted", "target_passes", "emitted_tokens")}


def summarize(run, start, end):
    probes.describe(run, "After reply")
    stages = run.breakdown(start, end)
    run.record("Deepy · exclusive wall time (ms)", **stages)
    phases = {}
    for label, a, b, tokens in run.spans:
        if (label.startswith("Generate ") or label == "Prompt processing") and start <= a <= b <= end:
            count, elapsed = phases.get(label, (0, 0.))
            phases[label] = count + tokens, elapsed + b - a
    tokens, duration = 0, 0.
    for label, (count, elapsed) in phases.items():
        if label.startswith("Generate "):
            tokens += count
            duration += elapsed
        if elapsed:
            run.record("Deepy work by phase", **{label + " tokens": count, label + " tokens/s": round(count / elapsed, 1)})
    if duration:
        run.record("Deepy generation", Tokens=tokens, **{"Tokens/s": round(tokens / duration, 1)})
    inference = sum(v for k, v in stages.items() if k.startswith("Generate ") or k == "Prompt processing")
    wall = ms(end - start)
    if not stages or not wall:
        return
    worst = max(stages, key=stages.get)
    run.record("Deepy generation", **{"Measured interval ms": wall, "Outside measured inference ms": max(0, round(wall - inference, 1))})
    actions = {
        "Wait for GPU": "Compare with an idle queue. This includes the previous GPU owner's release callback.",
        "Load or resume weights": "Compare warm inference with the suspend and resume test.",
        "Restore model and check CUDA graph storage": "This includes MMGP reloading the model. Check the graph storage verdict before suspecting recapture.",
        "Save KV context": "Compare the short and long context tests. Check how much context the current conversation uses.",
        "Suspend weights": "Check the Deepy VRAM policy and the measured handoff cost before the tool starts.",
        "Restore or replay context": "Check the resume path and compare restoring the snapshot with fresh prefill.",
        "Unattributed": "This interval is outside the measured calls. Inspect the event trace before attributing it to a reload.",
        "Tool execution": "The interval includes the tool's work. Compare against the tool-free test.",
    }
    phase = ""
    if worst in phases and phases[worst][1]:
        count, elapsed = phases[worst]
        phase = f"{count:,} tokens at {count / elapsed:,.1f} tokens/s. "
    run.finding("Largest Deepy interval · " + worst, f"{stages[worst]:,.0f} ms of {wall:,.0f} ms. {phase}"
                f"{max(0, wall - inference):,.0f} ms outside prompt processing and generation.", actions.get(worst, ""))
    run.record("Deepy timeline · start / duration (ms, nested)", **{
        f"{i+1}. {label}": f"{ms(a-start)} / {ms(b-a)}" for i, (label, a, b, _) in enumerate(sorted(
            (span for span in run.spans if start <= span[1] and span[2] <= end), key=lambda span: span[1])[:160])})


def observe_turn(fn):
    @wraps(fn)
    def wrapped(controller, state, *args, **kwargs):
        from .engine import get_or_create_assistant_session
        session = get_or_create_assistant_session(state)
        run = diagnostics.begin_turn("Deepy", session) if session.plugin_timings is None else None
        if not run:
            return fn(controller, state, *args, **kwargs)
        try:
            settings(run, controller._server_config())
        except Exception:
            run.finish("error", "Could not read the current settings")
            return fn(controller, state, *args, **kwargs)
        try:
            result = fn(controller, state, *args, **kwargs)
        except BaseException:
            run.finish("error", "Reply interrupted")
            raise
        if run.status == "running":
            try:
                summarize(run, run.started, time.perf_counter())
                run.finish()
            except Exception:
                run.finish("error", "Could not analyze the reply")
        return result
    return wrapped


def available(service, mode):
    from shared.remote_llm.config import is_remote_engine, resolve_role_engine
    controller = service._deps.controller
    if controller.get_deepy_type() != "prime":
        return "Select Deepy Prime to use performance diagnostics."
    if mode == "next":
        if is_remote_engine(resolve_role_engine(controller._server_config(), "deepy")):
            return "Choose a local Deepy engine to trace a reply."
        return None
    if service._plugin_job or not service._plugin_idle():
        return "Finish the current generation or session before running isolated tests."


@contextmanager
def isolated(service):
    # A test uses a fresh AssistantSessionState, never the active chat or its sequence.
    with service._mutation_lock:
        if service._plugin_job or not service._plugin_idle():
            raise RuntimeError("Deepy is busy")
        service._deps.controller.release_vram(service._state)
        yield


def experts(model, when):
    """Share by expert count at this instant. No GPU work, placement or synchronization."""
    from mmgp import runtime
    share = runtime.resident_experts(model)
    return {} if share is None else {"GPU experts % " + when: round(100 * share, 2)}


def live_experts(run, model, when):
    """Keep the first action of a traced turn. Later tools may change placement again."""
    section = "Deepy · First action"
    if run.mode == "next" and "GPU experts % " + when not in run.details.get(section, {}):
        if values := experts(model, when):
            run.record(section, **values)


def _disk_delta(stage, before):
    # Expert placement may wait until the first prefill or decode after acquisition.
    # Report even a zero delta so cached reads can be distinguished from missing counters.
    after = probes.disk_reads()
    if before is None or after is None or after < before:
        return {}
    return {f"{stage} system disk reads MiB": round((after - before) / probes.MiB, 2)}


def _decode(run, runtime, name):
    before = counts(runtime.model)
    report = experts(runtime.model, "before decode")
    first = None

    def emitted(*, token_count, **_):
        nonlocal first
        if first is None and token_count:
            first = time.perf_counter(), token_count
            report.update(experts(runtime.model, "at first output"))

    disk = probes.disk_reads()
    start = time.perf_counter()
    result = runtime.generate_action(phase="statement", seed=42, do_sample=False, temperature=0., top_p=1., top_k=1,
                                     thinking_enabled=False, remaining_action_tokens=96, stop_requested=run.stop.is_set,
                                     stream_callback=emitted, stream_interval_seconds=float("inf"))
    end = time.perf_counter()
    report.update(_disk_delta("Decode", disk))
    elapsed = end - start
    run.check()
    rate = round(result.token_count / elapsed, 1)
    delta = {k: v - before[k] for k, v in counts(runtime.model).items()}
    report.update({"Decode ms": ms(elapsed), "Generated tokens": result.token_count, "Tokens/s": rate})
    report.update(experts(runtime.model, "after decode"))
    if first:
        # A speculative pass can deliver several tokens together. Exclude that whole group from the remaining rate.
        arrived, tokens = first
        report.update({"First output ms": ms(arrived - start), "First output tokens": tokens})
        if result.token_count > tokens and end > arrived:
            report["Remaining tokens/s"] = round((result.token_count - tokens) / (end - arrived), 1)
    if delta["target_passes"] > 0:
        report["Target passes"] = delta["target_passes"]
        report["Tokens/pass"] = round(result.token_count / delta["target_passes"], 2)
    if delta["drafted"] > 0:
        report["Draft tokens"] = delta["drafted"]
        report["Accepted %"] = round(100 * delta["accepted"] / delta["drafted"], 1)
    run.record(name, **report)
    return rate


def _checkpoint(config):
    from shared.prompt_enhancer import qwen35_vl as assets
    variant = assets.get_qwen35_prompt_enhancer_variant(config["enhancer_enabled"])
    folder = assets.locate_qwen35_folder(assets.get_qwen35_assets_dir_name(variant))
    backend = assets.get_qwen35_quantization(config.get("prompt_enhancer_quantization"), variant=variant)
    if folder and backend.startswith("gguf"):
        return assets.get_qwen35_text_gguf_path(folder, variant=variant, backend=backend)


def _workload(run, service, label, full, hardware):
    from .engine import AssistantSessionState
    from .config import get_deepy_runtime_config
    ctrl = service._deps.controller
    scratch = AssistantSessionState()
    engine = ctrl._build_local_engine(service._state, scratch, None, lambda *_: None, "", "", thinking_enabled=False)
    run.session = scratch
    run.progress(label + " · Loading Local Engine")
    def acquire(name):
        before = probes.io_counters()
        start = time.perf_counter()
        rt = engine._acquire_runtime()
        run.record(name, **{"GPU and model acquisition ms": ms(time.perf_counter()-start)}, **probes.io_delta(before),
                   **experts(rt.model, "after acquisition"))
        return rt
    try:
        runtime = acquire(label)
        loaded_settings(run, engine, runtime.model, label)
        def trial(case, repeats):
            name = label + " · " + case
            run.progress(name)
            content = "The museum opens at nine and closes at six. " * repeats
            messages = [{"role": "user", "content": content + "Write a lively 150-word story about a little robot that finds a lost map in this museum."}]
            ids = runtime.chat_format.render_messages(runtime.tokenizer, messages, None, True, False)
            setup = runtime.prefill_setup_seconds
            start = time.perf_counter()
            runtime.prime_context(ids, seed=42)
            elapsed = time.perf_counter() - start
            setup = runtime.prefill_setup_seconds - setup
            run.record(name, **{"Prompt tokens": len(ids), "Prefill including setup ms": ms(elapsed),
                                "Runtime setup ms": ms(setup), "Prefill tokens/s excluding setup": round(len(ids) / (elapsed - setup), 1) if elapsed > setup else None})
            run.check()
            rate = _decode(run, runtime, name)
            return rate, ids
        trial("First pass", 12)
        rate, ids = trial("Warm", 12)
        run.record(label + " · After warm pass", **probes.memory())
        if hardware:
            probes.transfers(run, _checkpoint(get_deepy_runtime_config()))
        first = run.details[label + " · First pass"]
        warm = run.details[label + " · Warm"]
        key = "Prefill including setup ms"
        run.finding(label + " · First versus warm", f"Same {warm['Prompt tokens']}-token prompt. Prefill {first[key]:,.0f} then {warm[key]:,.0f} ms, "
                    f"including runtime setup {first['Runtime setup ms']:,.0f} then {warm['Runtime setup ms']:,.0f} ms. "
                    f"Decode {first['Tokens/s']} then {rate} tokens/s.")
        if full:
            long_rate, long_ids = trial("Long context", min(384, max(32, int(get_deepy_runtime_config().get("deepy_context_tokens") or 32000) // 32)))
            trial("Warm repeat", 12)
            run.finding(label + " · Context length", f"Decode at {len(ids)} tokens ran at {rate} tokens/s, at {len(long_ids)} tokens at {long_rate} tokens/s.")
            ids = long_ids
        def handoff(name, prefix):
            nonlocal runtime
            scratch.rendered_token_ids = list(prefix)
            run.record(name, **experts(runtime.model, "before pause"))
            handoff_start = time.perf_counter()
            engine._pause_runtime(pause_reason="tool")
            pause = ms(time.perf_counter() - handoff_start)
            runtime = None
            runtime = acquire(name)
            start = time.perf_counter()
            mode = engine._restore_or_replay_session()
            end = time.perf_counter()
            run.record(name, **{"Pause ms": pause, "Context recovery ms": ms(end-start), "Recovery path": mode, "Context tokens": len(prefix),
                                "Graph storage check": run.details.get("Deepy context", {}).get("Last graph storage check", "Not needed")},
                       **experts(runtime.model, "after context recovery"))
            return run.breakdown(handoff_start, end)

        run.progress(label + " · Testing Handoff")
        runtime.prime_context(ids, seed=42)
        name = label + " · After tool pause"
        breakdown = handoff(name, ids)
        resumed = _decode(run, runtime, name)
        row = run.details[name]
        major = max(breakdown, key=breakdown.get)
        onset = ""
        if "Remaining tokens/s" in row:
            onset = f" First output after {row['First output ms']:,.0f} ms, then {row['Remaining tokens/s']} tokens/s."
        if "GPU experts % before decode" in row and "GPU experts % at first output" in row:
            onset += (f" GPU experts at decode start and first output {row['GPU experts % before decode']:g}% "
                      f"and {row['GPU experts % at first output']:g}%.")
        run.finding(label + " · GPU handoff", f"Pause {row['Pause ms']:,.0f} ms, acquire {row['GPU and model acquisition ms']:,.0f} ms, "
                    f"context {row['Recovery path']} ({len(ids)} tokens) in {row['Context recovery ms']:,.0f} ms. "
                    f"Largest interval · {major} ({breakdown[major]:,.0f} ms). "
                    f"Warm {long_rate if full else rate} tokens/s, resumed directly into decoding {resumed} tokens/s.{onset}",
                    "Compare the live reply's save, wait and resume intervals with these isolated costs.")
        run.record(label + " · Handoff (ms)", **breakdown)
        if full and len(ids) > 64:
            # A real tool returns new tokens. Keep the final prompt identical to the direct-resume trial.
            prefix, suffix = ids[:-64], ids[-64:]
            cases = []
            for paused, title in ((False, "Warm suffix"), (True, "Resumed suffix")):
                name = label + " · " + title
                run.progress(name)
                runtime.prime_context(prefix, seed=42)
                if paused:
                    handoff(name, prefix)
                run.check()
                before = experts(runtime.model, "before suffix")
                disk = probes.disk_reads()
                start = time.perf_counter()
                runtime.append_suffix(suffix)
                run.record(name, **{"Suffix tokens": len(suffix), "Suffix prefill ms": ms(time.perf_counter()-start)}, **before,
                           **_disk_delta("Suffix", disk))
                _decode(run, runtime, name)
                cases.append(run.details[name])
            warm_suffix, restored = cases
            evidence = (f"Same final prompt, last {len(suffix)} tokens appended as after a tool. "
                        f"Warm vs resumed prefill {warm_suffix['Suffix prefill ms']:,.0f} vs {restored['Suffix prefill ms']:,.0f} ms, "
                        f"decode {warm_suffix['Tokens/s']} vs {restored['Tokens/s']} tokens/s.")
            if "GPU experts % before suffix" in restored and "GPU experts % before decode" in restored:
                evidence += (f" GPU experts before and after the resumed prefill {restored['GPU experts % before suffix']:g}% "
                             f"and {restored['GPU experts % before decode']:g}%.")
            run.finding(label + " · Resume with new input", evidence,
                        "A longer first output can lower the average. Compare the remaining tokens per second in the report.")
        return rate
    finally:
        run.session = None
        if engine._gpu_acquired:
            try:
                ctrl._build_preload_release_callback()()
            finally:
                engine.runtime_hooks.release_gpu()
        elif scratch.release_vram_callback:
            engine.runtime_hooks.clear_gpu_resident()
            scratch.release_vram_callback()


def benchmark(run, service, override=None, label="Deepy", hardware=True):
    from .config import engine_scope, get_deepy_runtime_config, LocalEngine, engine_key
    from shared.remote_llm.config import is_remote_engine
    with engine_scope(override):
        config = get_deepy_runtime_config()
        if is_remote_engine(settings(run, config)):
            run.finding("Deepy skipped", "The configured engine is remote. No prompts were sent.")
            return
        if not service._deps.controller.is_available():
            run.finding("Deepy skipped", "Local Deepy Prime is unavailable. Check the engine settings.")
            return
        engine, _, quantization, context, kv, (method, _), _ = engine_key(config)
        rate = _workload(run, service, label, run.full and hardware, hardware)
    if run.full and hardware and method != "disabled" and run.details[label]["Speculation loaded"]:
        from .config import PRIME_ENHANCER_IDS
        from shared.remote_llm.config import local_enhancer_id
        if local_enhancer_id(engine, fallback=0) in PRIME_ENHANCER_IDS:
            with engine_scope(LocalEngine(engine, quantization, context, "disabled")):
                plain = _workload(run, service, "Without speculation", False, False)
            if plain and rate:
                run.finding("Speculative decoding comparison", f"Same short prompt, warm decode. Configured {rate} tokens/s, "
                            f"disabled {plain} tokens/s ({(rate/plain-1)*100:+.0f}% with current settings).")


def install(app, service):
    def test(run):
        probes.describe(run)
        with isolated(service):
            benchmark(run, service)
    diagnostics.install(app, "Deepy", test, lambda mode: available(service, mode))
