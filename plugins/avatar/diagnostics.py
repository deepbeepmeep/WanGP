# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Isolated Avatar component tests and analysis shared with the one-reply trace."""
import math
import time
from statistics import median

import numpy as np

from shared import diagnostics
from shared.diagnostics import probes, ms
from shared.deepy import diagnostics as deepy
from .engine import (AVATAR_RATE, CHUNK_FRAMES, CHUNK_SECONDS, FPS, SPEAKING, avatar_engine, dlss_reason,
                     face_spec, idle_cache_modes, render_mode, render_plan, selected_upscaler, video_kv_cache, voice_weights)
from .store import UPSCALERS

STAGES = {"audio": "Audio features", "speaker": "Speaker and KV", "directions": "Directions",
          "backboneLoad": "Transformer preload", "caption": "Caption", "references": "References",
          "step3": "Pass 1", "step2": "Pass 2", "step1": "Pass 3", "batch": "Batched passes",
          "refinerLoad": "Refiner preload", "refine": "Refinement", "decode": "VAE decode", "referenceFrame": "Reference frame"}


def track(feed, chunks, index):
    if index == feed.batch_start:
        if feed.chunk_timing is None:
            feed.chunk_timing = {"read": time.perf_counter()}
        chunks.append(feed.chunk_timing)
        feed.chunk_timing["size"] = 1
    elif chunks:
        chunks[-1]["size"] += 1


def analyze(run, name, chunks, published, start, explain=True):
    if not published:
        run.finding(name, "No speaking frames were published.")
        return
    times = [ms(p - published[0]) for p in published]
    gaps = [round(b - a, 2) for a, b in zip(times, times[1:])]
    budget = ms(CHUNK_SECONDS)
    worst = max(range(len(times)), key=lambda i: times[i] - i * budget)
    debt = times[worst] - worst * budget
    mean = round(times[-1] / len(gaps), 2) if gaps else None
    first = ms(published[0] - start)
    run.record(name, **{"Chunks": len(times), "First picture ms": first,
                       "Average gap ms": mean, "Median gap ms": round(median(gaps), 2) if gaps else None,
                       "P95 gap ms": sorted(gaps)[math.ceil(.95 * len(gaps))-1] if gaps else None,
                       "Published after first ms": times, "Minimum server buffer ms": round(debt, 1),
                       "Tightest chunk (1-based)": worst + 1, "Due after first ms": worst * budget,
                       "Chunks per GPU turn": [c["size"] for c in chunks]})
    if chunks:
        run.record(name, **{"Before first audio read ms": ms(chunks[0]["read"] - start)})
    for subset, suffix in ((chunks[:1], "First"), (chunks[1:], "Following")):
        totals = {}
        samples = {}
        for c in subset:
            stages = dict(c.get("stages", {}))
            if "acquired" in c:
                stages["Wait for GPU"] = c["acquired"] - c["read"]
            if "pixels" in c and "ready" in c:
                stages["To first pixels"] = c["pixels"] - c["ready"]
            for key, duration in stages.items():
                label = STAGES.get(key, key)
                totals[label] = totals.get(label, 0) + duration
                samples[label] = samples.get(label, 0) + 1
        if totals:
            run.record(name + " · " + suffix + " turns to first output (mean ms when used)",
                       **{k: ms(v / samples[k]) for k, v in totals.items()})
    if explain and gaps:
        pace = "Keeps up on average" if mean <= budget else "Above budget on this sample"
        where = (f"Chunk {worst + 1} of {len(times)} arrived {times[worst]:,.0f} ms after the first and was due at "
                 f"{worst * budget:,.0f} ms. " if debt else "")
        run.finding(name + " · " + pace,
                    f"{mean:,.0f} ms per {budget:.0f} ms of video after the first picture. {where}"
                    f"Minimum server buffer {debt:,.0f} ms.",
                    f"The longest gap was {max(gaps):,.0f} ms. " + ("Frames arrived in batches." if any(c['size'] > 1 for c in chunks)
                    else "Video ran one chunk at a time."))
    return mean


def _voice(run, service, config):
    voice = service.voice
    service._keep_voice()
    run.progress("Loading ZONOS")
    start = time.perf_counter()
    voice.load(warmup=False, weights=voice_weights(config, service.plugin.server_config))
    run.record("ZONOS", **{"Load ms": ms(time.perf_counter() - start)})
    for phase in ("First", "Warm"):
        run.progress("Testing ZONOS · " + phase)
        parts, stamps = [], []
        def emit(audio):
            stamps.append(time.perf_counter())
            parts.append(audio)
        start = time.perf_counter()
        seconds = voice.speak("The sun is shining. Let's take a walk down to the river and see the boats.", "warm", emit, cancelled=run.stop.is_set)
        elapsed = time.perf_counter() - start
        run.check()
        if not parts or not seconds:
            raise RuntimeError("No audio returned")
        run.record("ZONOS · " + phase, **{"First samples ms": ms(stamps[0]-start), "Audio s": round(seconds, 2),
                                       "Total ms": ms(elapsed), "Wall / audio": round(elapsed / seconds, 3)})
    if elapsed > seconds:
        run.finding("Voice alone fell behind", f"ZONOS took {elapsed:.2f} s for {seconds:.2f} s of audio without video competing for the GPU.")
    return np.concatenate(parts)


def _video(run, service, config, wave, name, count, joint=True, character="bruno", skip_upscale=False):
    from shared.utils import live_stream
    from models.vidu_s3.avatar_model import REFINER_GRAPH_FRAME_TOKENS
    from models.vidu_s3.captions import build_avatar_caption
    from models.vidu_s3.vidu_s3_model import backbone_preset, model_resolution
    from mmgp import allocator, runtime
    run.progress("Testing Video · " + name)
    face, server = service.face, service.render_config
    portrait = service.store.avatar(character)["portrait"]
    resolution, upscale = render_plan(config, server)
    if skip_upscale:
        upscale = ""
    size = face.size(portrait, resolution, face.model_type)
    # The fitted portrait and Vidu's rounding determine the work, even at the same requested resolution.
    height, width = size
    h, w = model_resolution(width, height, backbone_preset(width, height))
    tokens = (h // 16) * (w // 16)
    scale = 2 if face.model.refiner is not None else 1
    run.record(name, **{"Backbone pixels": f"{w}x{h}", "Backbone tokens per latent frame": tokens,
                        "Decoded pixels before upscaling": f"{scale*w}x{scale*h}"})
    if face.model.refiner is not None:
        run.record(name, **{"Refiner tokens per latent frame": 4 * tokens,
                            "Fits refiner graph size limit": 4 * tokens <= REFINER_GRAPH_FRAME_TOKENS})
    prompt = build_avatar_caption(SPEAKING, seconds=count * CHUNK_SECONDS)
    feed, placeholder = live_stream.create_feed(rate=AVATAR_RATE, channels=2, lead=None)
    chunks, published = [], []
    def on_publish(times):
        if times:
            index = (round(times[-1] * FPS) - 1) // CHUNK_FRAMES
            if index >= len(published):
                published.append(time.perf_counter())
    def listener(index, audio, speech):
        if run.stop.is_set():
            feed.finish()
            return
        if index == 0:
            feed.stream.viewer_paces = True
            feed.stream.on_publish = on_publish
        track(feed, chunks, index)
        if index == count - 1:
            for label, module, key in (("Video", face.model.backbone, "vidu_blocks"), ("Audio", face.model.backbone, "audio_blocks"),
                                       ("Refiner", face.model.refiner, "vidu_blocks")):
                blocks = getattr(module, key, None)
                if blocks is not None:
                    kept = sum(b-a for a, b, resident in runtime.resident_runs(module, blocks) if resident)
                    run.record(name, **{label + " blocks kept at last read": f"{kept}/{len(blocks)}"})
            run.record(name + " · At last read", **probes.memory())
    try:
        feed.listener = listener
        feed.push(np.resize(wave, round(count * CHUNK_SECONDS * AVATAR_RATE)), line=object() if joint else None)
        before = probes.io_counters()
        recoveries = allocator.stats()["recoveries"] if allocator.active == "vmm" else None
        start = time.perf_counter()
        face.generate(portrait, placeholder, prompt, resolution, 42, 1 + count * CHUNK_FRAMES, video_kv_cache(config, server),
                      upscale, idle_kv=idle_cache_modes(config, server), size=size)
        run.check()
        if len(published) != count:
            raise RuntimeError(f"Expected {count} video chunks, got {len(published)}")
        run.record(name, **probes.io_delta(before))
        if recoveries is not None:
            run.record(name, **{"Allocator recoveries during video": allocator.stats()["recoveries"] - recoveries})
        return analyze(run, name, chunks, published, start, name in ("Warm video", "Long video"))
    finally:
        feed.close()


def _test(run, service):
    from models.vidu_s3.captions import build_avatar_caption
    config, server = service.store.config(), service.render_config
    spec = face_spec(config, server)
    run.record("Avatar", Model=spec[0], Profile=spec[2], Rendering=spec[3]["refinement"], Resolution=render_plan(config, server)[0],
               **{"Requested resolution": config["resolution"], "Rendering setting": config["upscaling"], "Deepy engine setting": config["deepy_engine"],
                  "Effective mode": render_mode(config, server).menu_label, "DLSS available": not bool(dlss_reason()),
                  "Upscaler setting": config["upscaler"],
                  "Video KV setting": config["kv_cache"], "Video KV": video_kv_cache(config, server), "Text encoder": spec[1] or "INT8",
                  "Voice": voice_weights(config, service.plugin.server_config), "Upsampling": render_plan(config, server)[1] or "Off"})
    client = service.plugin.deepy
    probes.describe(run)
    with deepy.isolated(client._service):
        deepy.benchmark(run, client._service, avatar_engine(config))
        run.progress("Acquiring GPU for Avatar")
        gpu = ("avatar_diagnostic", "Avatar Diagnostics")
        client.acquire_gpu(*gpu)
        try:
            wave = _voice(run, service, config)
            run.progress("Loading Avatar")
            start = time.perf_counter()
            service.face.load(*spec)
            run.record("Avatar", **{"Model acquisition ms": ms(time.perf_counter()-start)})
            for case, action in (("New direction", "The character nods and smiles gently."), ("Repeat", "The character nods and smiles gently."),
                                 ("Changed direction", "The character leans forward and raises an eyebrow.")):
                run.progress("Testing Text Encoder · " + case)
                caption = build_avatar_caption(action, seconds=4, continuing=True)
                start = time.perf_counter()
                service.face.encode_directions([caption])
                run.record("Directions (ms)", **{case: ms(time.perf_counter()-start)})
            _video(run, service, config, wave, "First video", 8)
            warm = _video(run, service, config, wave, "Warm video", 8)
            run.finding("Starting a new video stream", f"First picture in {run.details['First video']['First picture ms']:,.0f} ms, "
                        f"then {run.details['Warm video']['First picture ms']:,.0f} ms on repeat.",
                        "Includes a new portrait and stream setup each time. Use Diagnose Next Reply for actual input-to-playback latency.")
            if run.full:
                single = _video(run, service, config, wave, "Single reads", 8, joint=False)
                if max(run.details["Warm video"]["Chunks per GPU turn"]) > 1:
                    run.finding("Joint passes", f"Same audio, portrait and seed. Automatic {warm:.0f} ms versus single reads {single:.0f} ms per chunk. "
                                f"Required buffer {run.details['Warm video']['Minimum server buffer ms']:.0f} versus "
                                f"{run.details['Single reads']['Minimum server buffer ms']:.0f} ms.")
                else:
                    run.finding("No joint passes observed", "The automatic run used single reads. The repeat measures normal run-to-run variation.")
                _video(run, service, config, wave, "Long video", 30)
                if render_plan(config, server)[1]:
                    name = UPSCALERS[selected_upscaler(config)]
                    plain = _video(run, service, config, wave, f"Without {name}", 8, skip_upscale=True)
                    run.finding("Upscaling comparison", f"Same generation size. With {name} {warm:.0f} ms per chunk, without {plain:.0f} ms. "
                                "The unscaled output is smaller.")
                _video(run, service, config, wave, "Different portrait", 8, character="gizmo")
        finally:
            try:
                service.face.release()
                service.voice.release()
            finally:
                client.release_gpu(*gpu)
                service.publish({"type": "transformer", "loaded": False})


def begin(session, marks):
    run = diagnostics.begin_turn("Avatar", session.plugin.deepy._service._session)
    if run:
        marks["diagnostic"] = run
        try:
            from shared.deepy.config import get_deepy_runtime_config
            config = get_deepy_runtime_config()
            deepy.settings(run, session.engine.apply(config) if session.engine else config)
            settings = session._settings()
            run.record("Avatar", **{"Deepy engine setting": session.engine_setting})
            run.record("Avatar", **{k: settings[k] for k in ("avatar_model", "refinement", "text_encoder", "voice_weights", "memory_profile",
                                                              "video_quality", "rendering", "made_at", "upscaler", "upsampling", "kv_cache", "idle_kv")})
        except Exception:
            run.finish("error", "Could not read the current settings")


def complete(marks):
    run = marks.get("diagnostic")
    if not run or run.status != "running":
        return
    try:
        deepy.summarize(run, marks["heard"], marks["said"])
        run.record("First speaking picture (ms)", **{key: ms(marks[b] - marks[a]) for key, a, b in (
            ("Hearing", "input", "heard"), ("Deepy", "heard", "said"), ("Preparing direction", "said", "synthesis"),
            ("First audio", "synthesis", "voiced"), ("Input to picture", "input", "first_chunk")) if a in marks and b in marks})
        analyze(run, "Live video", run.chunks, run.publications, marks["voiced"])
        run.finding("Time to first speaking picture", f"{marks['first_chunk'] - marks['input']:.2f} s from input, "
                    f"including {marks['first_chunk'] - marks['voiced']:.2f} s after the first audio samples.")
        run.finish()
    except Exception:
        run.finish("error", "Could not analyze the speaking line")


def install(app, service):
    @app.post("/api/diagnostic-playback")
    def playback(data: dict):
        run = diagnostics.report("Avatar", data.get("id"))
        if run and run.mode == "next" and run.status in ("running", "done"):
            values = {label: ms(data[k]) for k, label in (("displayed", "Input to display"), ("wait", "Actual buffer"),
                      ("delivery", "Last frame delivery (approx.)"), ("held", "Last frame arrival to display"), ("tightest", "Tightest margin"))
                      if isinstance(data.get(k), (float, int)) and -3600 < data[k] < 3600}
            if "Tightest margin" in values and "Actual buffer" in values and "Browser playback (ms)" not in run.details:
                margin = values["Tightest margin"]
                run.record("Browser playback (ms)", **values)
                required = max(0, values["Actual buffer"] - margin)
                display = f"Playback began {values['Input to display']/1000:.2f} s after input. " if "Input to display" in values else ""
                run.finding("Playback deadline", display + f"The tightest margin was {margin:,.0f} ms. "
                            f"The same arrival pattern would require at least {required:,.0f} ms of initial buffer.",
                            "A negative margin means at least one frame missed its deadline.")
        return {}

    def validate(mode):
        live = service.session and not service.session.finished.is_set()
        if mode == "next":
            if not live:
                return "Start an Avatar session before measuring a reply."
            return
        if live or service.export and service.export["state"] == "running":
            return "End the Avatar session and finish any export before running isolated tests."
        return deepy.available(service.plugin.deepy._service, mode)

    def test(run):
        with service._lock:
            if validate(run.mode):
                raise RuntimeError("Avatar is busy")
            service.diagnosing = True
        try:
            with service.run_lock:
                _test(run, service)
        finally:
            service.diagnosing = False

    diagnostics.install(app, "Avatar", test, validate)
