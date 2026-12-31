# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Isolated Soulmancer component tests and analysis shared with the one-reply trace."""
import math
import time
from statistics import median

import numpy as np

from shared import diagnostics
from shared.diagnostics import probes, ms
from shared.deepy import diagnostics as deepy
from .engine import (AVATAR_RATE, CHUNK_FRAMES, CHUNK_SECONDS, FPS, SPEAKING, soulmancer_engine, avatar_model_label, dlss_reason,
                     face_spec, idle_cache_modes, render_mode, render_plan, selected_upscaler, video_kv_cache, voice_weights)
from .face import dlss_intensity
from .store import RENDER_MODES, UPSCALERS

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
        if name == "Live video" or name == ("Long video" if run.full else "Warm video"):
            recommend_video(run, chunks, mean, times)
    return mean


def warn_allocator(run):
    from shared.cuda_memory import TORCH_VRAM_REASON
    system = run.details["System"]
    if system["Allocator"] != "Torch" or "GPU" not in system or not system["CUDA build"] or system.get("HIP build"):
        return
    gpu = system["GPU"].lower()
    if any(vendor in gpu for vendor in ("amd", "radeon", "advanced micro devices")):
        return
    avatar = run.details["Soulmancer"]
    profile = avatar["memory_profile" if run.mode == "next" else "Profile"]
    evidence = "PyTorch is managing VRAM."
    if profile in (1, 3):
        evidence += f" Profile {profile} loses dynamic preload, so Soulmancer can stream weights even with free VRAM."
    if run.details["Deepy"]["Engine"] != "Remote":
        evidence += " Local Deepy may need to rebuild CUDA graphs after suspension."
    if TORCH_VRAM_REASON == "fallback":
        evidence = f'MMGP failed to initialize. {system["MMGP VRAM allocator error"]}\n{evidence}'
        action = "Resolve the allocator error before changing Soulmancer settings."
    elif TORCH_VRAM_REASON == "command line":
        action = "The launch option --vram-allocator default overrides Configuration. Replace it with --vram-allocator vmm_spill."
    else:
        action = ("The saved configuration selected PyTorch. " if TORCH_VRAM_REASON == "configuration" else "")
        action += "Select MMGP Optimized VRAM Allocator with RAM Spilling in Configuration > RAM/VRAM Management."
    run.finding("Warning · MMGP VRAM allocator inactive", evidence,
                action + " Restart WanGP and verify that System shows allocator vmm.", first=True)


def recommend_video(run, chunks, mean, times):
    """Recommend one comparison only for a sustained deficit across GPU turns."""
    budget = ms(CHUNK_SECONDS)
    if mean <= budget or len(chunks) < 3:
        return
    costs, refinement = [], []
    start = 0
    for previous, chunk in zip(chunks, chunks[1:]):
        index = start + previous["size"]
        if index >= len(times):
            break
        costs.append((times[index] - times[start]) / chunk["size"])
        stages = chunk.get("stages", {})
        refinement.append(ms(stages.get("refine", 0) + stages.get("refinerLoad", 0)) / chunk["size"])
        start = index
    if len(costs) < 2 or sum(cost > budget for cost in costs) <= len(costs) // 2:
        return
    avatar = run.details["Soulmancer"]
    mode = next(m for m in RENDER_MODES.values() if m.menu_label == avatar["Effective mode"])
    reason = f"At this pace, ten seconds of speech would need about {19 * (mean - budget) / 1000:.1f} s of extra buffering."
    if mode.refinement == "full":
        key = "fast"
        if median(refinement) > 0:
            reason += f" Refinement used about {median(refinement):,.0f} ms per chunk. This comparison skips it."
    elif mode.scale:
        key = "direct_two_thirds_x2" if mode.share == 1 else "maximum_speed"
    else:
        key = None
    if key:
        run.finding("Try Rendering · " + RENDER_MODES[key].menu_label, reason,
                    "Repeat the same test and compare the buffer and picture quality before keeping the change.")
    elif avatar["Requested resolution"] != "480p":
        run.finding("Try 480p", reason, "Maximum Speed is already active. Compare a lower resolution.")
    else:
        run.finding("Try shorter replies", reason, "Rendering and resolution are already at their fastest settings.")


def recommend_playback(run):
    browser = run.details.get("Browser playback (ms)")
    video = run.details.get("Live video")
    if not browser or not video:
        return
    arrival = browser.get("Tightest arrival margin")
    frames = run.details.get("Browser frames", {})
    lag = browser.get("Audio clock lag", 0)
    if frames.get("Drawn while hidden"):
        run.finding("Playback in a hidden page", "The page was hidden during part of playback.",
                    "Repeat in the foreground without pausing before changing the buffer.")
    elif lag > 100:
        run.finding("Audio clock fell behind", f"Web Audio advanced {lag:,.0f} ms less than wall time between the first and last draws.",
                    "Repeat without pausing. Compare the same line in another browser and check the audio output device.")
    if frames.get("Partial measurement"):
        return  # the unobserved frames could change the deadline or buffer recommendation
    margin, wait = browser["Tightest margin"], browser["Actual buffer"]
    if arrival is not None and arrival < -50 and wait >= video["Minimum server buffer ms"]:
        run.finding("Check delivery to the browser", f"The buffer covered server publication gaps. A JPEG reached the browser {-arrival:,.0f} ms late.",
                    "Check JPEG encoding, transport and browser responsiveness. Repeat in a foreground tab on the WanGP computer.")
    elif arrival is not None and arrival >= 0 and margin < -50:
        run.finding("Frames arrived before their deadlines", f"Every JPEG arrived at least {arrival:,.0f} ms early. A decoded frame was {-margin:,.0f} ms late.",
                    "Compare the JPEG queue wait, decode time, draw gaps and audio clock. The player decodes up to one second ahead.")
    elif (margin > 350 and margin > wait * .4 and browser.get("Playback overrun", 0) <= 150
          and not frames.get("Skipped") and lag <= 100 and not frames.get("Drawn while hidden")):
        run.finding("Playback had room to start earlier", f"About {margin:,.0f} ms of buffer went unused on this line.",
                    "Repeat with a similar line after pacing has adapted. Compare Actual buffer and Tightest margin.")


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
    intensity = dlss_intensity(upscale)
    if intensity is not None:
        run.record(name, **{"DLSS Neural Rendering intensity": intensity, "DLSS stabilization": config.get("dlss_stabilize", True)})
    size = face.size(portrait, resolution, face.model_type)
    # The fitted portrait and Vidu's rounding determine the work, even at the same requested resolution.
    height, width = size
    h, w = model_resolution(width, height, backbone_preset(width, height))
    tokens = (h // 16) * (w // 16)
    scale = 2 if face.model.refiner is not None else 1
    run.record(name, **{"Backbone pixels": f"{w}x{h}", "Backbone tokens per latent frame": tokens,
                        "Decoded pixels before upscaling": f"{scale*w}x{scale*h}"})
    if getattr(face.model, "light_refiner", False):
        run.record(name, **{"Light refiner": "Distilled convolutional network"})
    elif face.model.refiner is not None:
        blocks = getattr(face.model.refiner, "vidu_blocks", ())
        if blocks:
            run.record(name, **{"Refiner blocks": len(blocks), "Refiner audio updates": sum(b.a_mlp is not None for b in blocks)})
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
                      upscale, idle_kv=idle_cache_modes(config, server), size=size,
                      dlss_stabilize=config.get("dlss_stabilize", True))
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
    run.record("Soulmancer", Model=avatar_model_label(spec[0], spec[3]), Profile=spec[2], Rendering=spec[3]["refinement"], Resolution=render_plan(config, server)[0],
               **{"Requested resolution": config["resolution"], "Rendering setting": config["upscaling"], "Deepy engine setting": config["deepy_engine"],
                  "Effective mode": render_mode(config, server).menu_label, "DLSS available": not bool(dlss_reason()),
                  "Upscaler setting": config["upscaler"],
                  "Video KV setting": config["kv_cache"], "Video KV": video_kv_cache(config, server), "Text encoder": spec[1] or "INT8",
                  "Voice": voice_weights(config, service.plugin.server_config), "Upsampling": render_plan(config, server)[1] or "Off"})
    client = service.plugin.deepy
    probes.describe(run)
    with deepy.isolated(client._service):
        deepy.benchmark(run, client._service, soulmancer_engine(config))
        warn_allocator(run)
        run.progress("Acquiring GPU for Soulmancer")
        gpu = ("soulmancer_diagnostic", "Soulmancer Diagnostics")
        client.acquire_gpu(*gpu)
        try:
            wave = _voice(run, service, config)
            run.progress("Loading Soulmancer")
            start = time.perf_counter()
            service.face.load(*spec)
            run.record("Soulmancer", **{"Model acquisition ms": ms(time.perf_counter()-start)})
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
    run = diagnostics.begin_turn("Soulmancer", session.plugin.deepy._service._session)
    if run:
        marks["diagnostic"] = run
        try:
            run.record("Before reply", **probes.memory())
            from shared.deepy.config import get_deepy_runtime_config
            config = get_deepy_runtime_config()
            deepy.settings(run, session.engine.apply(config) if session.engine else config)
            settings = session._settings()
            avatar = session.store.config()
            run.record("Soulmancer", **{"Deepy engine setting": session.engine_setting, **({"Requested resolution": avatar["resolution"],
                       "Effective mode": render_mode(avatar, session.service.render_config).menu_label} if session.video else {"Video": "Off (voice only)"})})
            run.record("Soulmancer", **{k: settings[k] for k in settings if k in ("avatar_model", "refinement", "text_encoder", "voice_weights", "memory_profile",
                                                              "video_quality", "rendering", "made_at", "upscaler", "upsampling", "dlss_intensity", "dlss_stabilize", "kv_cache", "idle_kv")})
            plan = session.residency
            if plan and plan.enabled:
                run.record("Soulmancer", **{"GPU handoff": "Park" if plan.sharing else "Suspend",
                                            "Measured Deepy MiB": round(plan.deepy / 2**20), "Reserve MiB": round(plan.margin / 2**20)})
        except Exception:
            run.finish("error", "Could not read the current settings")


def complete(marks):
    run = marks.get("diagnostic")
    if not run or run.status != "running":
        return
    try:
        deepy.summarize(run, marks["heard"], marks["said"])
        warn_allocator(run)
        run.record("First speaking picture (ms)", **{key: ms(marks[b] - marks[a]) for key, a, b in (
            ("Hearing", "input", "heard"), ("Deepy", "heard", "said"), ("Preparing direction", "said", "synthesis"),
            ("First audio", "synthesis", "voiced"), ("Input to picture", "input", "first_chunk")) if a in marks and b in marks})
        if "response_ms" in marks:
            run.record("Soulmancer preparation (ms)", **marks["response_ms"]["preparation"])
        if marks.get("direction_io"):
            run.record("Direction encoding reads", **marks["direction_io"])
        voice_only = "Video" in run.details.get("Soulmancer", {})
        analyze(run, "Live voice" if voice_only else "Live video", run.chunks, run.publications, marks["voiced"])
        run.finding("Time to first words" if voice_only else "Time to first speaking picture", f"{marks['first_chunk'] - marks['input']:.2f} s from input, "
                    f"including {marks['first_chunk'] - marks['voiced']:.2f} s after the first audio samples.")
        times = run.details["First speaking picture (ms)"]
        if times["Deepy"] > max(1000, .5 * times["Input to picture"]):
            settings = run.details["Deepy"]
            if settings["Engine"] == "Remote":
                advice = "Compare the remote agent with a local Deepy engine on the same short question."
            else:
                advice = ("Compare Bonsai with and without MTP on the same short question." if "Bonsai" in settings["Model"] else
                          "Try Qwen3.8 Bonsai 2.5 under Deepy Engine and repeat the same short question.")
                advice += " Only keep Deepy in Reserved RAM if the start screen recommends it."
            run.finding("Check Deepy Engine", f"Deepy took {times['Deepy']:,.0f} ms, over half the wait for the first picture.", advice)
        recommend_playback(run)
        run.finish()
    except Exception:
        run.finish("error", "Could not analyze the speaking line")


def install(app, service):
    @app.post("/api/diagnostic-playback")
    def playback(data: dict):
        run = diagnostics.report("Soulmancer", data.get("id"))
        if run and run.mode == "next" and run.status in ("running", "done"):
            values = {label: ms(data[k]) for k, label in (("displayed", "Input to display"), ("wait", "Actual buffer"),
                      ("audio", "Input to first audio (approx.)"), ("silence", "Silence before sending"),
                      ("speechDelay", "Speech end to audible reply (est.)"),
                      ("delivery", "Last frame delivery (approx.)"), ("held", "Last frame arrival to display"), ("tightest", "Tightest margin"),
                      ("arrival", "Tightest arrival margin"), ("queueWait", "Longest JPEG queue wait"), ("decode", "Longest JPEG decode"),
                      ("drawGap", "Longest draw gap"), ("clockLag", "Audio clock lag"), ("overrun", "Playback overrun"))
                      if type(data.get(k)) in (float, int) and -3600 < data[k] < 3600}
            if "Browser playback (ms)" in run.details:
                return {}
            frames = {label: data[k] for k, label in (("frames", "Total"), ("received", "Received"), ("decoded", "Decoded"),
                      ("drawn", "Displayed"), ("queued", "Waiting for display"), ("skipped", "Skipped"),
                      ("backlog", "Peak waiting JPEGs"), ("hidden", "Drawn while hidden"))
                      if type(data.get(k)) is int and 0 <= data[k] <= 100000}
            partial = data.get("partial") is True
            if partial:
                if not frames.get("Total") or not 0 <= frames.get("Displayed", -1) <= frames.get("Decoded", -1) <= frames.get("Received", -1) <= frames["Total"]:
                    return {}
                frames["Partial measurement"] = True
                frames["Missing"] = frames["Total"] - frames["Received"]
                frames["Received but not decoded"] = frames["Received"] - frames["Decoded"]
            elif "Tightest margin" not in values or "Actual buffer" not in values:
                return {}
            if frames:
                run.record("Browser frames", **frames)
            audio = {label: data[k] for k, label in (("pendingAudio", "Waiting to be scheduled"), ("playingAudio", "Scheduled or playing"))
                     if type(data.get(k)) is int and 0 <= data[k] <= 100000}
            if audio:
                run.record("Browser audio packets", **audio)
            run.record("Browser playback (ms)", **values)
            if partial:
                run.finding("Partial browser playback", f"The browser displayed {frames['Displayed']} of {frames['Total']} frames at the time of measurement.",
                            "Compare received, decoded and displayed frames with the audio packets still waiting to be scheduled.")
            else:
                margin = values["Tightest margin"]
                display = f"Playback began {values['Input to display']/1000:.2f} s after input. " if "Input to display" in values else ""
                evidence = f"The tightest decoded frame margin was {margin:,.0f} ms."
                if "Tightest arrival margin" in values:
                    needed = max(0, values["Actual buffer"] - values["Tightest arrival margin"])
                    evidence += f" JPEG arrival times alone required {needed:,.0f} ms of initial buffer."
                run.finding("Playback deadline", display + evidence)
            if run.status == "done":
                recommend_playback(run)
        return {}

    def validate(mode):
        live = service.session and not service.session.finished.is_set()
        if mode == "next":
            if not live:
                return "Start a Soulmancer session before measuring a reply."
            return
        if live or service.export and service.export["state"] == "running":
            return "End the Soulmancer session and finish any export before running isolated tests."
        return deepy.available(service.plugin.deepy._service, mode)

    def test(run):
        with service._lock:
            if validate(run.mode):
                raise RuntimeError("Soulmancer is busy")
            service.diagnosing = True
        try:
            with service.run_lock:
                _test(run, service)
        finally:
            service.diagnosing = False

    diagnostics.install(app, "Soulmancer", test, validate)
