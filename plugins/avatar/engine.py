# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A live session: a Deepy Prime conversation (one long plugin job whose turns are the toolbox's "say" calls: each plays the characters' lines,
then waits for the user and returns what they said), the avatar (Vidu S3 Avatar Mini in an offload object of the plugin's own, outside the
queue: its runs read a LiveFeed this session fills with the voice's speech, the page shows their frames), the voice (ZONOS3 Mini) and the ears
(Whisper) kept loaded beside it. The queue stays free for generations, made with Profile 3+ meanwhile (face.GUEST_PROFILE)."""
import base64
import collections
import datetime
import functools
import html
import io
import json
import math
import os
import queue
import re
import random
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import NamedTuple

import numpy as np
from tqdm import tqdm

from .face import GUEST_PROFILE, REGISTRY_NAME as FACE_REGISTRY, Face, GpuHolds
from .presets import CAST_VIDEO_GUIDANCE, INSTRUCTIONS, LISTENING, LISTENING_BLINK, LISTENING_SILENT, LISTENING_STILL, MEMORY_RULES, SPEAKING, USER_VOICES, VIDEO_DURATION_GUIDANCE, VOICES, cast_brief
from .recorder import Recorder
from .playback import Playback
from .store import DEEPY_ENGINES, RENDER_MODES, RESOLUTIONS, TEXT_ENCODERS, UPSCALERS, UPSCALING, VOICE_WEIGHTS, WEIGHTS
from .tts import AVATAR_RATE, REGISTRY_NAME as VOICE_REGISTRY, Transcriber, Voice, voice_cues

FPS = 24
HEAD_SECONDS = 1 / FPS  # the avatar's soundtrack starts after its head frame
CHUNK_SECONDS = 0.5
CHUNK_FRAMES = round(CHUNK_SECONDS * FPS)
LEAD_MARGIN = 0.1  # the page's playout delay beyond what the avatar's pace needs (lead events): its chunks' jitter
SPEECH_RATE = 14.0  # characters a voice speaks per second, until its lines measure it
SILENCE_SECONDS = {"solo": None, "group": 14.0}  # a silent user: a new request lets the characters go on (a group); one avatar waits for the user
MAX_RUN_FAILURES = 3
_TRACE = {"t0": None}  # TEMPORARY latency trace (WANGP_AVATAR_TRACE=1): times from the user's last input


def trace(message):
    if os.environ.get("WANGP_AVATAR_TRACE") and _TRACE["t0"] is not None:
        tqdm.write(f"[Avatar trace +{time.perf_counter() - _TRACE['t0']:6.2f}s @{time.perf_counter():.2f}] {message}")


def _trace_encoder():
    from shared.utils import text_encoder_cache as cache_module
    if getattr(cache_module.TextEncoderCache.encode, "_traced", False):
        return
    original = cache_module.TextEncoderCache.encode

    def encode(self, *args, **kwargs):
        start = time.perf_counter()
        trace("text encode: start")
        try:
            return original(self, *args, **kwargs)
        finally:
            trace(f"text encode: end ({time.perf_counter() - start:.2f} s)")
    encode._traced = True
    cache_module.TextEncoderCache.encode = encode
DIRECTION_SECONDS = 60  # a direction's length, fixed: the caption holds it, so a repeated direction (listening) hits the text encoder cache
WARMUP_SECONDS = 90  # at most, for a run (its model loaded the first time) to read its warmup before it speaks
LAUNCH_SECONDS = 600  # at most, for the cast warming up at launch (the models loaded from a cold drive)
RUN_FRAMES = 24 * 600 + 1  # a run's longest video (10 minutes): the session then starts another
OWN_MODELS = (FACE_REGISTRY, VOICE_REGISTRY)  # kept when a session starts (another one ended just before: switching avatars)
WARMUP_READS = 7  # a run's first reads, on silence before its first line: the 7th chunk fills the avatar's cache, from which its blocks run as CUDA graphs (captured at chunks 6 and 7: not during the line)
IDLE_READS, LOOP_READS = 6, 5  # the avatar stops after 3 s of silence; the page loops its last 2.5 s (reads 1-5 of the silence)
# after a line the silence is directed read by read (IDLE_PLAN, from its first read): no blink for 3 reads, one blink, then none; the page
# loops the stretches without a blink and crosses the blink now and then (the model left to itself blinked about once a second)
BLINK_READ = 3
IDLE_PLAN = ((LISTENING_STILL, BLINK_READ * CHUNK_SECONDS), (LISTENING_BLINK, CHUNK_SECONDS), (LISTENING_STILL, DIRECTION_SECONDS))
THINKING = True  # without thinking, the LM degenerates after tool results (JSON, repetition)
BRIEF = "Answer aloud in character with avatar_say, in one to three short spoken sentences (under 50 words)."
SAID = "Speech generated. Visual changes are unverified. Playback may still be in progress. Do announced work now, then speak again when it is done. Otherwise call avatar_listen. If interrupted, rely on the playback report for what reached the user."
STOPPED = {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}


SPEECH_KEYS = ("speech", "message", "text")
TABLE_ITEMS = 3  # the media a character keeps on its table (the oldest leave)
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")  # not spoken
DEEPY_LOADING = re.compile(r"(Please Wait While )?Loading|Starting Deepy|Preloading|Moving Weights", re.IGNORECASE)  # Deepy's model loading: the avatar wakes up


def python_calls(text):
    """avatar_say(...) / avatar_show(...) calls written as Python text: [(start, end, arguments dict)], literal keyword arguments only."""
    import ast
    calls = []
    for match in re.finditer(r"avatar_?(?:say|show)\w*\s*\(", text):
        for end in [index + 1 for index in range(match.end(), min(len(text), match.end() + 4000)) if text[index] == ")"]:
            try:
                node = ast.parse(text[match.start():end], mode="eval").body
            except SyntaxError:
                continue
            if isinstance(node, ast.Call):
                arguments = {}
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):  # avatar_say("words")
                    arguments["speech"] = node.args[0].value
                for keyword in node.keywords:
                    try:
                        arguments[keyword.arg] = ast.literal_eval(keyword.value)
                    except ValueError:
                        pass
                calls.append((match.start(), end, arguments))
            break
    return calls


def written_calls(text):
    """Recover spoken lines and complete image directions when Deepy writes tool calls as text."""
    decoder, text, lines, shows, position = json.JSONDecoder(), str(text or ""), [], [], 0

    def collect(value):
        images = value.get("images", value.get("media_ids"))
        if isinstance(images, list) and (images or ("images" in value and value.get("action"))):
            shows.append({"images": images, "action": value.get("action", ""), "speaker": value.get("speaker", "")})
        scene = {key: value[key] for key in ("background", "outfit", "props") if value.get(key)}
        if isinstance(value.get("lines"), list):
            lines.extend({**scene, **line} if isinstance(line, dict) else {**scene, "speech": str(line)} for line in value["lines"] if isinstance(line, (dict, str)))
        elif speech := next((value[key] for key in SPEECH_KEYS if isinstance(value.get(key), str)), None):
            lines.append({**scene, "speaker": value.get("speaker", ""), "speech": speech, "action": value.get("action", ""), "new_look": value.get("new_look", False)})

    # Skip JSON nested inside a Python call already recovered above.
    for start, end, value in python_calls(text):
        collect(value)
        text = text[:start] + " " * (end - start) + text[end:]
    while (start := text.find("{", position)) >= 0:
        try:
            value, position = decoder.raw_decode(text, start)
        except ValueError:
            position = start + 1
            continue
        while isinstance(value, dict) and isinstance(value.get("arguments"), dict):
            value = value["arguments"]
        if isinstance(value, dict):
            collect(value)
    return [line for line in lines if str(line.get("speech", "")).strip()], shows


def merge_lines(lines):
    """A character's lines in a row as one line (their speech joined, their actions one after the other): no pause and no listening pose
    between them (Deepy splits an answer into several lines now and then)."""
    merged = []
    for line in lines:
        previous = merged[-1] if merged else None
        if previous is not None and str(previous.get("speaker", "")).strip().lower() == str(line.get("speaker", "")).strip().lower():
            previous["speech"] = f"{str(previous.get('speech', '')).strip()} {str(line.get('speech', '')).strip()}"
            actions = [str(action).strip().rstrip(".") for action in (previous.get("action"), line.get("action")) if str(action or "").strip()]
            previous["action"] = ". Then ".join(actions) + "." if actions else ""
            if _new_look(line):
                previous["new_look"] = True
            for key in ("background", "outfit", "props"):
                if line.get(key):
                    previous[key] = line[key]
        else:
            merged.append(dict(line))
    return merged


def spoken_fallback(text, limit=1200):
    """Plain text Deepy ended a turn with (without thinking, it often answers after a tool result in prose rather than with avatar_say): what
    the character says, markdown removed and cut at a sentence end near the limit. Nothing for text holding JSON or tool markup."""
    import re
    text = str(text or "")
    if not text.strip() or any(mark in text for mark in ("{", "}", "<tool", "```", "avatar_say")):
        return ""
    text = re.sub(r"^\s*(?:#+|[-*•]|\d+[.)])\s+", "", text, flags=re.MULTILINE)
    lines = [line.strip() for line in re.sub(r"[*_`#>]", "", text).splitlines() if line.strip()]
    text = " ".join(line if line[-1] in ".!?:;," else line + "." for line in lines).lstrip(" .,;:!?-")
    if len(text) > limit:
        cut = max(text.rfind(mark, 0, limit) for mark in (". ", "! ", "? "))
        text = text[:cut + 1] if cut > 0 else text[:limit]
    return text


class EventBus:
    """Events for the pages (their WebSocket): publish() from any thread; each subscriber has its own queue."""

    def __init__(self):
        self._lock, self._subscribers = threading.Lock(), []

    def subscribe(self):
        subscriber = queue.Queue(maxsize=2000)
        with self._lock:
            self._subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber):
        with self._lock:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

    def publish(self, event):
        with self._lock:
            subscribers = list(self._subscribers)
        for subscriber in subscribers:
            try:
                subscriber.put_nowait(event)
            except queue.Full:  # a page that stopped reading: it gets a snapshot when it comes back
                pass


class AvatarService:
    """The plugin's live sessions, one at a time, and what the pages see of them."""

    def __init__(self, plugin, store):
        self.plugin, self.store = plugin, store
        self.bus = EventBus()
        self.diagnosing = False
        self.run_lock = threading.RLock()  # a settings update and the retirement of the runs using the old settings are one operation
        self.voice, self.ears, self.face = Voice(plugin), Transcriber(), Face(plugin)
        self.session = None
        self._lock = threading.Lock()
        self.status = {"phase": "idle", "text": ""}
        self.export = None  # the conversation export running or last made: {"state": running / done / cancelled / error, "conversation", ...}
        self._export_cancel = threading.Event()
        self._voice_release = None  # the release of a voice an export loaded, 10 minutes later (another export or a session reuses it meanwhile)

    def publish(self, event):
        if event.get("type") == "status":
            self.status = {"phase": event["phase"], "text": event.get("text", "")}
        self.bus.publish(event)

    def snapshot(self):
        session = self.session
        return {"type": "snapshot", "status": self.status, "session": None if session is None else session.describe(), "export": self.export,
                "transformer_loaded": self.face.model is not None}

    # ------------------------------------------------------------------------------------------------------------------------ export

    def export_conversation(self, conversation_id):
        """Makes the conversation's video in the background (export.build), its progress published as "export" events."""
        folder = self.store.conversation_dir(conversation_id)
        if not folder.is_dir():
            raise ValueError("This conversation does not exist.")
        with self._lock:
            if self.diagnosing:
                raise RuntimeError("Wait for Avatar diagnostics or cancel the test.")
            if self.export is not None and self.export["state"] == "running":
                raise RuntimeError("A conversation is being exported: wait for it to end.")
            self._export_cancel = threading.Event()
            self.export = {"state": "running", "conversation": conversation_id, "progress": 0.0, "text": "Preparing"}
        self.publish({"type": "export", **self.export})
        threading.Thread(target=self._export, args=(conversation_id, self._export_cancel), name="Avatar export", daemon=True).start()

    def cancel_export(self):
        self._export_cancel.set()

    def _export(self, conversation_id, cancel):
        """Makes the conversation's video with WanGP's output settings (video codec, container, soundtrack codec, NVENC when allowed) and
        writes WanGP's metadata in it: what made it (WanGP's version, the app), the cast's profiles, the user's, the settings of the
        conversation's sessions."""
        from shared.utils.audio_video import get_mp4_audio_codec_settings, get_video_audio_extra_args
        from shared.utils.video_codecs import get_video_container_extension, get_video_encode_args, video_output_settings
        from shared.utils.video_metadata import save_video_metadata
        from .export import HEIGHT, WIDTH, build
        started = time.time()
        folder = self.store.conversation_dir(conversation_id) / "exports"
        folder.mkdir(parents=True, exist_ok=True)
        info = self.store.conversation_info(conversation_id)
        names = [re.sub(r"[^\w-]+", "_", (self.store.avatar(avatar_id) or {"name": avatar_id})["name"]) for avatar_id in info.get("cast", [])]
        video_codec, container, audio_codec = video_output_settings(self.plugin.server_config)
        target = folder / f"{'_'.join(names) or 'Conversation'}_{conversation_id}{get_video_container_extension(container)}"
        audio = get_mp4_audio_codec_settings(audio_codec)
        audio_args = ["-c:a", audio["codec"], *(["-b:a", audio["bitrate"]] if audio.get("bitrate") else []), *get_video_audio_extra_args(audio_codec, target)]
        sent, voice = [0.0, ""], {}

        def progress(fraction, text):
            if fraction - sent[0] >= 0.01 or text != sent[1]:
                sent[:] = fraction, text
                self.export = {**self.export, "progress": fraction, "text": text}
                self.publish({"type": "export", **self.export})

        try:
            rate = {"libx264_lossless": 20e6, "prores_422": 20e6, "prores_4444": 30e6, "dnxhr_hq": 20e6, "libx264_10": 4e6, "libx264_8": 2.5e6, "libx265_8": 2.5e6}.get(video_codec, 1e6)  # (1080p)
            facts = build(self.store, conversation_id, target, lambda texts: self._voice_lines(conversation_id, texts, voice), get_video_encode_args(video_codec, container, size=(WIDTH, HEIGHT)),
                          audio_args, progress, cancel.is_set, bytes_per_second=rate)
            if facts is None:
                self.export = {"state": "cancelled", "conversation": conversation_id}
            else:
                config, avatars = self.store.config(), {avatar["id"]: avatar for avatar in self.store.avatars()}
                voices = {key: value["label"] for key, value in {**VOICES, **USER_VOICES}.items()}
                cast = [{"id": avatar_id, "name": avatars[avatar_id]["name"], "personality": avatars[avatar_id]["personality"], "look": avatars[avatar_id]["look"],
                         "voice": "own voice sample" if avatars[avatar_id]["voice"] == "sample" else voices.get(avatars[avatar_id]["voice"], avatars[avatar_id]["voice"]),
                         "builtin": avatars[avatar_id]["builtin"]} for avatar_id in facts.pop("cast") if avatar_id in avatars]
                metadata = {"type": f"WanGP v{self.plugin.WanGP_version} by DeepBeepMeep - Avatar Conversation", "app": "Avatar", "app_version": self.plugin.version,
                            "conversation": conversation_id, "conversation_created": datetime.datetime.fromtimestamp(info.get("created", 0)).isoformat(timespec="seconds"),
                            "cast": cast, "user": {"name": config["user_name"], "about": config["user_about"], "typed_requests_voice": voice.get("kind")},
                            "sessions": info.get("sessions", []), **facts, "video_codec": video_codec, "video_container": container, "audio_codec": audio_codec,
                            "generation_time": round(time.time() - started), "creation_date": datetime.datetime.now().isoformat(timespec="seconds"), "creation_timestamp": int(time.time())}
                save_video_metadata(str(target), metadata)
                self.export = {"state": "done", "conversation": conversation_id, "file": target.name, "url": f"api/exports/{conversation_id}/{target.name}"}
                tqdm.write(f"[Avatar] Conversation exported in {time.time() - started:.1f} s ({facts['duration']:.0f} s of video): {target}")
        except Exception as error:
            tqdm.write("[Avatar] The conversation could not be exported:\n" + traceback.format_exc())
            self.export = {"state": "error", "conversation": conversation_id, "text": str(error) or type(error).__name__}
        self.publish({"type": "export", **self.export})

    def _voice_lines(self, conversation_id, texts, used):
        """The user's typed requests voiced for the export: with their voice (export.your_voice), else About You's stock voice. During a
        session, with the session's voice, between its lines (Voice.speaking) and taking the GPU from the avatar between its chunks, as the
        session's lines do (the session's GPU hold). Otherwise WanGP's GPU is taken meanwhile and the voice rests afterwards (released 10
        minutes later when nothing reuses it)."""
        from .export import RATE, your_voice
        session = self.session
        live = session is not None and session.alive
        if live and self.voice.pipeline is None:
            raise RuntimeError("The session is still starting: export the conversation once it is ready.")
        sample, used["kind"] = your_voice(self.store, conversation_id, self.store.conversation_dir(conversation_id) / "exports" / "_your_voice.wav")
        voice, voiced, sample = self.store.config()["user_voice"], [], None if sample is None else str(sample)
        if live:
            turn = session.turn  # (the GPU turns of the characters' runs and the session's voice)
            with session.gpu.holding("export"):
                for index, text in enumerate(texts):  # the voice rests after the last one, unless the session is speaking (its own last line rests it)
                    if not session.alive:  # (it ended meanwhile: its voice is being released)
                        raise RuntimeError("The session ended while its conversation was exported: export it again.")
                    parts = []
                    self.voice.speak(text, voice, parts.append, turn=turn, rest=index == len(texts) - 1 and session._speech_done.is_set(), sample=sample)
                    voiced.append(np.concatenate(parts) if parts else np.zeros(RATE // 2, np.float32))
            return voiced
        if session is not None and not session.finished.wait(120):  # a session ending releases its models first: the export then loads the voice
            raise RuntimeError("The session is still ending: export the conversation in a moment.")
        self._keep_voice()
        self.plugin.deepy.acquire_gpu("avatar_export", "Avatar Export")
        try:
            clock = time.perf_counter()
            self.voice.load(warmup=False, weights=voice_weights(self.store.config(), self.plugin.server_config))
            loading, clock = time.perf_counter() - clock, time.perf_counter()
            for text in texts:
                parts = []
                self.voice.speak(text, voice, parts.append, rest=False, sample=sample)
                voiced.append(np.concatenate(parts) if parts else np.zeros(RATE // 2, np.float32))
            tqdm.write(f"[Avatar] Export: the voice loaded in {loading:.1f} s, {len(texts)} typed requests voiced in {time.perf_counter() - clock:.1f} s")
        finally:
            self.voice.rest()  # (in reserved RAM: another export or a session soon reuses it, released 10 minutes later otherwise)
            self.plugin.deepy.release_gpu("avatar_export", "Avatar Export")
            timer = self._voice_release = threading.Timer(600, self._release_idle_voice, args=(threading.current_thread(),))
            timer.daemon = True
            timer.start()
        return voiced

    def _keep_voice(self):
        """A session or an export uses the voice: no release of it is due any more."""
        timer, self._voice_release = self._voice_release, None
        if timer is not None:
            timer.cancel()

    def _release_idle_voice(self, owner):
        session = self.session
        if self._voice_release is not None and self._voice_release.args == (owner,) and (session is None or not session.alive) and \
                (self.export is None or self.export["state"] != "running"):
            self._voice_release = None
            self.voice.release()

    def start(self, mode, cast_ids, conversation=None, rewind=None, replay=None):
        """Starts a conversation of the cast: conversation an id of its own, "new", or None for its latest one (a new one when it has none).
        A running session ends first; its models stay loaded for this one (switching avatars or conversations is quick)."""
        if rewind and replay:
            raise ValueError("Choose either Rewind or Replay.")
        rewind = rewind or replay
        request = None
        if rewind:
            if self.export and self.export["state"] == "running":
                raise RuntimeError("Wait for the export to finish before rewinding.")
            if not conversation or not any(e["id"] == rewind and e["role"] == "user" for e in self.store.transcript(conversation)):
                raise ValueError("This request is no longer in the conversation.")
            if self.session and self.session.alive and self.session.conversation_id != conversation:
                raise RuntimeError("A different conversation is running.")
        self.end(wait=60, keep_models=True)
        self._keep_voice()
        with self._lock:
            if self.diagnosing:
                raise RuntimeError("Wait for Avatar diagnostics or cancel the test.")
            if self.session is not None and not self.session.finished.is_set():
                raise RuntimeError("The previous session is still ending: try again in a moment.")
            from shared.deepy.config import engine_scope
            with engine_scope(avatar_engine(self.store.config())):
                reason = self.plugin.deepy.unavailable_reason
            if reason:
                raise RuntimeError(f"Deepy is not available: {reason}")
            if self.plugin.deepy.deepy_type != "prime":
                raise RuntimeError("The Avatar needs Deepy Prime: choose it in Configuration > Deepy.")
            avatars = [self.store.avatar(avatar_id) for avatar_id in cast_ids]
            if not avatars or any(avatar is None for avatar in avatars):
                raise RuntimeError("Choose the avatar(s) of the session first.")
            conversations = self.store.conversations(cast_ids)
            if not conversation:
                conversation = conversations[0]["id"] if conversations else "new"
            if conversation == "new":
                conversation = self.store.new_conversation(cast_ids)
            elif conversation not in {item["id"] for item in conversations}:
                raise ValueError("This conversation is not one of the cast's.")
            if rewind:
                # A second page can start an export while the old session is shutting down.
                if self.export and self.export["state"] == "running":
                    raise RuntimeError("Wait for the export to finish before rewinding.")
                request = self.store.rewind(conversation, rewind, replay=bool(replay))
                if self.export and self.export["conversation"] == conversation:
                    self.export = None
            self.session = LiveSession(self, mode, avatars, conversation, replay=request)
            self.session.start()
            described = self.session.describe()
        self.publish({"type": "session", "session": described})  # every page shows it (one opened elsewhere, a phone: they read the state again)
        return described

    def stop(self, unload=False):
        """Return to the cast picker. Unload also releases Vidu once this session's runs have stopped."""
        with self._lock:
            if unload and self.session is not None:
                self.session.unload_video = True
            self.end(wait=0, keep_models=True)

    def unload_transformer(self):
        """Explicitly release the Vidu pipeline while the cast picker is open."""
        with self._lock, self.run_lock:
            if self.session is not None and not self.session.finished.is_set():
                raise RuntimeError("End the current session before unloading the transformer.")
            self.face.release()
        self.publish({"type": "transformer", "loaded": False})

    def end(self, wait=60, keep_models=False):
        """Stops the running session and waits up to wait seconds for it to end (Deepy back to its own conversation; its models released,
        unless keep_models: another session starts)."""
        session = self.session
        if session is None or session.finished.is_set():
            return
        # (a session already shutting down too: it releases the models at its end, which would take them from the next session)
        session.keep_models = session.keep_models or keep_models
        session.stop()
        session.finished.wait(wait)  # its shutdown done (its GPU lock given back, its Deepy job over): the next session may start

    def release_models(self):
        self.face.release()
        self.voice.release()
        self.ears.release()

    @property
    def render_config(self):
        """Apply the same command-line preload override as WanGP's video model loader."""
        server = self.plugin.server_config
        preload = int(self.plugin.args.preload)
        return dict(server, video_preload_mode="manual", video_preload_in_VRAM=preload) if preload else server

    def avatar_settings_changed(self, unload):
        """The KV cache, rendering, weights or memory profile changed. End the runs (each one starts again with them
        at its next line). Unload the avatar if its weights or preload plan changed."""
        session = self.session
        if session is not None and not session.finished.is_set():
            session.end_runs()
        if unload:
            with session.turn.hold() if session is not None else _nullcontext():
                self.face.release()


# Auto (the Avatar Memory Profile setting): the avatar's profile by the card's VRAM in GiB (an emulated card's with --max-vram): the first row
# the card reaches. Profile 1 keeps as many blocks in VRAM as fit and streams the rest from reserved RAM: the fastest at every size (the other
# profiles keep fewer or none). Measured on an RTX 5090 emulating smaller cards (specs/AVATAR_PLUGIN_20261210.md, round 24): 32 GB and
# 24 GB (22 free) keep real time (turns 2.5-3.2 s); 16 GB (14.5 free) makes 0.5 s of video in 0.85-1.2 s, lines held back 13-20 s.
LOW_RAM_GB = 32
FULL_VRAM_GB = 20
INT8_VRAM_GB = 28
AUTO_PROFILES = ((28, 1, "every model kept in VRAM"), (FULL_VRAM_GB, 1, "most blocks kept in VRAM"),
                 (0, 1, "keeping as many blocks in VRAM as fit and streaming the rest"))


def gpu_class():
    """(the card's VRAM in GiB, an emulated card's with --max-vram; an RTX 50): what the Auto choices read."""
    from mmgp import runtime
    import torch
    if not torch.cuda.is_available():
        return 0, False
    return runtime.vram_capacity() / 2**30, torch.cuda.get_device_capability()[0] >= 12


def _auto_row(config=None, server_config=None):
    gigabytes = gpu_class()[0]
    if gigabytes < 12 and config and render_mode(config, server_config).refinement == "direct":
        return gigabytes, (0, 4, "streaming weights between RAM and VRAM")
    return gigabytes, next(row for row in AUTO_PROFILES if gigabytes >= row[0])


def auto_profile(config=None, server_config=None):
    return _auto_row(config, server_config)[1][1]


def deepy_engine_choice(choice):
    """Resolve Auto and the original Bonsai choice, leaving an explicit MTP preference alone."""
    import psutil
    if choice == "auto" and psutil.virtual_memory().total > 64 * 2**30:
        return "current"
    if choice in ("auto", "bonsai"):
        return "bonsai_mtp" if gpu_class()[0] >= 10 else "bonsai_no_mtp"
    return choice


def avatar_engine(config):
    """None follows the configured engine, including a remote agent. The decision lasts one conversation."""
    from shared.deepy.config import LocalEngine
    from shared.remote_llm.config import ENGINE_QWEN38_27B
    choice = deepy_engine_choice(config.get("deepy_engine", "auto"))
    if choice == "current":
        return None
    return LocalEngine(ENGINE_QWEN38_27B, "gguf_ptq1_25", 32000, "mtp" if choice == "bonsai_mtp" else "disabled")


def deepy_engine_choices():
    choice = deepy_engine_choice("auto")
    selected = "your current Deepy engine" if choice == "current" else DEEPY_ENGINES[choice]
    details = {"auto": f"Uses {selected} here. Up to 64 GB of RAM, Auto selects Bonsai with MTP from 10 GB of VRAM and without MTP below that.",
               "current": "Uses the engine and settings from WanGP Configuration.",
               "bonsai_mtp": "Local 27B model, 32,000 tokens. MTP uses extra VRAM to predict several tokens at once and can speed up replies.",
               "bonsai_no_mtp": "Local 27B model, 32,000 tokens. Disables speculative decoding to leave more VRAM for Avatar."}
    return [dict(value=key, label=f"Auto · {DEEPY_ENGINES[choice]}" if key == "auto" else label, detail=details[key]) for key, label in DEEPY_ENGINES.items()]


def idle_cache_modes(config, server_config=None):
    """Resolve the idle settings per run. Lossy storage is always an explicit choice."""
    profile = auto_profile(config, server_config) if config["memory_profile"] == "auto" else config["memory_profile"]
    small = profile in (4, 5) or gpu_class()[0] < 12
    modes = {}
    for kind in ("audio", "caption", "reference", "scratch"):
        mode = config.get("idle_" + kind, "auto")
        if mode == "auto":
            mode = ("release" if kind == "scratch" else "bf16") if small else "keep"
        modes[kind] = mode
    return modes


def auto_profile_text(config=None, server_config=None):
    gigabytes, (_, profile, why) = _auto_row(config, server_config)
    return f"Profile {profile} on this {gigabytes:.0f} GB GPU, {why}"


@functools.lru_cache(maxsize=1)
def dlss_reason():
    """Why DLSS 5 Neural Rendering cannot run here ("" when it can)."""
    from postprocessing import spatial_upsamplers
    handler = spatial_upsamplers.find_upsampler_by_method("dlss5")
    return "not installed" if handler is None else handler.reason_disabled


def w4_kernels():
    """Whether WGPKernels provides its fast W4A8 GEMM on this system."""
    from shared.qtypes.asym_w4a8_int8 import w4_kernels
    return w4_kernels()


def auto_weights(server_config):
    """Full NVFP4 and W4A8 have similar weight sizes, so only GPU support determines the format."""
    return "nvfp4" if gpu_class()[1] else "w4a8"


def voice_weights(config, server_config):
    """ZONOS Auto follows Avatar Weights' hardware rule, even when testing a manual avatar format."""
    choice = config["voice_weights"]
    return auto_weights(server_config) if choice == "auto" else choice


def voice_choices(server_config):
    selected = voice_weights({"voice_weights": "auto"}, server_config)
    detail = "Follows the Auto choice for Avatar Weights, even when you select avatar weights manually."
    return [{"value": "auto", "label": f"Auto: {VOICE_WEIGHTS[selected]}", "detail": detail},
            *({"value": key, "label": title} for key, title in VOICE_WEIGHTS.items())]


def w4_kernels_advice(config, server_config):
    """The advice to update WGPKernels where the avatar runs 4-bit weights (its own or its text encoder's) without their kernels (WGPKernels
    1.8.0's W4 GEMM, several times faster): empty otherwise."""
    if w4_kernels():
        return ""
    rtx50 = gpu_class()[1]
    weights = config["weights"] if rtx50 in WEIGHTS.get(config["weights"], ("", "", {}))[2] else auto_weights(server_config)
    text_encoder = config["text_encoder"] if config["text_encoder"] in TEXT_ENCODER_RAM_GB else auto_text_encoder(config, server_config)
    if "w4a8" not in (weights, text_encoder):
        return ""
    return ("The avatar's 4-bit weights run here without their fast kernels: update WGPKernels to 1.8.0 (choose Upgrade in WanGP's update "
            "script, see the Installation guide) and the avatar runs several times faster.")


def reserved_ram_gb(server_config):
    """The reserved RAM budget (GB): MMGP's share of the RAM, the configured one or its default."""
    import psutil
    share = float(server_config.get("perc_reserved_mem_max", 0) or 0) / 100 or (0.40 if os.name == "nt" else 0.6)  # (MMGP's default share)
    return share * psutil.virtual_memory().total / 2**30


FAST_GPU_SMS = 170  # an RTX 5090's streaming multiprocessors


def fast_gpu():
    """The RTX 5090 performance tier, including the RTX PRO 6000 when enough VRAM is available."""
    import torch
    return gpu_class()[0] >= 28 and torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count >= FAST_GPU_SMS


def _streams_full_avatar(config, server_config, gigabytes):
    """Estimate streaming before loading any weights, using the full model as the baseline.
    Auto profile itself depends on the selected rendering mode on small GPUs."""
    # The same VRAM tiers as the profile advice. Dynamic preload still streams the part that cannot fit.
    if gigabytes < (INT8_VRAM_GB if config.get("weights") == "int8" else FULL_VRAM_GB):
        return True
    profile = config.get("memory_profile", "auto")
    preload = server_config.get("video_preload_mode", "default")
    if preload == "manual" and profile in (0, 2, 4, 4.5, 5):
        weights = config.get("weights", "auto")
        size = AVATAR_RAM_GB[auto_weights(server_config) if weights not in AVATAR_RAM_GB else weights]
        return server_config.get("video_preload_in_VRAM", 0) * 2**20 < size * 10**9
    return profile == 4.5 or profile in (2, 4, 5) and preload != "dynamic"


def video_kv_cache(config, server_config):
    """Keep the cache format stable across turns, regardless of how much VRAM is temporarily free."""
    import psutil
    choice = config["kv_cache"]
    if choice != "auto":
        return choice
    gigabytes = gpu_class()[0]
    streaming = _streams_full_avatar(config, server_config, gigabytes)
    if gigabytes < 12 or (streaming and psutil.virtual_memory().total <= LOW_RAM_GB * 2**30):
        return "q4"
    return "bf16" if gigabytes >= 28 and not streaming else "int8"


def video_kv_choices(config, server_config, choices):
    selected = video_kv_cache({**config, "kv_cache": "auto"}, server_config)
    details = {"bf16": "Keeps the original keys and values for previous frames.",
               "int8": "Uses about 53% of the 16-bit video cache space.",
               "q4": "Uses about 28% of the 16-bit video cache space. Motion and fine detail can change."}
    labels = {key: label.partition(" (")[0] for label, key in choices}
    rule = (f"Auto uses Q4 below 12 GB of VRAM or when streaming weights with up to {LOW_RAM_GB} GB of RAM. "
            "It uses 16-bit from 28 GB of VRAM without streaming, and INT8 otherwise.")
    return [{"value": "auto", "label": f"Auto · {labels[selected]}", "detail": f"{details[selected]} {rule}"},
            *({"value": key, "label": label, "detail": details[key]} for key, label in labels.items())]


def selected_upscaler(config):
    """Keep the rendering mode when a saved DLSS choice moves to another PC."""
    return "fsrcnn" if config.get("upscaler") == "fsrcnn" or dlss_reason() else "dlss5"


def upscaler_choices(config, server_config=None):
    reason = dlss_reason()
    auto = UPSCALERS[selected_upscaler({})]
    mode = render_mode(config, server_config)
    usage = f"Rendering uses ×{mode.scale:g}." if mode.scale else f"{mode.label} skips upscaling."
    return [{"value": "auto", "label": f"Auto · {auto}", "detail": f"Uses DLSS when available, otherwise FSRCNN. {usage}"},
            {"value": "dlss5", "label": "DLSS", "disabled": bool(reason), "detail": f"Uses NVIDIA DLSS 5 Neural Rendering. {usage}"},
            {"value": "fsrcnn", "label": "FSRCNN", "detail": f"A small network sharpens each frame independently. {usage}"}]


def auto_upscaling(config=None, server_config=None):
    """Select a rendering mode independently of the upscaler and current free VRAM."""
    import psutil
    config, server_config = config or {}, server_config or {}
    gigabytes = gpu_class()[0]
    if psutil.virtual_memory().total <= LOW_RAM_GB * 2**30 and _streams_full_avatar(config, server_config, gigabytes):
        return "fast"
    if config.get("resolution") == "720p":
        return "two_thirds" if fast_gpu() else "balanced"
    if fast_gpu():
        return "quality"
    return "two_thirds" if gigabytes >= FULL_VRAM_GB else "balanced"


def render_mode(config, server_config=None):
    key = config.get("upscaling", "auto")
    if key == "auto":
        key = auto_upscaling(config, server_config)
    return RENDER_MODES[key].with_upscaler(UPSCALERS[selected_upscaler(config)])


def dlss_install_advice(config, server_config):
    """Mention the optional DLSS upgrade only when Auto actually uses FSRCNN."""
    import platform
    import torch
    if config.get("upscaler") == "fsrcnn":
        return ""
    reason = dlss_reason()
    if not (reason == "not installed" or reason.startswith("missing")) or not (os.name == "nt" or "microsoft" in platform.release().lower()):
        return ""
    if not torch.cuda.is_available() or "RTX" not in torch.cuda.get_device_name() or torch.cuda.get_device_capability() < (8, 6):
        return ""
    scale = render_mode(config, server_config).scale
    if not scale:
        return ""
    return (f"Auto uses FSRCNN ×{scale:g} at {config['resolution']}. For DLSS ×{scale:g} instead, "
            "follow docs/DLSS5.md to install DLSS 5, then restart WanGP.")


def weights_choices(server_config):
    """The Auto choice for this GPU followed by the available manual formats."""
    gigabytes, rtx50 = gpu_class()
    key = auto_weights(server_config)
    auto = WEIGHTS[key]
    where = f"this {gigabytes:.0f} GB GPU"
    return [{"value": "auto", "label": f"Auto: {auto[0]}", "detail": f"{auto[0]} on {where}. {auto[1]}"},
            *({"value": key, "label": label, "detail": detail + ("" if key != "w4a8" or w4_kernels() else " It needs WGPKernels with its W4 kernels: without them it runs several times slower.")}
              for key, (label, detail, models) in WEIGHTS.items() if rtx50 in models)]


def upscaling_choices(config, server_config=None):
    """Use the same decision for the Auto label, settings preview and model loader."""
    import psutil
    name = UPSCALERS[selected_upscaler(config)]
    key = auto_upscaling(config, server_config)
    auto = RENDER_MODES[key].with_upscaler(name)
    detail = f"{auto.label} on this PC ({psutil.virtual_memory().total / 2**30:.0f} GB RAM, {gpu_class()[0]:.0f} GB VRAM). {auto.detail}"
    if auto.refinement == "direct":
        detail += " Auto selects Fast with up to 32 GB RAM when the full model would stream weights."
    label = auto.label
    if config.get("resolution") == "720p" and key in UPSCALING and auto.scale:
        label += f" ({name} ×{auto.scale:g})"
    modes = {k: mode.with_upscaler(name) for k, mode in RENDER_MODES.items() if k in UPSCALING or k == config["upscaling"]}
    return [{"value": "auto", "label": f"Auto · {label}", "detail": detail},
            *({"value": k, "label": mode.label, "detail": mode.detail} for k, mode in modes.items())]


# A gross estimate of the reserved RAM a session's models take once pinned (GB): the avatar's backbone and refiner per Weights choice, its
# text encoder's layers per Text Encoder choice (its token table is read where it lies), the voice and smaller encoders, and Deepy's model
# kept in reserved RAM (its weights out of the expert banks, or all of them)
AVATAR_RAM_GB = {"int8": 24.1, "nvfp4": 13.6, "w4a8": 13.7}
TEXT_ENCODER_RAM_GB = {"int8": 8.3, "w4a8": 4.7}
AVATAR_EXTRA_RAM_GB = 4.0  # pinned beside the avatar's weights: the voice (1.7 GB) and the avatar's cache records (1.7 GB)
DEEPY_BASE_RAM_GB, DEEPY_ALL_RAM_GB = 4, 22
DEEPY_RAM_MARGIN = 1.15  # keeping Deepy in reserved RAM pays off only with room to spare (MMGP pins its vision tower, token table... too): a
# 64 GB PC (25.6 GB of reserved RAM by default) is never told to; when it does not fit, Deepy's pins take the avatar's (a 64 GB tester: the
# refiner and the text encoder left unpinned, Deepy's experts not even pinned, answers in 212 s)


def avatar_weight_gb(config, weights, server_config=None):
    """Approximate resident weights from the checkpoint tensors. Direction banks are mapped on demand."""
    size = AVATAR_RAM_GB[weights]
    if render_mode(config, server_config).refinement == "direct":
        size -= 9.65 if weights == "int8" else 5.43
    return size


def auto_text_encoder(config, server_config):
    """Auto (the Text Encoder setting): the 8-bit encoder when the reserved RAM holds it beside the avatar's weights, the voice and Deepy's
    base model, the 4-bit one otherwise (a 64 GB PC)."""
    weights = config["weights"] if config["weights"] in AVATAR_RAM_GB else auto_weights(server_config)
    needed = avatar_weight_gb(config, weights, server_config) + AVATAR_EXTRA_RAM_GB + TEXT_ENCODER_RAM_GB["int8"] + DEEPY_BASE_RAM_GB
    return "int8" if reserved_ram_gb(server_config) >= needed else "w4a8"


def text_encoder_choices(config, server_config):
    """The Text Encoder setting's choices: Auto (what it picks with this RAM), then 8-bit and 4-bit."""
    key = auto_text_encoder(config, server_config)
    auto = TEXT_ENCODERS[key]
    why = "holds" if key == "int8" else "cannot hold"
    detail = f"{auto[0]} here: your {reserved_ram_gb(server_config):.0f} GB of Reserved RAM {why} the 8-bit encoder beside the avatar and Deepy. {auto[1]}"
    return [{"value": "auto", "label": f"Auto: {auto[0]}", "detail": detail}, *({"value": key, "label": label, "detail": detail} for key, (label, detail, _) in TEXT_ENCODERS.items())]


def deepy_ram_advice(config, server_config):
    """Keep Deepy in Reserved RAM: the advice to turn it on when the reserved RAM budget holds the avatar's models and Deepy's with room to
    spare (Deepy then comes back to VRAM at full speed after the avatar, instead of being read again), or the warning to turn it off when it
    is on and does not fit (its pins then take the avatar's, which loads slower). Empty otherwise, and without a local Deepy."""
    from shared.deepy.config import DEEPY_RESERVED_RAM_BASE, DEEPY_RESERVED_RAM_EXPERTS, DEEPY_RESERVED_RAM_HOT, DEEPY_RESERVED_RAM_KEY, DEEPY_RESERVED_RAM_OFF, \
        deepy_reserved_ram, normalize_deepy_reserved_ram
    if avatar_engine(config) is not None:  # the expert placement advice below concerns the configured MoE
        return ""
    if deepy_reserved_ram({**server_config, DEEPY_RESERVED_RAM_KEY: DEEPY_RESERVED_RAM_BASE}) == DEEPY_RESERVED_RAM_OFF:
        return ""  # (no local Deepy)
    budget = reserved_ram_gb(server_config)
    weights = config["weights"] if config["weights"] in AVATAR_RAM_GB else auto_weights(server_config)
    text_encoder = config["text_encoder"] if config["text_encoder"] in TEXT_ENCODER_RAM_GB else auto_text_encoder(config, server_config)
    encoder_size = TEXT_ENCODER_RAM_GB[text_encoder]
    avatar = avatar_weight_gb(config, weights, server_config) + AVATAR_EXTRA_RAM_GB + encoder_size
    needed = lambda deepy: (avatar + deepy) * DEEPY_RAM_MARGIN
    mode = normalize_deepy_reserved_ram(server_config.get(DEEPY_RESERVED_RAM_KEY))
    if mode != DEEPY_RESERVED_RAM_OFF:
        deepy = DEEPY_ALL_RAM_GB if mode == DEEPY_RESERVED_RAM_EXPERTS else DEEPY_BASE_RAM_GB + (int(mode.partition(":")[2] or 8) if mode.startswith(DEEPY_RESERVED_RAM_HOT) else 0)
        if budget >= needed(deepy):
            return ""
        lighter = " (or Base Model)" if mode != DEEPY_RESERVED_RAM_BASE and budget >= needed(DEEPY_BASE_RAM_GB) else ""
        return (f"Keep Deepy in Reserved RAM is on, but your Reserved RAM ({budget:.0f} GB) cannot hold Deepy beside the avatar's models (about "
                f"{needed(deepy):.0f} GB needed): the avatar loads slower. Set it to Disabled{lighter} in Configuration > Deepy / Prompt Enhancer.")
    if budget < needed(DEEPY_BASE_RAM_GB):
        return ""
    choice = "Base Model and All Experts" if budget >= needed(DEEPY_ALL_RAM_GB) else "Base Model"
    return (f"Your Reserved RAM ({budget:.0f} GB) can hold Deepy's model beside the avatar's: set Keep Deepy in Reserved RAM to {choice} in "
            f"Configuration > Deepy / Prompt Enhancer. Deepy then comes back to VRAM at full speed after the avatar speaks, so it answers sooner.")


def face_model(config, server_config):
    """Return the avatar model type and Vidu S3 loading config for the Weights and Text Encoder settings."""
    rtx50 = gpu_class()[1]
    key = config["weights"] if rtx50 in WEIGHTS.get(config["weights"], ("", "", {}))[2] else auto_weights(server_config)  # (Auto, or NVFP4 saved with another GPU)
    text_encoder = config["text_encoder"] if config["text_encoder"] in TEXT_ENCODERS else auto_text_encoder(config, server_config)
    return WEIGHTS[key][2][rtx50], TEXT_ENCODERS[text_encoder][2]


def render_plan(config, server_config=None):
    """Return the requested model size and post-decode spatial upscaling value."""
    from postprocessing import spatial_upsamplers
    mode = render_mode(config, server_config)
    width, height = mode.size(config["resolution"])
    return f"{width}x{height}", "" if mode.scale is None else spatial_upsamplers.build_upsampling_value(selected_upscaler(config), mode.scale)


def face_spec(config, server_config):
    """All settings affecting loaded weights and MMGP's preload plan, shared with the settings change check."""
    mode = render_mode(config, server_config)
    options = {"refinement": mode.refinement}
    if mode.refinement == "direct":
        width, height = mode.size(config["resolution"])
        options["pixels"] = width * height
    profile = auto_profile(config, server_config) if config["memory_profile"] == "auto" else config["memory_profile"]
    return *face_model(config, server_config), profile, options


def _direction(action):
    """Deepy may send bare or HTML-escaped reference labels."""
    return re.sub(r"(?<!<)\b(Subject|Image)(\d+)\b(?!>)", r"<\1\2>", html.unescape(str(action or "")).strip())


# Deepy also stages wardrobe changes directly in speech, including older sessions
# without the new_look flag. Match a change in the direction, never the spoken words.
_LOOK_CHANGE = re.compile(
    r"\b(?:now (?:wears?|dressed in|in (?:a|an) new|sports?|stands? (?:on|in))|is now (?:wearing|dressed)|"
    r"dons?|doffs?|puts? on|takes? off|slips? (?:on|into|out of)|changes? (?:into|out of)|dress(?:es)? up as|transforms? into|"
    r"(?:steps? into|zips? up|swaps?|changes?|removes?|trades?|switches?|hands?)\b[^.!?]{0,64}"
    r"\b(?:outfits?|costumes?|clothes|clothing|uniforms?|suits?|dresses|dress|jackets?|hats?|crowns?|masks?|backgrounds?|settings?|scenery)|"
    r"(?:places?|sets?|pulls?|puts?)\b[^.!?]{0,60}\b(?:on|over|onto)\b[^.!?]{0,25}\b(?:head|face|eyes|shoulders)|"
    r"(?:background|setting|scenery|outfit|clothing|costume)\s+(?:changes?|shifts?|transforms?))\b", re.I)


class _SpeechLine(NamedTuple):
    avatar: dict
    voiced: str
    speech: str
    action: str
    look: dict
    new_look: bool


def _new_look(line):
    # A recovered tool call or a nested line may still have the JSON value as text.
    return str(line.get("new_look", "")).strip().lower() == "true"


def _outfit(action, change=False):
    """Older directors can describe a change only in the action. Keep the clothes, never replay the gesture."""
    if "<Image" in action:
        return ""
    verbs = r"changes? into|steps? into|dons?|puts? on|pulls? on|slips? into|transforms? into|now wears?|is now wearing"
    if change:
        # A retry often describes the finished appearance instead of another transition.
        verbs += r"|wears?|wearing|dressed in"
    match = re.search(rf"\b(?:{verbs})\s+([^.!?;]+)", action, re.I)
    if not match:
        return ""
    phrase = re.split(r",?\s+(?:then |(?:clearly |fully )?visible\b|and (?:gives?|smiles?|waves?|grins?|nods?|turns?|raises?|zips?|looks?|points?|taps?)\b|that (?:ignites?|lights? up)\b)", match[1], maxsplit=1, flags=re.I)[0].strip(" ,")
    if re.search(r"\b(?:[a-z]*suit|outfit|costume|uniform|coat|overcoat|dress|shirt|jacket|armor|armour|gown|robes?|tuxedo|cloak|cape)\b", phrase, re.I):
        return phrase
    return ""


def _appearance(look):
    """State the resulting appearance separately from any one-time transition."""
    parts = []
    if look and look.get("outfit"):
        parts.append(f'<Subject1> wears {look["outfit"]}.')
    if look and look.get("props"):
        parts.append(f'{look["props"]}.')
    if look and look.get("background"):
        parts.append(f'The background behind <Subject1> shows {look["background"]}.')
    return " ".join(parts)


def _image_direction(images, action=""):
    """Keep the supplied choreography. Bind missing labels without imposing a pose on the speaker."""
    action = _direction(action)
    if action:
        missing = [f"<Image{i}> is {description.strip().rstrip('.')}." for i, (_, description, _) in enumerate(images, 1) if f"<Image{i}>" not in action]
        return " ".join([action, *missing])
    verbs = {"prop": "uses", "kept_prop": "uses", "subject": "interacts with", "picture": "shows", "garment": "wears", "background": "stands in front of"}
    parts = []
    for use, verb in verbs.items():
        labels = [f"<Image{i}>" for i, (_, _, kind) in enumerate(images, 1) if kind == use]
        if labels:
            parts.append(f"{verb} {' and '.join(labels)}")
    return f"<Subject1> {', and '.join(parts)}."


def _fatal_cuda_error(error):
    """A failed asynchronous launch can surface again during cleanup. Retrying in this CUDA context cannot work."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if getattr(error, "error_code", None) in (700, 710) or any(
                marker in str(error).lower() for marker in ("illegal memory access", "cudaerrorillegaladdress", "device-side assert triggered")):
            return True
        error = error.__cause__ or error.__context__
    return False


def _thinking_parts(marks, job):
    """Partition this reply's Thinking interval. A held job also has calls from preceding turns."""
    if job is None or "heard" not in marks:
        return {}
    start, end = marks["heard"], marks["said"]
    parts = {}
    for phase, begin, finish, tokens in job.inference_timings():
        if begin < start or finish > end or finish < begin:
            continue  # never assign an interrupted previous reply's token count to the new input
        part = parts.setdefault(phase, {"seconds": 0., "tokens": 0})
        part["seconds"] += finish - begin
        part["tokens"] += tokens
    if parts:
        parts["other"] = {"seconds": max(0., end - start - sum(part["seconds"] for part in parts.values()))}
    return parts


def _face_parts(marks):
    """Split time to the first speaking picture, including the handoff from speech synthesis."""
    timing = marks.get("chunk_timing")
    if not timing or "pixels" not in timing or "first_chunk" not in marks:
        return {}
    parts = {"feed": timing["read"] - marks["voiced"], "turn": timing["acquired"] - timing["read"],
             "decoderState": timing["ready"] - timing["acquired"]}
    stages = timing.get("stages", {})
    parts.update(stages)
    parts["pixels" if stages else "model"] = max(0., timing["pixels"] - timing["ready"] - sum(stages.values()))
    parts["publish"] = marks["first_chunk"] - timing["pixels"]
    return parts


class _BatchPace:
    """A group's first picture pays for several transformer passes. Measure the short gaps inside
    groups separately, so a change in group size or a partial tail cannot multiply that first gap."""

    def __init__(self):
        self.groups = {}  # speech interval -> (first interval, group size), independent of upscaling

    def following(self, index, offset):
        first = index - offset
        for i in range(first, index + 1):
            self.groups[i] = first, offset + 1

    def estimate(self, intervals, gaps):
        index = len(gaps)
        first, size = self.groups.get(index, (index, 1))
        inside = [gap for i, gap in enumerate(gaps, 1) if i in self.groups and self.groups[i][0] != i]
        spacing = sum(inside[-8:]) / len(inside[-8:]) if inside else CHUNK_SECONDS
        # Include the cheap remaining pictures when estimating the cost per chunk, but only
        # charge their actual spacing in the current group. Average over whole groups.
        tail = first + size - 1 - index
        start = max(1, index - 7)
        start = self.groups.get(start, (start, 1))[0]
        chunk = (sum(gaps[start-1:]) + tail * spacing) / (index + tail - start + 1)
        remaining = max(0, intervals - index)
        tail = min(tail, remaining)
        drift = tail * (spacing - CHUNK_SECONDS)
        peak = max(0., drift)
        remaining -= tail
        while remaining:
            count = min(remaining, size)
            # All the transformer work comes before the first picture of each group.
            cost = count * chunk
            peak = max(peak, drift + cost - (count - 1) * min(chunk, spacing) - CHUNK_SECONDS)
            drift += cost - count * CHUNK_SECONDS
            peak = max(peak, drift)
            remaining -= count
        return chunk, peak


class AvatarRun:
    """One avatar run: the session's Vidu S3 Avatar model reading a LiveFeed with a character's portrait, on a thread of its own. It ends when
    the feed is closed (the session ends, another character speaks) or at its longest video (RUN_FRAMES; the session then starts another).
    It holds the session's GPU lock while it works: from its start to its first idle, then from each speech it wakes for."""

    def __init__(self, session, avatar, shape, resolution, look=(), resume=None):
        from shared.utils import live_stream
        # shape: its video's (height, width), KV cache and spatial upsampling, which the runs made in turns share (the model's caches); resolution:
        # the size it is made at ('WxH', the Video Quality's or a share of it); look: the character's garments and background [(path, description,
        # use)], its stream's first references, which its video starts with
        self.session, self.avatar, self.shape, self.resolution, self.look = session, avatar, shape, resolution, look
        self.model_spec = session.face_model()
        self.turn = session.turn  # (shared by the characters' runs and the voice)
        from postprocessing.model_upsampling import SpatialStreamHandoff
        self.spatial_handoff = SpatialStreamHandoff()
        self.resume = resume  # compressed image of the last frame actually drawn before an interruption
        self.warmup = 1 if resume else WARMUP_READS
        self.drained = threading.Event()
        self.refresh_loop = bool(resume)
        self.initial_look = session.looks.get(avatar["id"])
        self.reference_files = dict(enumerate(look, 1))
        self.feed, self.placeholder = live_stream.create_feed(rate=AVATAR_RATE, channels=2, lead=None, turn=self.turn, idle_reads=self.warmup, on_idle=self._on_idle)
        self.feed.listener = self._on_read
        self.feed.on_resume = self._on_resume
        self.idle = False  # waiting for speech (between lines): no read until the next push
        self.stream_id, self.ended, self.error, self.closing = None, threading.Event(), None, False
        self.first_speech_read = None
        self._speaking = False
        self.direction = None  # (text, refs) waiting for the stream (the run starting)
        self.idle_sent = False  # IDLE_PLAN directs the silence after the last line (sent, not replaced since)
        self.pending_idle = None  # listening instructions for the first silent read after the last words
        self.idle_start = None  # the read at whose chunk the model took it
        self.listen_start = 0  # the read from which the avatar listens (its direction a listening one; None: it speaks): the run starts listening
        self.references = {position: {"description": description, "use": "prop" if use == "kept_prop" else use} for position, (_, description, use) in enumerate(look, 1)}  # position of a shown image in the stream -> {"description", "use"} (its look, avatar_show)
        self.run_id, self.recorder, self.line = uuid.uuid4().hex[:8], None, None  # the line being spoken: its transcript entry
        self.spoken, self.line_chunks = 0.0, []
        self._warm_last = self._last_publish = None
        self._warm_chunks, self._speech_chunks = [], collections.deque(maxlen=8)
        self.batches = None
        self.pace_revision = session.pace_revision
        self.line_from, self.line_to = None, None  # stream times of the first words and the end of the last speech chunk read
        self.first_frames = False  # the frames of the line's first words were published (the turn's lag: its face part ends there)
        self.line_marks = None
        self.published_until = -1.0
        self._timed_end = None

    def start(self):
        threading.Thread(target=self._run, name="Avatar run", daemon=True).start()
        threading.Thread(target=self._follow, name="Avatar stream", daemon=True).start()

    def _run(self):
        session, face = self.session, self.session.service.face
        try:
            with self.turn.hold():
                if self.closing:
                    return
                face.load(*self.model_spec)
            if self.closing:
                return
            with session.gpu.holding(self):
                # its warmup listens without blinking: the page keeps those reads as the character's spare loop (replayed back and forth, a blink
                # in them would flutter), the loop of the silence that follows its lines takes over (a blink placed by IDLE_PLAN)
                # a character with a look (garments, a background) puts it on from its first chunk: its video starts from its portrait
                from models.vidu_s3.captions import build_avatar_caption  # (its warmup listens: the caption says it does not speak)
                from PIL import Image
                opening = f"{LISTENING_STILL} {_image_direction(self.look)}" if self.look else LISTENING_STILL
                caption = build_avatar_caption(f"{opening} {_appearance(self.initial_look)}".strip(), len(self.look),
                                               references=[self.references[position] for position in range(1, len(self.look) + 1)] or None,
                                               listening=True, outfit=(self.initial_look or {}).get("outfit"))
                self.seed = random.randint(0, 2**31 - 1)
                first = self.resume or session.rewind_frames.pop(self.avatar["id"], None)
                portrait = io.BytesIO(first) if first else self.avatar["portrait"]
                face.generate(portrait, self.placeholder, caption, self.resolution, self.seed, RUN_FRAMES,
                              *self.shape[1:], size=self.shape[0], references=[Image.open(path).convert("RGB") for path, _, _ in self.look],
                              spatial_handoff=self.spatial_handoff)
        except Exception as error:
            fatal = _fatal_cuda_error(error)
            if fatal or not self.closing:
                self.error = str(error) or type(error).__name__
                tqdm.write("[Avatar] The avatar stopped:\n" + traceback.format_exc())
            if fatal:
                self.error = "CUDA failed. Restart WanGP before starting another session. " + self.error
                session.stop()
        finally:
            try:
                self.feed.close()  # also when the model failed before reading it: its GPU turn goes back to the voice
                self.end_line()
                self.spatial_handoff.release()  # replacement stopped before it could open its upsampler
            finally:
                self.ended.set()  # an update may be waiting with run_lock held
                session.on_run_ended(self)

    def _follow(self):
        """Publishes the run's stream once the model opened it (the page shows its frames from then on)."""
        while not self.ended.is_set():
            if self.feed.stream is not None:
                self.stream_id = self.feed.stream.id
                self.recorder = Recorder(self.session.session_dir / "recordings" / self.run_id, self.feed.stream, AVATAR_RATE, seed=self.seed,
                                         keep=(0, HEAD_SECONDS + self.warmup * CHUNK_SECONDS))  # (its warmup's listening, as the page's spare loop)
                self.feed.stream.on_publish = self._on_publish
                self.feed.stream.viewer_paces = True  # AvatarPlayer schedules timestamps with its own audio clock
                if self.direction is not None:
                    self.instruct(*self.direction)
                self.session.service.publish({"type": "stream", "avatar": self.avatar["id"], "stream": self.stream_id, "head": HEAD_SECONDS})
                return
            time.sleep(0.05)

    def _on_resume(self):
        self.idle = False
        self.session.gpu.hold(self)  # (the voice usually holds it already)

    def _on_idle(self, first, last):
        """The avatar stopped after IDLE_READS reads of silence (it waits for speech, the GPU free): the page loops its last LOOP_READS reads,
        made while it listened, but the first of its silence and of its listening (a read of silence under a speaking direction, the voice
        behind, or of a line cut off, still moves the lips: none of those is looped, the page holds its picture). The page is told in every
        case ("loop": false: the idle animation off, or too few reads of listening, the avatar stopped early for Deepy): its stream's clock
        stops, the next line starts a stretch of its own (its speech waits for its first frame instead of being placed on the old clock, in
        the past: cut). Its GPU work done, the session's GPU lock is given back unless the voice holds it."""
        self.idle = True
        self.session.gpu.free(self)
        self.end_line(spoken=True)
        animate = self.session.store.config()["idle_animation"]  # (without a loop of its own, the page replays the avatar's last one)
        event = {"type": "idle", "avatar": self.avatar["id"], "stream": self.stream_id, "from": HEAD_SECONDS + max(first, last - LOOP_READS + 1) * CHUNK_SECONDS,
                 "to": HEAD_SECONDS + (last + 1) * CHUNK_SECONDS, "loop": False, "animate": animate}
        if self.listen_start is not None and animate:
            blink = self.idle_start + BLINK_READ if self.idle_sent and self.idle_start is not None else None
            first = max(first + 1, self.listen_start + 1, last - LOOP_READS + 1)
            if last - first >= 2:
                event.update({"from": HEAD_SECONDS + first * CHUNK_SECONDS, "loop": True})
                if blink is not None and first < blink < last:
                    event["blink"] = [HEAD_SECONDS + blink * CHUNK_SECONDS, HEAD_SECONDS + (blink + 1) * CHUNK_SECONDS]
        if event["loop"]:
            self.refresh_loop = False
        self.session.service.publish(event)
        self.drained.set()

    def _on_read(self, index, audio, speech):
        """The avatar read its next half second (on its thread): the page plays its speech when the frames of that time are shown."""
        trace(f"avatar read {index} ({speech / AVATAR_RATE:.2f} s of speech)")
        idle = self.pending_idle
        if not speech and idle is not None:
            animate, refs = idle
            self.pending_idle = None
            if animate:
                if self.recorder is not None:
                    self.recorder.listening(HEAD_SECONDS + index * CHUNK_SECONDS, HEAD_SECONDS + (index + IDLE_READS) * CHUNK_SECONDS)
                self.instruct_idle(refs)
                if self.line_chunks and sum(self.line_chunks) > len(self.line_chunks) * CHUNK_SECONDS:
                    self.session.service.publish({"type": "listening", "avatar": self.avatar["id"], "stream": self.stream_id,
                                                  "from": HEAD_SECONDS + index * CHUNK_SECONDS,
                                                  "to": HEAD_SECONDS + (index + IDLE_READS) * CHUNK_SECONDS})
            else:
                self.instruct(LISTENING, refs)
        if index + 1 == self.warmup and not self.resume:
            self.feed.forget_chunks()  # its pace from now on (the warmup's chunks captured graphs)
            # its reads 1-5 listened (the last one takes the line's direction): the page keeps them as its idle loop until a pause makes one
            self.session.service.publish({"type": "spare", "avatar": self.avatar["id"], "stream": self.stream_id, "from": HEAD_SECONDS + CHUNK_SECONDS,
                                          "to": HEAD_SECONDS + (WARMUP_READS - 1) * CHUNK_SECONDS})
        if speech:
            marks = self.line_marks
            if (self.line_from is None and marks is self.session.marks and marks and "voiced" in marks
                    and "input" in marks and "chunk_timing" not in marks and "first_chunk" not in marks):
                self.feed.chunk_timing = marks["chunk_timing"] = {"read": time.perf_counter()}
            probe = marks and marks.get("diagnostic")
            if probe and probe.status == "running" and "timed_end" not in marks:
                from .diagnostics import track
                track(self.feed, probe.chunks, index)
            if self.line is not None:
                if self.line_from is None:
                    self.line_from = HEAD_SECONDS + index * CHUNK_SECONDS
                    with self.session.playback.lock:
                        self.session.playback.lines[self.line["id"]]["start"] = self.line_from
                self.line_to = HEAD_SECONDS + (index + 1) * CHUNK_SECONDS
                offset = index - self.feed.batch_start
                if offset:
                    if self.batches is None:
                        self.batches = _BatchPace()
                    self.batches.following(round((self.line_to - self.line_from) / CHUNK_SECONDS) - 1, offset)
            self._update_lead(speech / AVATAR_RATE)
            self._track_end()
            mono = np.clip(audio[0, :speech] if audio.shape[0] else audio[:speech], -1, 1)
            pcm = (mono * 32767).astype(np.int16).tobytes()
            self.session.service.publish({"type": "audio", "avatar": self.avatar["id"], "stream": self.stream_id, "t": HEAD_SECONDS + index * CHUNK_SECONDS,
                                          "rate": AVATAR_RATE, "pcm": base64.b64encode(pcm).decode("ascii"), "line": self.line["id"] if self.line else None})
            if self.recorder is not None:
                self.recorder.speech(HEAD_SECONDS + index * CHUNK_SECONDS, speech / AVATAR_RATE, pcm)
        if bool(speech) != self._speaking:
            self._speaking = bool(speech)
            self.session.on_speaking(self, self._speaking)

    def _on_publish(self, times):
        """Measure the first speaking picture and update the playback deadline on each following chunk."""
        if times:
            now = time.perf_counter()
            # The upscaler publishes a chunk in pieces on another thread. Measure first picture to first
            # picture in media time, never piece to piece or from a read of the following chunk.
            index = (round(times[-1] * FPS) - 1) // CHUNK_FRAMES  # one portrait frame before the audio
            stamp = HEAD_SECONDS + index * CHUNK_SECONDS
            if 1 <= index < self.warmup - 2 and (self._warm_last is None or index > self._warm_last[0]):
                if self._warm_last is not None:
                    self._warm_chunks.append((now - self._warm_last[1]) / (index - self._warm_last[0]))
                self._warm_last = index, now
            if (self.line_from is not None and self.line_from <= stamp < self.line_to
                    and (self._last_publish is None or stamp > self._last_publish[1])):
                if self._last_publish is not None:
                    previous, last = self._last_publish
                    elapsed = (now - previous) * CHUNK_SECONDS / (stamp - last)
                    self.line_chunks.append(elapsed)
                    i = len(self.line_chunks)
                    first, size = self.batches.groups.get(i, (i, 1)) if self.batches else (i, 1)
                    if first + size - 1 == i:
                        # Keep only completed groups in the next reply's history.
                        self._speech_chunks.extend([sum(self.line_chunks[-size:]) / size] * size)
                else:
                    self._first_publish = now
                self._last_publish = now, stamp
                probe = self.line_marks and self.line_marks.get("diagnostic")
                if probe and probe.status == "running":
                    probe.publications.append(now)
                self._send_lead(stamp - self.line_from, now - self._first_publish)
            self.published_at = now
            self.published_until = times[-1]
        if not self.first_frames and self.line_from is not None and times and times[-1] >= self.line_from:
            self.first_frames = True
            trace(f"first frames of the line ({times[-1]:.2f} s)")
            marks = self.line_marks
            if marks is not None and marks is self.session.marks and "input" in marks and "first_chunk" not in marks:
                marks["first_chunk"] = now
                tqdm.write(f"[Avatar] Input to first speaking video chunk: {now - marks['input']:.2f} s (before playback buffering)")
                self.session.mark_answer(marks, self.initial_lead, self.stream_id, self.line_from)
        if times:
            self._report_end()

    def finish_speech(self, seconds):
        self.line_duration = seconds
        self._track_end()

    def _track_end(self):
        # Zonos can finish before or after the final audio read. Use the actual padded
        # video boundary and retain it across asynchronous frame delivery.
        marks = self.line_marks
        if (marks is None or "input" not in marks or "timed_end" in marks or self.line_from is None
                or not self.line_duration or self.spoken + 1e-6 < self.line_duration):
            return
        marks["timed_end"] = True
        self._timed_end = self.line_from, self.line_to, self.line_duration, marks
        self._report_end()

    def _report_end(self):
        pending = self._timed_end
        if pending is None or self.published_until < pending[1] - 1.5 / FPS:
            return
        self._timed_end = None
        start, end, seconds, marks = pending
        if self.published_until < end:
            self.session.service.publish({"type": "speech_end", "stream": self.stream_id, "from": start, "to": end,
                                          "seconds": seconds, "published": self.published_at})
        if marks.get("diagnostic"):
            from .diagnostics import complete
            complete(marks)

    def _lead_seconds(self, remaining, chunk):
        # A long greeting can fall far behind. When we have more history than the reply needs,
        # cap inherited lateness at the sum of the worst overruns for that many chunks.
        # A partial final chunk still takes a full pass. The first chunk is already here.
        count = max(0, math.ceil(remaining / CHUNK_SECONDS - 1e-8))
        drift = count * max(0., chunk - CHUNK_SECONDS)
        allowance = min(self.session.lateness, drift + CHUNK_SECONDS)
        if not count:
            return LEAD_MARGIN
        if len(self._speech_chunks) >= 4 and count < len(self._speech_chunks):
            slowest = sorted(self._speech_chunks, reverse=True)[:count]
            allowance = min(allowance, sum(max(0., interval - CHUNK_SECONDS) for interval in slowest))
        return round(max(drift, allowance) + LEAD_MARGIN, 2)

    def _update_lead(self, spoken):
        first = self.spoken == 0.0
        self.spoken += spoken
        if first and self.line is not None:
            self._send_lead()

    def _send_lead(self, media=0., elapsed=None):
        """One deadline relative to the first speaking picture. Replace a prediction with
        measured elapsed time as each chunk arrives. The player commits it only once."""
        line = self.line
        if line is None:
            return
        if self.line_chunks:
            # React to the current line even when earlier lines ran at a different speed.
            work = self.line_chunks[-8:]
        elif self._speech_chunks:
            work = list(self._speech_chunks)
        else:
            warm = sorted(self._warm_chunks)
            work = [warm[len(warm) // 2]] if warm else [CHUNK_SECONDS]
        if len(work) >= 4:
            limit = max(1.5, 3 * sorted(work)[len(work) // 2])
            work = [t for t in work if t <= limit]  # charge an isolated stall once, never once per future chunk
        chunk = sum(work) / len(work)
        duration = self.line_duration
        if duration is None:
            rate = self.session.speech_rates.get(self.avatar["voice"], SPEECH_RATE)
            # Allow one chunk for uncertainty in the text estimate until synthesis ends.
            duration = len(line["text"]) / rate
            if self.avatar["voice"] not in self.session.speech_rates:
                # The cold rate models continuous speech. Allow for internal pauses until
                # the voice has a measured rate (which already includes its pauses).
                duration += .3 * len(re.findall(r"[.,!?;:…—]+\s+", line["text"]))
            duration = max(duration + CHUNK_SECONDS, self.spoken + self.feed.pending_seconds)
        remaining = duration - media - CHUNK_SECONDS
        intervals = max(0, math.ceil(duration / CHUNK_SECONDS - 1e-8) - 1)
        drift = max(0., chunk - CHUNK_SECONDS) * max(0, math.ceil(remaining / CHUNK_SECONDS - 1e-8))
        if self.batches and self.line_chunks:
            chunk, drift = self.batches.estimate(intervals, self.line_chunks)
        projected = round(max(LEAD_MARGIN, (elapsed or 0.) - media + drift + LEAD_MARGIN), 2)
        # Until synthesis ends a speaking-rate error grows with the length of the
        # line. Budget 8% (at most three extra bursts), paying only the time by
        # which each burst misses real time. Drop this as soon as the length is known.
        reserve = 0. if self.line_duration is not None else round(min(3., .08 * intervals) * max(0., chunk - CHUNK_SECONDS), 2)
        if elapsed is None:
            lead = self._lead_seconds(remaining, chunk)
            self._initial_prediction = lead
            self.initial_lead = round(lead + reserve, 2)
            # On fixed streaming profiles a fast warmup is not evidence that speech runs
            # in real time. Allow a second picture burst to correct an optimistic estimate.
            event = {"from": self.line_from, "refresh_loop": self.refresh_loop, "measure": self.model_spec[2] in (2, 4, 5) and remaining > 0}
        else:
            # Credit video already buffered, including time spent waiting behind another line.
            # Inherited jitter is a budget for the entire line, not a fresh delay every chunk.
            lead = projected
            if remaining > 0:
                lead = max(lead, min(self._initial_prediction, self._lead_seconds(duration - CHUNK_SECONDS, chunk)))
            if abs(lead + reserve - self.lead) < .02 and self._forecast == (intervals, projected, reserve):
                return
            event = {"revise": self.line_from}
        lead = round(lead + reserve, 2)
        self._forecast = intervals, projected, reserve
        self.lead = lead
        self.session.service.publish({"type": "lead", "avatar": self.avatar["id"], "stream": self.stream_id,
                                      "line": self.line["id"] if self.line else None, "lead": lead, "chunk": round(chunk, 3), "intervals": intervals,
                                      "minimum": projected, "reserve": reserve, **event})

    def _line_lateness(self):
        """Peak deficit between consecutive speech publications. No setup, pause or prior line enters this sample."""
        chunks = self.line_chunks
        typical = sorted(chunks)[len(chunks) // 2] if chunks else 0.0
        peak = total = 0.0
        for chunk in chunks:
            if not self.batches and chunk > max(3 * typical, 1.5):  # a stall once (graphs captured after the VRAM changed): the page starts a stretch after it,
                continue  # and the next lines would wait for it in vain (a 5.8 s stall held the next lines 4.1, 2.9, 2.0 s back on a 24 GB card)
            total = max(0.0, total + chunk - CHUNK_SECONDS)
            peak = max(peak, total)
        return peak

    def begin_line(self, entry, marks):
        """Start recording a line and reset the timing of its first picture."""
        self.end_line()
        if self.pace_revision != self.session.pace_revision:
            self.pace_revision = self.session.pace_revision
            self._warm_chunks.clear()
            self._speech_chunks.clear()
        self.line_marks = marks  # a late publication from an interrupted line cannot time the next reply
        self.line, self.spoken, self.line_chunks, self.line_from, self.line_to, self.first_frames = entry, 0.0, [], None, None, False
        self._last_publish = None
        self.line_duration = None
        self.batches = None

    def end_line(self, spoken=False):
        """The line spoken ends: its clip (the stream times of its speech) joins the conversation's, for replay. spoken: only once its speech
        was read (the avatar idles on the silence before a line's first words, at the end of its warmup: the line goes on)."""
        if spoken and (self.recorder is None or not self.recorder.speaking()):
            return
        entry, self.line = self.line, None
        current = self.pace_revision == self.session.pace_revision
        if current and entry is not None and len(self.line_chunks) > 2:  # the bursts' lateness, for the next lines' delay (a slow line counts, then fades)
            self.session.lateness = max(self._line_lateness(), 0.7 * self.session.lateness)
        window = None if entry is None or self.recorder is None else self.recorder.close_line()
        if window is not None:
            clip = {"id": entry["id"], "avatar": self.avatar["id"], "run": self.run_id, "from": window[0], "to": window[1], "text": entry["text"], "time": entry["time"]}
            if self.avatar.get("voice") and self.avatar["voice"] != "sample":
                clip["voice_preset"] = self.avatar["voice"]
            self.session.add_clip(clip)
            self.session.playback.generated(entry["id"], self.recorder, window[1])
            if current and self.spoken > 1.0:  # the voice's speaking rate, for the next lines' playout delay
                rates, voice = self.session.speech_rates, self.avatar["voice"]
                rates[voice] = 0.5 * rates.get(voice, SPEECH_RATE) + 0.5 * len(entry["text"]) / self.spoken

    def instruct_idle(self, refs=()):
        """The silence after a line, directed read by read from the next one (IDLE_PLAN); False before the stream exists."""
        stream = self.feed.stream
        if stream is None or self.ended.is_set():
            return False
        self.direction = (LISTENING, tuple(refs))
        self.idle_sent, self.idle_start = True, None
        stream.on_take = self._taken
        stream.instruct([{"text": self._caption(text, refs, seconds, listening=True), "seconds": seconds, "refs": list(refs), "clear_refs": not refs, "idle": True, "listening": True} for text, seconds in IDLE_PLAN])
        return True

    def _taken(self, batches):
        """The model took instructions after its last read (on its thread): the newest batch directs it from that read's chunk."""
        newest, read = batches[-1][0], self.feed.reads - 1
        self.idle_start = read if newest.get("idle") else None
        self.listen_start = read if newest.get("listening") else None

    def instruct(self, text, refs=()):
        """The avatar's direction from its next chunk on (kept until its stream exists, while the run starts)."""
        self.pending_idle = None
        self.idle_sent = False
        self.direction = (text, tuple(refs))
        stream = self.feed.stream
        if stream is not None and not self.ended.is_set():
            stream.on_take = self._taken
            listening = text in (LISTENING, LISTENING_SILENT, LISTENING_STILL)
            stream.instruct([{"text": self._caption(text, refs, DIRECTION_SECONDS, listening), "seconds": DIRECTION_SECONDS, "refs": list(refs), "clear_refs": not refs, "listening": listening}])

    def _caption(self, text, refs, seconds, listening=False, look=None):
        """Use the same wardrobe when encoding directions in advance, speaking and listening."""
        from models.vidu_s3.captions import build_avatar_caption
        if look is None:
            look = self.session.looks.get(self.avatar["id"], {})
        if listening:
            text = f"{text} {_appearance(look)}".strip()
        references = [self.references.get(ref) for ref in refs]
        return build_avatar_caption(text, len(refs), seconds, continuing=True, references=references if None not in references else None,
                                    listening=listening, outfit=look.get("outfit"))

    def end(self):
        self.closing = True
        self.feed.finish()


class LiveSession:
    def __init__(self, service, mode, avatars, conversation_id, replay=None):
        from shared.utils import live_stream
        self.service, self.mode, self.avatars = service, mode, avatars
        self.by_name = {avatar["name"].lower(): avatar for avatar in avatars}
        self.store, self.plugin = service.store, service.plugin
        self.cast_ids = [avatar["id"] for avatar in avatars]
        self.conversation_id = conversation_id
        self.session_dir = self.store.conversation_dir(conversation_id)  # its transcript, clips, recordings and uploads
        self.deepy_dir = self.store.deepy_dir(conversation_id)
        self.resumed = (self.deepy_dir / "session.json").is_file()
        from shared.deepy.config import get_deepy_runtime_config
        from shared.remote_llm.config import is_remote_engine, resolve_role_engine
        config = self.store.config()
        self.engine_setting = config["deepy_engine"]
        self.engine = avatar_engine(config)
        self.remote = self.engine is None and is_remote_engine(resolve_role_engine(get_deepy_runtime_config(), "deepy"))
        self.keep_models = False  # normal End Session and switching keep the models, failures release them
        self.unload_video = False
        self.ready = False  # the session spoke or listened once: everything is loaded
        self.alive, self.stopping, self.finished = True, threading.Event(), threading.Event()
        self.last_user_text = ""
        self.media = {}  # what the user shared: gallery id -> path
        self.showing = {}  # avatar id -> the direction of its last show, kept for its next line
        self.table = self.store.table(conversation_id)  # avatar id -> the media its character put on its table for the user (put_on_table)
        self.looks = self.store.looks(conversation_id)  # each speaker's outfit, setting and any persistent image references
        self.inbox = queue.Queue()
        self.job = self.run = None  # self.run: the run of the character speaking, or who spoke last
        # every character's run, kept between its lines (its video and its cache go on where they were: no warmup when it speaks again);
        # they share one GPU turn with the voice, the model making their chunks in turns
        self.runs = {}
        self.turn = live_stream.GpuTurn()
        self.workspace = None
        self.speaking_avatar = None
        self.transcript = collections.deque(self.store.transcript(conversation_id), maxlen=200)
        self.clips = self.store.clips(conversation_id)
        self.line_seconds = {}  # line id -> the seconds of its speech (line_audio events), in the snapshot: a page that reconnected lost the events
        self.reset_pacing()
        self.failures = 0
        self.marks = {}
        self.user_turn = 0
        self.refs = {}  # avatar id -> reference positions of its current run (show)
        self._after_say = False  # Deepy goes on after lines said (its turn ends, or it does what they announced): the status stays "listening"
        self._job_said = False  # Deepy's turn said lines: the plain text it ends the turn with is not spoken
        self._turn_running = False  # Deepy works on a turn (its job is held between turns: the next one is a steering message)
        self._silence = None  # (group) the timer of a silent user's request
        self.paused = False  # Pause: no line is said and a group does not talk on its own until resume() or the user's words; models stay loaded
        self._go_on = False  # (group) resumed: a listen waiting returns at once, the characters go on
        self._typed_at = 0.0  # (group) when the user last typed or held Talk: the silence counts from then
        self._speech_done = threading.Event()
        self._speech_done.set()
        self._interrupt = threading.Event()
        self.playback = Playback(self)
        self.replay_request = replay
        self.rewind_history, self.rewind_frames = None, {}
        if not self.resumed and self.store.conversation_info(conversation_id).get("rewind"):
            # Never replay a discarded tool call. Start from the retained visible chat on the next real input.
            self.rewind_history = "\n".join(f"{e['name']}: {e['text']}" for e in self.transcript
                                            if e["role"] != "media" and (not replay or e["id"] != replay["id"]))[-16000:]
            for aid in self.cast_ids:
                frame = self.playback.photos.restored_frame(aid)
                if frame:
                    self.rewind_frames[aid] = frame
        self._job_lock = threading.Lock()
        self._warming = threading.Lock()  # held while the cast warms up at launch: the first lines wait for it
        self._run_revision = 0
        # avatar_say calls Deepy wrote together in one answer (a batch) run one after the other before it reads their results: each call's
        # "running" event says whether Deepy thought since the previous one (_follow_job); a call of the batch after one that returned the
        # user's words is cancelled (_unread_reply)
        self._calls, self._call_seq, self._call_used, self._call_batched, self._thought, self._unread_reply = threading.Condition(), 0, 0, False, True, False
        self._call_ids = set()
        self._tool, self._superseded = None, set()  # the tool Deepy runs now (its events), the jobs cancelled for a new request
        self.gpu = GpuHolds(self.plugin.deepy, lambda: service.face.make_room(self.engine))

    # ------------------------------------------------------------------------------------------------------------------------ state

    def describe(self):
        return {"mode": self.mode, "cast": self.cast_ids, "alive": self.alive, "ready": self.ready, "resumed": self.resumed, "conversation": self.conversation_id, "clips": self.clips[-200:],
                "streams": {avatar: run.stream_id for avatar, run in list(self.runs.items()) if run.stream_id is not None and not run.ended.is_set()},
                "speaking": self.speaking_avatar, "transcript": list(self.transcript), "table": self.table_view(), "line_seconds": dict(self.line_seconds), "paused": self.paused}

    def table_view(self):
        return {avatar: [{key: item[key] for key in ("key", "kind", "name")} for item in items] for avatar, items in self.table.items()}

    def put_on_table(self, speaker, media, clear=False):
        """The "table" action: media [(path, kind)] put on the virtual table below the speaker's card (the user opens, plays and keeps them);
        a character keeps its last TABLE_ITEMS."""
        avatar = self.by_name.get(str(speaker or "").strip().lower()) or self._addressed()
        new = {os.path.normcase(path) for path, _ in media}
        items = [] if clear else [item for item in self.table.get(avatar["id"], []) if os.path.normcase(item["path"]) not in new]
        delivered = [{"key": uuid.uuid4().hex[:10], "path": str(path), "kind": kind, "name": Path(path).name} for path, kind in media]
        self.table[avatar["id"]] = (items + delivered)[-TABLE_ITEMS:]
        entry = self.store.save_table(self.conversation_id, self.table, avatar, delivered)
        if entry:
            self.transcript.append(entry)
            self.service.publish({"type": "transcript", **entry})
        self.service.publish({"type": "table", "avatar": avatar["id"], "items": self.table_view()[avatar["id"]]})
        return {"status": "done", "note": f"On {avatar['name']}'s table, in front of the user, who can open, play and keep them. Go on with avatar_say."}

    def status(self, phase, text=""):
        self.ready = self.ready or phase in ("speaking", "listening", "hearing")  # launched: the page's start card goes
        if self.paused and phase in ("listening", "thinking", "speaking"):  # (Deepy may still end its turn: the page says paused)
            phase, text = "paused", ""
        self.service.publish({"type": "status", "phase": phase, "text": text})

    def say_line(self, role, name, text, avatar=None, recording=None, media=()):
        """recording: the audio file of the user's spoken words, kept with the conversation (voices/<entry id>.<suffix>) for its export."""
        entry = {"id": uuid.uuid4().hex[:10], "role": role, "name": name, "text": text, "avatar": avatar, "time": time.time()}
        if recording is not None:
            target = self.session_dir / "voices" / f"{entry['id']}{Path(recording).suffix.lower()}"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(recording, target)
            entry["voice"] = f"voices/{target.name}"
        if role == "user":
            uploads = [{"file": Path(item["path"]).name, **{key: item[key] for key in ("id", "kind", "name")}} for item in media]
            snapshot = {"id": entry["id"], "looks": self.looks, "table": self.table, "uploads": uploads}
            if uploads:
                snapshot["caption"] = text
                entry["text"] = text or "(shared " + ", ".join(item["name"] for item in media) + ")"
            self.store.append(self.conversation_id, "before.jsonl", snapshot)
        self.transcript.append(entry)
        self.store.append(self.conversation_id, "transcript.jsonl", entry)
        self.service.publish({"type": "transcript", **entry})
        return entry

    def add_clip(self, clip):
        with self.playback.lock:
            if self.playback.trim(clip):
                self.clips.append(clip)
                self.store.append(self.conversation_id, "clips.jsonl", clip)
                self.service.publish({"type": "clip", **clip})

    def deepy_status(self, text="", progress=None):
        """Deepy's line of the status bar: what it does, and the progress of a generation it runs."""
        text = re.sub(r"^(Preparing Request for )?Avatar: Say\b.*", "Speaking through the avatar", str(text or ""))
        text = re.sub(r"^(Preparing Request for )?Avatar: Show\b.*", "Handing images to the avatar", text)
        text = re.sub(r"^(Preparing Request for )?Avatar: (Listen|Table)\b.*", "", text)
        self.service.publish({"type": "deepy", "text": text, "progress": progress})

    # ------------------------------------------------------------------------------------------------------------------------ lifecycle

    def start(self):
        threading.Thread(target=self._main, name="Avatar session", daemon=True).start()

    def _settings(self):
        """What this session runs with, kept in its conversation (store.note_session) for the metadata of its exported video."""
        from shared.deepy.config import get_deepy_runtime_config
        from shared.remote_llm.config import resolve_role_engine
        config = self.store.config()
        model_type, encoder, profile, options = face_spec(config, self.service.render_config)
        made, upsampling = render_plan(config, self.service.render_config)
        deepy = get_deepy_runtime_config()
        if self.engine is not None:
            deepy = self.engine.apply(deepy)
        return {"started": datetime.datetime.now().isoformat(timespec="seconds"), "avatar_model": model_type, "refinement": options["refinement"],
                "text_encoder": TEXT_ENCODERS["w4a8" if encoder else "int8"][0], "voice_weights": voice_weights(config, self.plugin.server_config),
                "memory_profile": profile, "video_quality": RESOLUTIONS[config["resolution"]], "made_at": made, "upsampling": upsampling or None,
                "upscaler": config["upscaler"], "rendering": config["upscaling"],
                "kv_cache": video_kv_cache(config, self.service.render_config), "idle_kv": idle_cache_modes(config, self.service.render_config),
                "idle_animation": config["idle_animation"],
                "deepy": resolve_role_engine(deepy, "deepy"), **({} if self.remote else {"deepy_quantization": deepy.get("prompt_enhancer_quantization"),
                "deepy_context_tokens": deepy.get("deepy_context_tokens"), "deepy_speculative_decoding": deepy.get("prompt_enhancer_speculative_decoding")})}

    def _main(self):
        try:
            self.store.note_session(self.conversation_id, self._settings())
            with self.gpu.holding("start"):  # no generation starts meanwhile: the models loaded beside (an idle model of the queue) leave
                self.plugin.hold_main_profile(GUEST_PROFILE, keep=OWN_MODELS)
            self.status("loading", "Loading the voice and the ears")
            self.service.voice.load(lambda text: self.status("loading", text), weights=voice_weights(self.store.config(), self.plugin.server_config))
            self.service.ears.load()
            if self.stopping.is_set():
                return
            self.status("loading", "Waking up Deepy")
            with self._warming:
                if self.rewind_history is None:
                    self._start_job(self._opening_request())
                self._warm_cast()
                if self.rewind_history is not None and not self.stopping.is_set():
                    if self.replay_request:
                        self.user_input(self.replay_request["text"], self.replay_request["media"], source="replay")
                    else:
                        self.status("listening", "")
            if not self.ready and self.service.status["phase"] == "loading":
                self.status("loading", self._launch_left())
            self.stopping.wait()
        except Exception as error:
            tqdm.write("[Avatar] The session could not start:\n" + traceback.format_exc())
            self.keep_models = False
            self.service.publish({"type": "error", "text": f"The session could not start: {error}"})
        finally:
            try:
                self._shutdown()
            finally:
                self.finished.set()

    def _opening_request(self):
        config = self.store.config()
        user = config.get("user_name") or "the user"
        brief = cast_brief(self.avatars, user, config.get("user_about", ""))
        today = datetime.datetime.now().strftime("%A %d %B %Y, %H:%M")
        if self.resumed:
            start = (f"{user} is back for a new session ({today}). Greet them again briefly in character with avatar_say, and you may mention what you "
                     "talked about last time. If the last session ended before you did something you had announced (an image to make or show, "
                     "something to look up), say so in your greeting and do it now, then speak again when it is done.")
        elif len(self.avatars) == 1:
            start = f"The session starts now ({today}). Greet {user} and introduce yourself in character with avatar_say, in one or two short sentences."
        else:
            start = f"The session starts now ({today}). The characters greet {user} and introduce themselves briefly, one line each, in one avatar_say call."
        if self._shared_memory():
            others = [avatar["name"] for avatar in self.store.avatars() if avatar["id"] not in self.cast_ids]
            start += (f" Your notes in @memory may name the other characters of this app ({', '.join(others)}): they are characters {user} also talks with, "
                      f"not people from {user}'s life.") + ("" if self.resumed else f" If the notes tell you about {user}, greet them as someone you know.")
        return f"{brief}\n{start}"

    def _start_job(self, request):
        """Deepy's next turn: a steering message to the session's job, held open between turns (no return to the user's own Deepy conversation,
        no re-reading of this one), or the job itself the first time (and after a cancelled one)."""
        self._rest_avatar()
        if self.rewind_history is not None:
            config = self.store.config()
            brief = cast_brief(self.avatars, config.get("user_name") or "the user", config.get("user_about", ""))
            request = (f"{brief}\nEarlier dialogue for context only. These requests have already been answered.\n{self.rewind_history}"
                       f"\nContinue directly without another greeting. Here is the user's new request.\n{request}")
            self.rewind_history = None
        self._job_said = self._after_say = False
        with self._job_lock:
            self._turn_running = True
            if self.job is not None and not self.job.done() and not self.job.yield_requested.is_set():
                self.job.steer(request)
                return
        avatar = self.avatars[0]
        assistant = ({"name": avatar["name"], "persona": avatar["personality"]} if len(self.avatars) == 1 else
                     {"name": " & ".join(a["name"] for a in self.avatars), "persona": "You voice several characters, each with the personality described in the conversation."})
        title = " & ".join(a["name"] for a in self.avatars)
        # the cast's own workspace (its media in the plugin's folder): the same for every session of the cast, a fresh start included
        folder = self.store.media / self.store.cast_key(self.cast_ids)
        workspace = self.plugin.deepy.ensure_workspace(f"Avatar · {title}", str(folder))
        references = self.playback.photos.attachments(folder)
        if self.replay_request:
            references.extend(item["path"] for item in self.replay_request["media"])
            self.replay_request = None
        shared_memory = self._shared_memory()
        with self._job_lock:
            self.job = self.plugin.deepy.run(request, media=references, session_dir=self.deepy_dir, workspace=workspace, title=f"Avatar - {title}",
                                             instructions=INSTRUCTIONS + (MEMORY_RULES if shared_memory else ""), assistant=assistant, thinking=THINKING,
                                             beside_generation=True, shared_memory=shared_memory, hold=True, engine=self.engine, yield_on_request=True)
            job = self.job
        threading.Thread(target=self._follow_job, args=(job,), name="Avatar Deepy job", daemon=True).start()
        deadline = time.monotonic() + 60
        while self.workspace is None and time.monotonic() < deadline and not self.stopping.is_set() and not job._done.is_set():
            time.sleep(0.05)

    def _shared_memory(self):
        """Deepy's @memory for the characters (the Memory setting): the plugin's notes folder, the user's Deepy shared notes (while shared memory
        is on in Configuration > Deepy > Memory) or none. Each conversation keeps its own notes anyway (its session memory)."""
        from shared.deepy import memory
        choice = self.store.config()["memory"]
        if choice == "avatars":
            return str(self.store.memory)
        return choice == "deepy" and memory.shared_enabled()

    def _follow_job(self, job):
        played = False
        try:
            for event in job.events():
                if event.kind in ("status", "stats", "tool", "started"):
                    trace(f"deepy {event.kind}: {str(event.data)[:140]}")
                if event.kind == "started":
                    self.workspace = event.data.get("workspace_id")
                elif event.kind == "output" and event.data.get("path"):
                    path = Path(event.data["path"]).resolve()
                    if path.is_file():
                        stat = path.stat()
                        self.store.append(self.conversation_id, "outputs.jsonl", dict(path=str(path), time=time.time(), size=stat.st_size, mtime=stat.st_mtime_ns))
                elif event.kind == "status" and event.data:
                    kind, text = event.data.get("kind", ""), event.data.get("text", "")
                    if not self._after_say and self._speech_done.is_set():
                        if kind in ("loading", "starting") and DEEPY_LOADING.match(text):  # (not "Finalizing request...": the turn ends)
                            self.status("waking", text)
                        elif kind == "thinking" and self.ready:
                            self.status("thinking", text)
                        elif kind == "thinking" and self.service.status["phase"] == "waking":  # Deepy loaded at launch: what is left
                            self.status("loading", self._launch_left())
                    if kind == "thinking":
                        self._thought = True
                    self.deepy_status(event.data.get("text", ""), event.data.get("progress"))
                elif event.kind == "progress" and event.data is not None:  # a generation it runs
                    update = event.data
                    steps = f" {update.current_step}/{update.total_steps}" if update.total_steps else ""
                    self.deepy_status(f"{update.status}{steps}", update.progress)
                elif event.kind == "tool" and event.data and event.data.get("status") == "running":
                    self._tool = event.data.get("name")
                    if self._tool not in ("avatar_say", "avatar_show", "avatar_photos", "avatar_listen") and self._after_say:  # it does what its lines announced
                        self._after_say = False
                        self.status("thinking", "")
                    self._call_started(event.data)
                    self.deepy_status(event.data.get("status_text") or event.data.get("label", ""))
                elif event.kind == "stats" and event.data:
                    self.service.publish({"type": "deepy_stats", "text": event.data.get("text", "")})
                elif event.kind == "tool" and event.data and event.data.get("status") == "error":
                    self._tool = None  # (Deepy reads the error and tries again: the console has it, the page shows no alarm for it)
                    tqdm.write(f"[Avatar] Deepy's tool {event.data.get('name', '')} failed: {event.data.get('error', '')}")
                if event.kind == "tool" and event.data and event.data.get("status") in ("done", "cancelled", "interrupted"):
                    self._tool = None
                if event.kind == "turn":
                    self._turn_end(job, (event.data or {}).get("reply", ""))
            result = job.result()
            if result.status == "error" and not self.stopping.is_set():
                tqdm.write(f"[Avatar] Deepy's job ended with an error: {result.error}")
                self.service.publish({"type": "error", "text": f"Deepy: {result.error}"})
        except Exception as error:
            if not self.stopping.is_set():
                self.service.publish({"type": "error", "text": f"Deepy stopped: {error}"})
        finally:  # the job ended (the session, a cancellation or a failure)
            self.deepy_status()
            pending = []
            with self._job_lock:
                if self.job is job:
                    self.job, self._turn_running = None, False
                    pending = self._pending()
            self._after_say = False
            if self.stopping.is_set() or job in self._superseded:
                pass
            elif pending:  # the user spoke as it ended: their words start a new job
                self.status("thinking", "")
                threading.Thread(target=self._start_job, args=(self._request(pending),), daemon=True).start()
            else:
                self.status("listening", "")

    def _pending(self):
        """The user's words waiting in the inbox (under the job lock)."""
        pending = []
        while (message := self._take_message()) is not None or not self.inbox.empty():
            pending += [message] if message else []
        return pending

    def _turn_end(self, job, reply):
        """Deepy ended a turn (its job stays open): a plain-text reply is spoken if the turn said nothing, then the user's words given meanwhile
        start the next turn, or the characters listen."""
        from shared.deepy.controller import ASSISTANT_CRASHED
        stopping = self.stopping.is_set()
        if reply.startswith(ASSISTANT_CRASHED):  # Deepy failed: its error is shown, not spoken by the character
            tqdm.write(f"[Avatar] Deepy's turn failed: {reply[len(ASSISTANT_CRASHED):]}")
            self.service.publish({"type": "error", "text": f"Deepy failed: {reply[len(ASSISTANT_CRASHED):]}"})
            reply = ""
        lines, shows = written_calls(reply)
        if not stopping:
            for show in shows:
                show["speaker"] = show["speaker"] or (lines or [{}])[0].get("speaker", "")
                tqdm.write(f"[Avatar] Deepy wrote its 'show' call as text: {self.plugin.avatar_show(**show)}")
        prose = self._prose_lines(reply) if reply and not lines and not self._job_said else []
        played = not stopping and bool(lines or prose)
        if played and not self.remote:  # Deepy out of VRAM at once (back from reserved RAM at its next turn): the avatar finds its VRAM in one go
            self.plugin.deepy.release_vram(timeout=10, beside_generation=True, job=job)  # (its held job stays open between turns)
        if not stopping and lines:  # Deepy wrote its say call as text: played as if called
            tqdm.write("[Avatar] Deepy wrote its 'say' call as text: playing its lines")
            threading.Thread(target=self._play_written, args=(lines,), daemon=True).start()
        elif not stopping and prose:  # Deepy answered in plain text: a short reply is spoken by the first character
            tqdm.write("[Avatar] Deepy ended its turn without 'say': speaking its short reply")
            threading.Thread(target=self._play_written, args=(prose,), daemon=True).start()
        self.deepy_status()
        with self._job_lock:  # (user_input decides under the lock: words given while the turn ended are never lost)
            self._turn_running = False
            pending = self._pending() if self.job is job and not stopping else []
            self._turn_running = bool(pending)
        self._after_say = False
        if stopping or job in self._superseded:
            return
        if pending:  # the user spoke while the turn ended: their words start the next one
            self.status("thinking", "")
            threading.Thread(target=self._start_job, args=(self._request(pending),), daemon=True).start()
        else:
            if not played:  # a played reply says it listens once spoken
                self.status("listening", "")
            self._wait_silence()

    def _request(self, messages):
        """The request of a new turn from the user's words (and the media they shared) given while Deepy's previous turn ended."""
        text = " ".join(message["user"] for message in messages if message.get("user"))
        media = [item for message in messages for item in message.get("media", ())]
        request = text or "I shared a file with you."
        for message in messages:
            if message.get("playback"):
                request += "\n" + message["playback"]
        if media:
            request += "\nShared media: " + ", ".join(f"{item['id']} ({item['kind']}, {item['name']})" for item in media)
        return f"{request}\n\n({messages[-1]['note']})"

    def _wait_silence(self, delay=None):
        """A group conversation goes on while the user stays silent: after a silence (or delay), a new request lets the characters talk
        together. Not while paused."""
        silence = SILENCE_SECONDS[self.mode]
        if silence is None or self.paused:
            return
        def go_on():
            with self._job_lock:
                if self._turn_running or self.stopping.is_set() or self._silence is not timer or not self.inbox.empty() or self.paused:
                    return
                if self.playback.viewers:
                    return  # The last player to finish starts a fresh silence timer.
                self._turn_running, self._go_on = True, False
            note = self.playback.photos.take_note()
            self._start_job(f"(The user said nothing for {int(silence)} seconds: let the characters talk to each other, briefly, then end your turn.{note})")
        timer = self._silence = threading.Timer(silence if delay is None else delay, go_on)
        timer.daemon = True
        timer.start()

    def user_typing(self):
        """The user types, or holds Talk: a group's silence (after which its characters talk on their own) starts again from now."""
        self._typed_at = time.monotonic()
        if self._silence is not None and not self._turn_running and not self.paused:
            self._wait_silence()  # (a new timer: the pending one sees it is no longer the session's and does nothing)

    def pause(self):
        """Pause the browser clock. Finish generating the current line, then wait between lines."""
        if self.paused or self.stopping.is_set():
            return
        self.paused, self._silence, self._go_on = True, None, False
        self.service.publish({"type": "paused", "paused": True})
        self.status("paused", "")

    def _wait_resumed(self):
        """While paused (between lines): WanGP's GPU given back. False when the session stops or the user's words came."""
        if not self.paused:
            return True
        self.gpu.free("speech")
        while self.paused and not self.stopping.is_set() and not self._interrupted():
            time.sleep(0.1)
        self.gpu.hold("speech")
        return not self.stopping.is_set() and not self._interrupted()

    def resume(self):
        """The conversation goes on after a pause: the characters listen (one character), or talk together at once (a group)."""
        if not self.paused or self.stopping.is_set():
            return
        self.paused = False
        self.service.publish({"type": "paused", "paused": False})
        self.status("listening", "")
        if SILENCE_SECONDS[self.mode] is not None:
            self._go_on = not self.playback.viewers
            self._wait_silence(0.5 if self._go_on else None)

    def stop(self):
        if self.stopping.is_set():
            return
        self.stopping.set()
        self.inbox.put(None)
        self._interrupt.set()

    def _shutdown(self):
        from shared import diagnostics
        diagnostics.end_session("Avatar", self.plugin.deepy._service._session)
        self.alive = False
        self.status("ending", "Ending the session")
        with self._job_lock:
            job = self.job
        if job is not None:  # a turn under way ends (its say returns "stopped"), then the held job: the user's conversation comes back
            deadline = time.monotonic() + 20
            while self._turn_running and not job.done() and time.monotonic() < deadline:
                time.sleep(0.1)
            job.cancel()
            job._done.wait(timeout=20)
        self.end_runs()
        try:
            if self.keep_models:
                if self.unload_video:
                    self.service.face.release()
                else:
                    self.service.face.make_room(self.engine)
                self.service.voice.rest()
            else:
                self.service.release_models()
        finally:
            self.gpu.close()
            self.plugin.hold_main_profile(None)
        self.status("idle", "Session ended")
        self.service.publish({"type": "session", "session": None})

    # ------------------------------------------------------------------------------------------------------------------------ avatar runs

    def face_model(self):
        return face_spec(self.store.config(), self.service.render_config)

    def _shape(self, avatar, config):
        """(the shape of avatar's run, the size it is made at) for config. A group's characters share one size, the narrowest fitted portrait's
        (with a roughly 3:4 minimum aspect). Runs of one size share the model's caches, so they all warm up at launch and keep their
        runs between turns, where characters of different sizes would end each other's runs at every change of speaker."""
        server_config = self.service.render_config
        resolution, upscale = render_plan(config, server_config)
        face, model_type = self.service.face, face_model(config, server_config)[0]
        size = min((face.size(other["portrait"], resolution, model_type) for other in self.avatars), key=lambda size: size[1] / size[0])
        return (size, video_kv_cache(config, server_config), upscale, idle_cache_modes(config, server_config)), resolution

    def reset_pacing(self):
        """A new configuration starts with no measurements, even if a run can be reused."""
        self.pace_revision = object()
        self.speech_rates = {}
        self.lateness = 0.4

    def end_runs(self):
        """The characters' runs end (each one starts again at its next line)."""
        with self.service.run_lock:
            self._run_revision += 1
            runs = list(self.runs.values())
            self.run = None
            for run in runs:
                run.end()
            for run in runs:
                run.ended.wait()
            self.runs.clear()

    def _warm_cast(self):
        """At launch, while Deepy loads and writes its greeting: every character's run started and warmed up in turn (its cache filled, its
        graphs captured, its first idle loop made), then resting. No character then waits for its warmup at its first line: the runs are
        made in turns. Characters of another video size than the first one's warm up at their first line (they cannot share its caches)."""
        revision = self._run_revision
        config = self.store.config()
        first = self._shape(self.avatars[0], config)[0]
        for avatar in [avatar for avatar in self.avatars if self._shape(avatar, config)[0] == first]:
            with self.service.run_lock:
                if revision != self._run_revision:
                    return
                run = self._start_run(avatar)
            if run is None:
                return
            deadline = time.monotonic() + LAUNCH_SECONDS  # (its model loaded the first time: minutes from a cold drive)
            while run.feed.reads < WARMUP_READS and not run.ended.is_set() and not self.stopping.is_set() and time.monotonic() < deadline:
                time.sleep(0.05)
            if run.feed.reads >= WARMUP_READS:  # warm: it rests (resting earlier, it would wait for speech with its warmup unfinished)
                run.feed.rest()

    def _launch_left(self):
        """The launch's loading status once Deepy is loaded: the cast warming up, then Deepy's greeting."""
        if self._warming.locked():
            names = [avatar["name"] for avatar in self.avatars]
            return f"Bringing {' & '.join(names) if len(names) < 3 else ', '.join(names[:-1]) + ' & ' + names[-1]} on screen"
        return "Writing the greeting"

    def _rest_avatar(self):
        """Deepy is about to think: the avatar gives the GPU back at its next read instead of after its reads of silence (a remote Deepy needs
        none: the avatar listens on)."""
        run = self.run
        if run is not None and not run.ended.is_set() and not self.remote:
            run.feed.rest()

    def _start_run(self, avatar):
        """The run of avatar's character, made the current one: the run kept since its last line (its video goes on where it was, without a
        warmup), or a new one (its warmup first). The character who spoke before rests (its run gives the GPU back at its next read and
        idles). The model makes videos in turns only of one size and KV cache (they share its caches): the runs of another end first."""
        with self.service.run_lock:
            return self._start_run_locked(avatar)

    def _start_run_locked(self, avatar):
        if self.stopping.is_set():
            return None
        previous, run = self.run, self.runs.get(avatar["id"])
        # Close stale causal state under Avatar's GPU ownership, never on a browser request while Deepy is using it.
        restart = self.playback.take_restart(avatar["id"])
        if previous is not None and previous is not run and not previous.ended.is_set():
            previous.feed.rest()
        if not restart and run is not None and not run.ended.is_set():
            if run is not previous:
                self.run = run
                self.service.publish({"type": "cast", "active": avatar["id"]})
            return run
        config = self.store.config()
        shape, resolution = self._shape(avatar, config)
        others = [other for other in self.runs.values() if other.shape != shape and not other.ended.is_set()]
        for other in others:
            other.end()
        for other in others:
            other.ended.wait()
        self.status("loading" if previous is None else self.service.status["phase"], f"Bringing {avatar['name']} on screen")
        look = [tuple(image) for image in self.looks.get(avatar["id"], {}).get("images", ()) if image[2] != "prop" and os.path.isfile(image[0])]
        if restart:
            look = restart["references"]
        replacement = AvatarRun(self, avatar, shape, resolution, look, restart and restart["frame"])
        if restart and run is not None and not run.ended.is_set():
            run.spatial_handoff.successor = replacement.spatial_handoff
            run.end()
            run.ended.wait()
            # A fresh video cache says nothing about throughput. Keep measured speech
            # intervals only for the same speaker and unchanged performance settings.
            if run.pace_revision == replacement.pace_revision and run.shape == replacement.shape:
                replacement._speech_chunks.extend(run._speech_chunks)
        self.run = self.runs[avatar["id"]] = replacement
        self.refs[avatar["id"]] = tuple(range(1, len(look) + 1))  # (its look: the stream's first references)
        self.run.start()
        self.service.publish({"type": "cast", "active": avatar["id"]})
        return self.run

    def on_run_ended(self, run):
        with self.service.run_lock:
            if self.runs.get(run.avatar["id"]) is run:
                del self.runs[run.avatar["id"]]
        if run.error:
            self.failures += 1
            self.service.publish({"type": "error", "text": f"{run.avatar['name']}: {run.error}"})
        if self.stopping.is_set() or run is not self.run or run.closing:
            return
        if self.failures >= MAX_RUN_FAILURES:
            self.service.publish({"type": "error", "text": "The avatar failed several times: the session ends."})
            self.stop()
            return
        self._restart(run)  # the 10 minutes reached, or a failure: go on

    def _restart(self, run):
        with self.service.run_lock:
            if self.run is run and not run.closing:
                self.run = None
                self._start_run_locked(run.avatar)

    def mark_answer(self, marks, lead, stream, start):
        """Report time to the first speaking picture once per reply."""
        if marks is not None and marks is self.marks and "input" in marks and "avatar" not in marks:
            marks["avatar"] = marks["first_chunk"]
            elapsed = marks["first_chunk"] - marks["input"]
            voice_start = "synthesis" if "synthesis" in marks else "said"
            parts = {name: marks[end] - marks[start] for name, start, end in (("ears", "input", "heard"), ("mind", "heard", "said"),
                                                                               ("prepare", "said", "synthesis"), ("voice", voice_start, "voiced"),
                                                                               ("avatar", "voiced", "first_chunk")) if start in marks and end in marks}
            self.service.publish({"type": "timing", "parts": parts, "face_parts": _face_parts(marks), "thinking_parts": marks.get("thinking_parts", {}),
                                  "diagnostic_id": getattr(marks.get("diagnostic"), "id", None),
                                  "total": elapsed, "lead": lead,
                                  "avatar_stream": stream, "from": start, "client_started": marks.get("client_started"),
                                  "first_chunk": elapsed})

    def on_speaking(self, run, speaking):
        if not speaking and self.speaking_avatar != run.avatar["id"]:  # (the previous speaker's last read, after the next one started)
            return
        self.speaking_avatar = run.avatar["id"] if speaking else None
        self.service.publish({"type": "speaking", "avatar": self.speaking_avatar})

    # ------------------------------------------------------------------------------------------------------------------------ the user

    def user_input(self, text, media=(), source="text", started=None, recording=None, client_started=None, playback=None):
        text = " ".join(str(text or "").split())
        if not text and not media:
            return
        if playback:
            self.playback.interrupt(playback)
        if self.paused:  # the user's words resume a paused conversation
            self.paused = False
            self.service.publish({"type": "paused", "paused": False})
        if previous := self.marks.get("diagnostic"):
            previous.finish("cancelled", "Interrupted by a new message")
        self.marks = {"input": started if started is not None else time.perf_counter(), "client_started": client_started}
        _TRACE["t0"] = time.perf_counter()
        _trace_encoder()
        trace("user input")
        self.last_user_text = text
        self.media.update({item["id"]: item["path"] for item in media})
        self.marks["heard"] = time.perf_counter()
        from .diagnostics import begin
        begin(self, self.marks)
        if source != "replay":
            self.say_line("user", self.store.config().get("user_name") or "You", text, recording=recording, media=media)
        images = [item["id"] for item in media if item["kind"] == "image"]
        note = BRIEF + self.playback.photos.take_note()
        if source == "replay":
            note += " Give a fresh take on this request where there is room for creativity. Keep the user's explicit instructions and facts."
        if self.mode == "group":
            group = r"all three" if len(self.avatars) == 3 else r"both of you|you both"
            if re.search(rf"\b(?:every\s*body|everyone|(?:all|each) of you|you all|{group})\b", text, re.I):
                cast = ", ".join(a["name"] for a in self.avatars)
                note += (f" Group requests include {cast}, except anyone the user excludes. "
                         "Give each addressed speaker a line in one avatar_say(lines=...) call. Repeat any visual change in each action with new_look=true.")
        if re.search(r"\b(?:can(?:not|['’]?t) see|(?:not|isn['’]?t|aren['’]?t|still barely) (?:visible|showing|wearing)|"
                     r"nothing (?:changed|happened)|still missing|no change)\b", text, re.I):
            note += (" If the live change failed, trust the user. Acknowledge it and retry with avatar_say only. For clothing, set outfit again, "
                     "include visible details at the collar and shoulders, and step back. Do not generate or fetch a substitute image. "
                     "Never claim the result is visible. You can check the current appearance with inspect_media.")
        if re.search(r"\b(?:background|scenery|setting|(?:go|travel|move|fly|take us|let's go) to)\b", text, re.I):
            note += " For a live location change, set avatar_say background to the scenery behind the faces. Give it once for all speakers."
        if re.search(r"\b(?:videos?|clips?|movies?|films?)\b", text, re.I):
            note += (f" {CAST_VIDEO_GUIDANCE} {VIDEO_DURATION_GUIDANCE} Script brief exact dialogue or explicitly direct silence. "
                     "For dialogue use matching voice references if supported by the selected model.")
        elif re.search(r"\b(?:images?|pictures?|photos?|portraits?|selfies?|posters?)\b", text, re.I):
            note += (" For a separate picture featuring the cast, follow template discovery for edit_image, then use avatar_photos "
                     "and pass its image_refs to wangp_generate. For live changes use avatar_say directly.")
        elif re.search(r"\b(?:audio|recordings?|speech|voiceovers?|voice notes?)\b", text, re.I):
            note += " For a separate recording of a character, get their voice_refs with avatar_photos(voices_only=true)."
        if images:
            note += f' For a live interaction with {images}, use avatar_show with each image id, description and use, then avatar_say. A photo can supply the actual object or creature in the scene.'
        # A held Deepy job can receive the same words on successive turns. Distinguish those real inputs so
        # avatar_listen is not mistaken for a tool repeating the same result within one answer.
        self.user_turn += 1
        message = {"user": text or None, "turn": self.user_turn, "note": note, **({"media": [{"id": item["id"], "kind": item["kind"], "name": item["name"]} for item in media]} if media else {})}
        feedback = self.playback.take_feedback()
        if feedback:
            message.update(interrupted=True, playback=feedback)
        self._silence = None  # (a silent user's request no longer due)
        self._rest_avatar()  # Deepy answers: the avatar gives the GPU back at its next read (its idle loop cut short)
        with self._job_lock:
            job = self.job
            busy = job is not None and self._turn_running  # Deepy works on a turn
            working = busy and self._speech_done.is_set() and self._tool not in (None, "avatar_say", "avatar_show", "avatar_photos", "avatar_listen", "avatar_table")
            cancel = working and self.store.config()["while_working"] == "cancel"
            if busy and not cancel:
                self.inbox.put(message)  # (before the interruption: the lines cut off give it to Deepy; a turn ending takes it)
            elif not busy:
                self._turn_running = True
        if not self._speech_done.is_set():  # the user cuts the speaker off
            self._interrupt.set()
        if self.stopping.is_set() or busy and not cancel:
            return
        self.status("thinking", "")
        if not busy:  # Deepy ended its turn: the user's words start the next one
            threading.Thread(target=self._start_job, args=(self._request([message]),), daemon=True).start()
        else:  # Deepy runs a generation (While Deepy Works: cancel): it is cancelled, the user's words answered
            message["note"] = f"What you were making when the user spoke was cancelled. {note}"
            threading.Thread(target=self._supersede, args=(job, self._request([message])), daemon=True).start()

    def _supersede(self, job, request):
        """The user spoke while Deepy ran a generation (the While Deepy Works setting: cancel): its job is cancelled (its turn interrupted,
        the generation it waits for aborted) and a new request answers the user."""
        self._superseded.add(job)
        job.cancel()
        try:
            job.result(timeout=60)
        except Exception:  # (its follower reports a failure)
            pass
        if not self.stopping.is_set():
            self._start_job(request)

    def hear(self, path, started=None, client_started=None):
        """A recording of the user (push to talk): transcribed with the GPU taken from the avatar between its chunks."""
        started = started or time.perf_counter()
        self.status("hearing", "Transcribing")
        run = self.run
        hold = run.turn.hold() if run is not None and not run.ended.is_set() else _nullcontext()
        with hold:
            text = self.service.ears.transcribe(path)
        if not text:
            self.status("listening", "I did not catch that")
            return ""
        self.user_input(text, source="voice", started=started, recording=path, client_started=client_started)
        return text

    # ------------------------------------------------------------------------------------------------------------------------ Deepy's turns

    def _call_started(self, data):
        """An avatar_say call starts (its "running" event, emitted just before Deepy calls it): whether Deepy wrote it with the previous one."""
        if data.get("name") != "avatar_say" or str(data.get("label", "")).startswith("Preparing") or data.get("id") in self._call_ids:
            return
        self._call_ids.add(data.get("id"))
        with self._calls:  # (a remote agent thinks between its calls without saying so: none of its calls counts as written together)
            self._call_seq, self._call_batched, self._thought = self._call_seq + 1, not self.remote and not self._thought, False
            self._calls.notify_all()

    def _batched(self):
        """Whether this avatar_say call was written in one answer with the previous one (Deepy did not read its result): its "running" event
        is processed first (it comes before the call, after any "thinking" since the previous one)."""
        with self._calls:
            started = self._calls.wait_for(lambda: self._call_seq > self._call_used, timeout=1.0)
            self._call_used = self._call_seq
            return bool(started) and self._call_batched

    def say(self, lines, cancelled):
        """The "say" action returns when the lines are generated. Playback can continue while Deepy works (the user's next
        words start its next one), with the user's words if they spoke meanwhile. Returns the result Deepy reads."""
        if self.stopping.is_set():
            return {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}
        if self._batched() and self._unread_reply:  # written before Deepy read the user's words that an earlier call of the answer returned
            return {"status": "cancelled", "cancelled": [{"speaker": avatar["name"], "speech": speech} for avatar, _, speech, _, _, _ in self._planned_lines(lines)],
                    "note": "Not said: written in one answer with an earlier avatar_say whose result holds the user's words. Answer them."}
        interrupted = self._speak_lines(lines, cancelled)
        self._job_said = True
        message = self._take_message() if interrupted is None else None
        if interrupted is not None:
            result = interrupted
        elif message is not None:  # the user spoke as the lines ended
            result = message
        else:
            self._after_say = True
            self.status("thinking", "")  # (listening once Deepy listens: it may first do what the lines announced)
            result = {"status": "said", "turn": self.user_turn, "note": SAID}
        self._unread_reply = bool(result.get("user") or result.get("media") or result.get("interrupted"))
        if self._unread_reply:  # the user's words to answer: Deepy takes the GPU at the avatar's next read
            self._rest_avatar()
        return result

    def listen(self):
        """The "listen" action (after lines said, Deepy has nothing more to do): waits for the user's words, in the same turn (a tool result:
        Deepy goes on at once, where a new turn would first prepare its request), or {"user": None} after a silence in a group."""
        silence = SILENCE_SECONDS[self.mode]
        deadline = None if silence is None else time.monotonic() + silence
        self.status("listening", "")
        while True:
            if self.stopping.is_set():
                return STOPPED
            job = self.job
            if job is not None and job.yield_requested.is_set():
                # Another Deepy client needs its own session. The next Avatar request opens this conversation again.
                self._silence = None
                job.cancel()
                return STOPPED
            try:
                message = self.inbox.get(timeout=0.2)
            except queue.Empty:
                if self.paused or self.playback.viewers:  # A rendered line can still be playing.
                    deadline = None if silence is None else time.monotonic() + silence
                    continue
                if self._go_on:  # (resumed: the group goes on at once)
                    self._go_on = False
                    return {"user": None, "note": f"The user said nothing for {int(silence)} seconds: let the characters talk to each other, briefly." + self.playback.photos.take_note()}
                if deadline is not None and time.monotonic() > max(deadline, self._typed_at + silence):  # (typing starts the silence again)
                    return {"user": None, "note": f"The user said nothing for {int(silence)} seconds: let the characters talk to each other, briefly." + self.playback.photos.take_note()}
                continue
            if message is None:
                return STOPPED
            self._after_say = False
            self.status("thinking", "")
            self._unread_reply = True
            return message

    def _planned_lines(self, lines):
        """The lines to speak: (avatar, voiced text with its emotion cues, text shown, direction, look, refresh). A show's direction lasts through its
        avatar's next line unless that line names images itself."""
        planned, shown_to, looks = [], set(), dict(self.looks)
        for line in merge_lines(lines):
            avatar = self.by_name.get(str(line.get("speaker", "")).strip().lower()) or self.avatars[0]
            voiced, speech = voice_cues(" ".join(EMOJI.sub("", str(line.get("speech", ""))).split()))
            if not speech:
                continue
            action = _direction(line.get("action"))
            shown = "" if avatar["id"] in shown_to else self.showing.get(avatar["id"], "")
            shown_to.add(avatar["id"])
            if shown and "<Image" not in action:
                action = f"{shown} {action}".strip()
            # Describe each speaker's own persistent outfit and setting on every turn.
            # Plan locally: later speakers may never start if playback is interrupted.
            aid = avatar["id"]
            look = dict(looks.get(aid) or {})
            background = " ".join(str(line.get("background") or "").split()).rstrip(".")
            change = _new_look(line)
            outfit = " ".join(str(line.get("outfit") or _outfit(action, change)).split()).rstrip(".")
            props = " ".join(str(line.get("props") or "").split()).rstrip(".")
            if props:
                if props.lower() in ("none", "original"):
                    look.pop("props", None)
                    if "images" in look:
                        look["images"] = [image for image in look["images"] if image[2] != "kept_prop"]
                else:
                    look["props"] = props
            for key, value, use in (("outfit", outfit, "garment"), ("background", background, "background")):
                if not value:
                    continue
                if value.lower() == "original":
                    look.pop(key, None)
                    action = f"{action} The original {key} returns.".strip()
                else:
                    look[key] = value
                if "images" in look:
                    look["images"] = [image for image in look["images"] if image[2] != use]
            looks[aid] = look
            new_look = bool(background or outfit or props or shown or change or _LOOK_CHANGE.search(action))
            description = _appearance(look)
            if background and look.get("background"):
                description = _appearance({**look, "background": None})
                action = (f"The old background dissolves completely into {background}. "
                          f"The new setting fills the frame behind <Subject1>'s head and shoulders. {action}").strip()
            action = f"{action or SPEAKING} {description}".strip()
            if (outfit and look.get("outfit")) or (shown and any(image[2] == "garment" for image in look.get("images", ()))):
                from models.vidu_s3.captions import frame_avatar_outfit
                action = frame_avatar_outfit(action)
            planned.append(_SpeechLine(avatar, voiced, speech, action, look, new_look))
        return planned

    def _line_refs(self, run, look):
        # A text change supersedes the reference for that attribute only. A
        # background change must leave a shirt (or any unrelated prop) in place.
        active = self.refs.get(run.avatar["id"], ())
        return tuple(ref for ref in active if ref not in run.reference_files
                     or run.reference_files[ref][2] not in ("garment", "background", "kept_prop")
                     or list(run.reference_files[ref]) in look.get("images", ()))

    def _encode_directions(self, lines):
        """The lines' directions encoded in one pass before the first line (the text encoder streamed once), as the captions the model builds
        from them with the references each line's run will have (a run started for a line has none, a run kept keeps its own): the chunk that
        takes each direction finds it in the text encoder's cache instead of encoding it while the voice waits for the GPU."""
        from models.vidu_s3.captions import build_avatar_caption
        face = self.service.face
        captions = []
        for avatar, _, _, action, look, _ in lines:
            run = self.runs.get(avatar["id"])
            refs = () if run is None or run.ended.is_set() else self._line_refs(run, look)
            if refs:
                captions.append(run._caption(action, refs, DIRECTION_SECONDS, look=look))
            else:
                captions.append(build_avatar_caption(action, seconds=DIRECTION_SECONDS, continuing=True, outfit=look.get("outfit")))
        with self.turn.hold():  # between the runs' chunks
            if face.model is not None and face.model.text_encoder is not None:
                face.encode_directions(captions)

    def _interrupted(self):
        """The user spoke since the lines started, or since Deepy wrote them (their words wait in the inbox)."""
        return self._interrupt.is_set() or not self.inbox.empty()

    def _speak_lines(self, lines, cancelled=lambda: False):
        marks = self.marks
        if "said" not in marks:
            marks["said"] = time.perf_counter()
            marks["thinking_parts"] = _thinking_parts(marks, self.job)
        with self._warming:  # (the cast warming up at launch)
            pass
        lines = self._planned_lines(lines)
        self._interrupt.clear()
        self._speech_done.clear()
        if self._interrupted():  # the user spoke while Deepy wrote them: none is said
            self._speech_done.set()
            return self._cut_off(lines, 0)
        self.gpu.hold("speech")  # a generation running pauses at its next step: the voice and the avatar work in turns until the lines end
        try:
            self._encode_directions(lines)
            index = -1
            while index + 1 < len(lines):
                index += 1
                avatar, voiced, speech, action, look, new_look = lines[index]
                self._wait_resumed()
                if self.stopping.is_set():
                    return {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}
                if self._interrupted():  # before a line starts (the next character's warmup included): it and the next ones are not said
                    return self._cut_off(lines, index)
                run = self._start_run(avatar)
                if run is None:
                    break
                deadline = time.monotonic() + WARMUP_SECONDS  # the avatar's first chunks (graph capture, weights pinned) run on silence, not on speech
                while (not run.drained.is_set() or run.stream_id is None) and not run.ended.is_set() and not self.stopping.is_set() and not self._interrupted() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if self._interrupted():
                    return self._cut_off(lines, index)
                if run.closing:  # settings changed during warmup; no words have been committed to the transcript
                    index -= 1
                    continue
                if self.stopping.is_set() or run.ended.is_set():
                    break
                if not run.drained.is_set() or run.stream_id is None:
                    raise RuntimeError(f"{avatar['name']} did not finish preparing the video stream.")
                self.showing.pop(avatar["id"], None)  # (its direction joined to this line)
                # Only this speaker needs fresh listening frames. Wait until its warmup
                # has drained, since completing a previous loop resets refresh_loop.
                if new_look:
                    run.refresh_loop = True
                with self.playback.lock:
                    if self._interrupted():
                        return self._cut_off(lines, index)
                    aid = avatar["id"]
                    if look != self.looks.get(aid, {}):
                        self.refs[aid] = self._line_refs(run, look)
                        self.looks[aid] = look
                        self.store.save_looks(self.conversation_id, self.looks)
                    self._instruct(run, action)
                    entry = self.say_line("avatar", avatar["name"], speech, avatar["id"])
                    run.begin_line(entry, marks)
                    on_reading = self.playback.register(run, entry, action)
                self.status("speaking", avatar["name"])
                # A fresh token on every line, including a retry of an interrupted sentence.
                token = object()

                def sink(audio, run=run):
                    marks.setdefault("voiced", time.perf_counter())
                    run.feed.push(audio, line=token)
                turn = run.turn
                marks.setdefault("synthesis", time.perf_counter())
                trace(f"voice start ({len(speech)} chars)")
                run.drained.clear()
                run.feed.begin_speech()
                try:
                    seconds = self.service.voice.speak(voiced, avatar.get("voice"), sink, turn=turn, sample=avatar.get("voice_sample") if avatar.get("voice") == "sample" else None,
                                                        cancelled=lambda: run.closing or self._interrupted() or self.stopping.is_set() or cancelled(),
                                                        ahead=lambda run=run: run.feed.pending_seconds, rest=index + 1 == len(lines), on_reading=on_reading)
                    trace("voice end")
                    run.finish_speech(seconds)
                    with self.playback.lock:
                        if not self.playback.cancelled(entry["id"]):
                            self.line_seconds[entry["id"]] = round(seconds, 3)
                            if not seconds:
                                self.playback.silent(entry["id"])
                            self.service.publish({"type": "line_audio", "id": entry["id"], "avatar": avatar["id"], "seconds": self.line_seconds[entry["id"]]})
                    # Keep one closing chunk for the lips. Only replace a spare loop if the look changed.
                    animate = self.store.config()["idle_animation"]
                    run.feed.idle_reads = IDLE_READS if animate and run.refresh_loop else 1
                    run.pending_idle = animate and run.refresh_loop, tuple(self.refs.get(avatar["id"], ()))
                except Exception:
                    # No duration will arrive. Do not leave an unfinished line blocking the next speaker.
                    run.feed.clear()
                    run.feed.rest()
                    if run.idle:
                        run.drained.set()
                    with self.playback.lock:
                        if not self.playback.cancelled(entry["id"]):
                            self.line_seconds[entry["id"]] = round(run.spoken, 3)
                            self.service.publish({"type": "line_audio", "id": entry["id"], "avatar": avatar["id"], "seconds": self.line_seconds[entry["id"]]})
                            if not run.spoken:
                                self.playback.silent(entry["id"])
                                self.cut_line(entry, "")
                    raise
                finally:
                    run.feed.end_speech()
                # Draining the model is independent of the browser's clock. Its last chunk must finish
                # before changing direction or moving these shared graph buffers to the next speaker.
                while seconds and not run.ended.is_set() and not run.drained.wait(.05):
                    if self.stopping.is_set() or self._interrupted() or cancelled():
                        run.feed.clear()
                        run.feed.rest()
                        if run.idle:
                            run.drained.set()
                            break
                if not seconds:
                    run.drained.set()
                if self._interrupted():
                    return self._cut_off(lines, index + 1, run)
                if self.stopping.is_set() or run.ended.is_set() or cancelled():
                    break
        except Exception:
            if not self.stopping.is_set():  # (not left "speaking": a failed line, Deepy told by its tool's error)
                self.status("listening", "")
            raise
        finally:
            self._speech_done.set()
            self.service.voice.rest()  # (lines cut off: the voice kept for the next line gives its VRAM back)
            if self.run is not None and not self.stopping.is_set() and not self.run.idle_sent and self.run.pending_idle is None:
                self._instruct(self.run, LISTENING)
            self.gpu.free("speech")
        return None

    def _cut_off(self, lines, start, run=None):
        """What Deepy reads when the user spoke before its lines ended: the user's words, its lines never said nor shown (from start), and
        the character cut off in the middle of a line (run): the line's entry in the conversation keeps what it had said (removed if
        nothing), estimated from the seconds of it the avatar read."""
        result = {"interrupted": True, **(self._take_message() or {"user": None})}
        notes = ["The user spoke before your lines ended."]
        if run is not None and run.line is not None and not self.playback.cancelled(run.line["id"]):
            entry = run.line
            words, rate = entry["text"].split(), self.speech_rates.get(run.avatar["voice"], SPEECH_RATE)
            said = " ".join(words[:round(len(words) * min(1.0, run.spoken * rate / max(1, len(entry["text"]))))])
            if said != entry["text"]:
                self.cut_line(entry, said)
            result["cut_off"] = {"speaker": run.avatar["name"], "said": said}
            notes.append(f"{run.avatar['name']} was cut off: cut_off.said is about what they said.")
        cancelled = [{"speaker": avatar["name"], "speech": speech} for avatar, _, speech, _, _, _ in lines[start:]]
        if cancelled:
            result["cancelled"] = cancelled
            notes.append("The lines in cancelled were never said nor shown.")
        result["note"] = " ".join(notes + [result.get("note") or ""]).strip()
        return result

    def cut_line(self, entry, said):
        """A line the user cut off: its entry in the conversation keeps what was said ("…" after it), or goes when nothing was."""
        if said:
            entry["text"] = said.rstrip("…") + "…"
            self.store.update_entry(self.conversation_id, "transcript.jsonl", entry["id"], {"text": entry["text"]})
            self.service.publish({"type": "transcript", **entry})
        else:
            self.transcript = collections.deque((item for item in self.transcript if item.get("id") != entry["id"]), maxlen=self.transcript.maxlen)
            self.store.update_entry(self.conversation_id, "transcript.jsonl", entry["id"], None)
            self.service.publish({"type": "transcript_removed", "id": entry["id"]})

    def _play_written(self, lines):
        """Lines Deepy's turn ended with outside a say call: played, then the next input starts a new request (user_input)."""
        for line in lines:
            line["speaker"] = line.get("speaker") or self._addressed()["name"]
        try:
            if self._speak_lines(lines) is None and not self.stopping.is_set():
                self.status("listening", "")
        except Exception as error:
            tqdm.write("[Avatar] Deepy's written reply could not be spoken:\n" + traceback.format_exc())
            self.service.publish({"type": "error", "text": f"The reply could not be spoken: {error}"})

    def _addressed(self):
        """The character the user's last words named (the first one named), else the first character: who answers a reply without speaker."""
        words = self.last_user_text.lower()
        named = [(match.start(), avatar) for avatar in self.avatars for match in [re.search(rf"\b{re.escape(avatar['name'].lower())}\b", words)] if match]
        return min(named, key=lambda item: item[0])[1] if named else self.avatars[0]

    def _prose_lines(self, text):
        """A prose reply as lines: "Name: words" paragraphs of the cast are spoken by those characters, otherwise all by the addressed one."""
        names = "|".join(re.escape(avatar["name"]) for avatar in self.avatars)
        parts = re.split(rf"^[ \t>*_-]*({names})[*_]*[ \t]*:[*_]*[ \t]*", str(text or ""), flags=re.IGNORECASE | re.MULTILINE)
        if len(parts) > 1:
            pairs = [(parts[index], spoken_fallback(parts[index + 1])) for index in range(1, len(parts) - 1, 2)]
            return [{"speaker": self.by_name[name.lower()]["name"], "speech": speech, "action": ""} for name, speech in pairs if speech]
        text = str(text or "")
        for start, end, _arguments in reversed(python_calls(text)):
            text = text[:start] + text[end:]
        said = re.split(r"avatar_?say", text, flags=re.IGNORECASE)
        quoted = re.findall(r'["\u201c]([^"\u201d]{2,})["\u201d]', said[-1]) if len(said) > 1 else []
        if quoted:  # the words written after an avatar_say label, in quotes
            text = " ".join(quoted)
        else:  # code blocks, JSON and tool labels are not spoken
            text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
            text = re.sub(r"^\W*avatar_?\w+\W*$", " ", text, flags=re.IGNORECASE | re.MULTILINE)
            text = re.sub(r"\{[^{}]*\}", " ", text)
        speech = spoken_fallback(text)
        return [{"speaker": self._addressed()["name"], "speech": speech, "action": ""}] if speech else []

    def _instruct(self, run, text, refs=None):
        run.instruct(text, self.refs.get(run.avatar["id"], ()) if refs is None else refs)

    def _take_message(self):
        try:
            return self.inbox.get_nowait()
        except queue.Empty:
            return None

    def show(self, speaker, images, action):
        """The "show" action: the speaker's avatar takes these images ([(path, description, use)]) as references from its next chunk."""
        avatar = self.by_name.get(str(speaker or "").strip().lower()) or self._addressed()
        with self._warming:  # (the cast warming up at launch)
            pass
        run = self._start_run(avatar)
        if run is None or run.feed.stream is None:
            deadline = time.monotonic() + 20
            while run is not None and run.feed.stream is None and time.monotonic() < deadline:
                time.sleep(0.05)
        if run is None or run.feed.stream is None:
            return {"status": "error", "error": "The avatar is not on screen yet."}
        action = _image_direction(images[:3], action)
        # Keep previous persistent references when there are free slots. New image labels stay first.
        kinds = {image[2] for image in images}
        retained = [tuple(img) for img in self.looks.get(avatar["id"], {}).get("images", ())
                    if img[2] not in kinds and os.path.isfile(img[0])] if images else []
        refs = self._take_images(run, avatar, (images + retained)[:3], action)
        if not images:
            self.looks.pop(avatar["id"], None)
            self.store.save_looks(self.conversation_id, self.looks)
            return {"status": "done", "references": 0, "note": "The scene direction is ready without image references. Continue with avatar_say."}
        # Only explicitly persistent objects, clothing and settings carry over to future runs.
        look = {use: [list(image) for image in images[:3] if image[2] == use] or [image for image in self.looks.get(avatar["id"], {}).get("images", ()) if image[2] == use]
                for use in ("garment", "background", "kept_prop")}
        saved = dict(self.looks.get(avatar["id"], {}))
        for _, _, use in images[:3]:
            if use in ("garment", "background"):
                saved.pop("outfit" if use == "garment" else "background", None)
        saved["images"] = (look["garment"] + look["kept_prop"])[:3 - len(look["background"][-1:])] + look["background"][-1:]
        self.looks[avatar["id"]] = saved
        self.store.save_looks(self.conversation_id, self.looks)
        return {"status": "done", "references": len(refs), "note": f"{avatar['name']} uses them from now on; go on with say."}

    def _take_images(self, run, avatar, images, action):
        """A character's run takes images [(path, description, use)] as references from its next chunk, with this direction for its next
        line (show)."""
        from PIL import Image
        refs = run.feed.stream.add_references([Image.open(path).convert("RGB") for path, _, _ in images]) if images else []
        run.references.update({ref: {"description": description, "use": "prop" if use == "kept_prop" else use} for ref, (_, description, use) in zip(refs, images)})
        run.reference_files.update(zip(refs, images))
        run.refresh_loop = True
        self.refs[avatar["id"]] = refs
        self.showing[avatar["id"]] = action
        self._instruct(run, action, refs)
        return refs


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
