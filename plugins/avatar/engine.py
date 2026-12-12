# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A live session: a Deepy Prime conversation (one long plugin job whose turns are the toolbox's "say" calls: each plays the characters' lines,
then waits for the user and returns what they said), the avatar (Vidu S3 Avatar Mini in an offload object of the plugin's own, outside the
queue: its runs read a LiveFeed this session fills with the voice's speech, the page shows their frames), the voice (ZONOS3 Mini) and the ears
(Whisper) kept loaded beside it. The queue stays free for generations, made with Profile 3+ meanwhile (face.GUEST_PROFILE)."""
import base64
import collections
import datetime
import functools
import json
import os
import queue
import re
import random
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .face import GUEST_PROFILE, REGISTRY_NAME as FACE_REGISTRY, Face, GpuHolds
from .presets import INSTRUCTIONS, LISTENING, LISTENING_BLINK, LISTENING_SILENT, LISTENING_STILL, MEMORY_RULES, SPEAKING, cast_brief
from .recorder import Recorder
from .store import RESOLUTIONS, UPSCALING, WEIGHTS
from .tts import AVATAR_RATE, REGISTRY_NAME as VOICE_REGISTRY, Transcriber, Voice, voice_cues

FPS = 24
HEAD_SECONDS = 1 / FPS  # the avatar's soundtrack starts after its head frame
CHUNK_SECONDS = 0.5
LEAD_SECONDS = 0.25  # how far ahead of real time the avatar may run: further would delay what it says next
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
SAID = "Said. If your words announced something, do it now and speak again with avatar_say when it is done; otherwise call avatar_listen to hear the user."
STOPPED = {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}


SPEECH_KEYS = ("speech", "message", "text")
TABLE_ITEMS = 3  # the media a character keeps on its table (the oldest leave)
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")  # not spoken
MEDIA_ID = re.compile(r"\b[a-z]+:[0-9a-f]{8,}\b")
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
    """The avatar_say / avatar_show calls Deepy wrote as text instead of calling the tools (it happens after a tool result): every JSON object of
    the text, unwrapped from "arguments". Returns (lines, images): lines from "lines" or a speech key ("speech", "message", "text"), a bare
    string line being the first character's speech; images: gallery ids from "images" or "media_ids". Nothing found: ([], [])."""
    import json
    decoder, text, lines, images, position = json.JSONDecoder(), str(text or ""), [], [], 0
    for _start, _end, value in python_calls(text):
        found = value.get("images", value.get("media_ids"))
        if isinstance(found, list):
            images += [match for image in found for match in MEDIA_ID.findall(str(image))[:1]]
        if speech := next((value[key] for key in SPEECH_KEYS if isinstance(value.get(key), str)), None):
            lines.append({"speaker": value.get("speaker", ""), "speech": speech, "action": value.get("action", "")})
    while (start := text.find("{", position)) >= 0:
        try:
            value, position = decoder.raw_decode(text, start)
        except ValueError:
            position = start + 1
            continue
        while isinstance(value, dict) and isinstance(value.get("arguments"), dict):
            value = value["arguments"]
        if not isinstance(value, dict):
            continue
        found = value.get("images", value.get("media_ids"))
        if isinstance(found, list):
            images += [match for image in found for match in MEDIA_ID.findall(str(image))[:1]]
        if isinstance(value.get("lines"), list):
            lines += [line if isinstance(line, dict) else {"speech": str(line)} for line in value["lines"] if isinstance(line, (dict, str))]
        elif speech := next((value[key] for key in SPEECH_KEYS if isinstance(value.get(key), str)), None):
            lines.append({"speaker": value.get("speaker", ""), "speech": speech, "action": value.get("action", "")})
    return [line for line in lines if str(line.get("speech", "")).strip()], images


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
        self.voice, self.ears, self.face = Voice(plugin), Transcriber(), Face(plugin)
        self.session = None
        self._lock = threading.Lock()
        self.status = {"phase": "idle", "text": ""}

    def publish(self, event):
        if event.get("type") == "status":
            self.status = {"phase": event["phase"], "text": event.get("text", "")}
        self.bus.publish(event)

    def snapshot(self):
        session = self.session
        return {"type": "snapshot", "status": self.status, "session": None if session is None else session.describe()}

    def start(self, mode, cast_ids, conversation=None):
        """Starts a conversation of the cast: conversation an id of its own, "new", or None for its latest one (a new one when it has none).
        A running session ends first; its models stay loaded for this one (switching avatars or conversations is quick)."""
        self.end(wait=60, keep_models=True)
        with self._lock:
            if self.session is not None and not self.session.finished.is_set():
                raise RuntimeError("The previous session is still ending: try again in a moment.")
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
            self.session = LiveSession(self, mode, avatars, conversation)
            self.session.start()
            described = self.session.describe()
        self.publish({"type": "session", "session": described})  # every page shows it (one opened elsewhere, a phone: they read the state again)
        return described

    def stop(self):
        session = self.session
        if session is not None:
            session.stop()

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

    def avatar_settings_changed(self, unload):
        """The KV cache, the upscaling, the weights or the memory profile changed: the characters' runs end (each one starts again with them
        at its next line); new weights or a new memory profile also unload the avatar (unload), which its next run loads with them."""
        session = self.session
        if session is not None and session.alive:
            session.end_runs()
        if unload:
            self.face.release()


# Auto (the Avatar Memory Profile setting): the avatar's profile by the card's VRAM in GiB (an emulated card's with --max-vram): the first row
# the card reaches. Profile 1 keeps as many blocks in VRAM as fit and streams the rest from reserved RAM: the fastest at every size (the other
# profiles keep fewer or none). Measured on an RTX 5090 emulating smaller cards (specs/AVATAR_PLUGIN_20261210.md, round 24): 32 GB and
# 24 GB (22 free) keep real time (turns 2.5-3.2 s); 16 GB (14.5 free) makes 0.5 s of video in 0.85-1.2 s, lines held back 13-20 s.
AUTO_PROFILES = ((28, 1, "every model kept in VRAM"), (20, 1, "most blocks kept in VRAM, in real time"),
                 (0, 1, "this GPU cannot hold the avatar: it makes its video slower than real time, each line starts after a delay"))


def gpu_class():
    """(the card's VRAM in GiB, an emulated card's with --max-vram; an RTX 50): what the Auto choices read."""
    from mmgp import runtime
    import torch
    if not torch.cuda.is_available():
        return 0, False
    return runtime.vram_capacity() / 2**30, torch.cuda.get_device_capability()[0] >= 12


def _auto_row():
    gigabytes = gpu_class()[0]
    return gigabytes, next(row for row in AUTO_PROFILES if gigabytes >= row[0])


def auto_profile():
    return _auto_row()[1][1]


def auto_profile_text():
    gigabytes, (_, profile, why) = _auto_row()
    return f"Profile {profile} on this {gigabytes:.0f} GB GPU, {why}"


@functools.lru_cache(maxsize=1)
def dlss_reason():
    """Why DLSS 5 Neural Rendering cannot run here ("" when it can)."""
    from postprocessing import spatial_upsamplers
    handler = spatial_upsamplers.find_upsampler_by_method("dlss5")
    return "not installed" if handler is None else handler.reason_disabled


def w4_kernels():
    """Whether the 4-bit (W4A8) weights run fast here (WGPKernels' W4 GEMM): without it, the INT8 choice keeps its INT8 refiner and Auto
    takes no W4A8."""
    from shared.qtypes.asym_w4a8_int8 import w4_kernels
    return w4_kernels()


# Auto (the Weights and Upscaling settings), by the card's VRAM: 28 GB and more hold the INT8 avatar beside the voice, Deepy's experts streamed,
# in real time at 480p; smaller cards take the 4-bit weights and make the avatar smaller for DLSS 5 to bring back up. Measured on an RTX 5090
# emulating smaller cards (specs/W4A8_WGPKERNELS_20261211.md): 24 GB, W4A8 at 480p held lines back 2-5 s, made at 2/3 with DLSS x1.5 0.3 s.
def auto_weights():
    gigabytes, rtx50 = gpu_class()
    return "int8" if gigabytes >= 28 else "w4a8" if w4_kernels() else "nvfp4" if rtx50 else "int8"


def auto_upscaling():
    gigabytes = gpu_class()[0]
    return "off" if dlss_reason() or gigabytes >= 28 else "two_thirds" if gigabytes >= 20 else "half"


def weights_choices():
    """The Weights setting's choices: Auto (what it picks on this GPU), then the formats this GPU runs (NVFP4 on RTX 50 only)."""
    gigabytes, rtx50 = gpu_class()
    auto = WEIGHTS[auto_weights()]
    return [{"value": "auto", "label": f"Auto: {auto[0]}", "detail": f"{auto[0]} on this {gigabytes:.0f} GB GPU. {auto[1]}"},
            *({"value": key, "label": label, "detail": detail + ("" if key != "w4a8" or w4_kernels() else " It needs WGPKernels with its W4 kernels: without them it runs several times slower.")}
              for key, (label, detail, models) in WEIGHTS.items() if rtx50 in models)]


def upscaling_choices():
    """The Upscaling setting's choices: Auto (what it picks on this GPU), Off, and the DLSS 5 ones where DLSS 5 runs."""
    gigabytes, reason = gpu_class()[0], dlss_reason()
    auto = UPSCALING[auto_upscaling()]
    detail = f"{auto[0]} on this {gigabytes:.0f} GB GPU. {auto[1]}" + (f" (DLSS 5 cannot run here: {reason}.)" if reason else "")
    return [{"value": "auto", "label": f"Auto: {auto[0]}", "detail": detail},
            *({"value": key, "label": label, "detail": detail} for key, (label, detail, _, mode) in UPSCALING.items() if mode is None or not reason)]


# A gross estimate of the reserved RAM a session's models take once pinned (GB): the avatar's backbone and refiner per Weights choice, its
# text encoder, voice and smaller encoders, and Deepy's model kept in reserved RAM (its weights out of the expert banks, or all of them)
AVATAR_RAM_GB = {"int8": 24.1, "nvfp4": 18.5, "w4a8": 13.7}
AVATAR_EXTRA_RAM_GB = 10.5
DEEPY_BASE_RAM_GB, DEEPY_ALL_RAM_GB = 4, 22


def deepy_ram_advice(config, server_config):
    """The advice to keep a local Deepy in reserved RAM when it is off and the reserved RAM budget holds the avatar's models and Deepy's too
    (Deepy then comes back to VRAM at full speed after the avatar, instead of being read again): empty otherwise."""
    import os
    import psutil
    from shared.deepy.config import DEEPY_RESERVED_RAM_KEY, DEEPY_RESERVED_RAM_OFF, deepy_reserved_ram, normalize_deepy_reserved_ram
    if normalize_deepy_reserved_ram(server_config.get(DEEPY_RESERVED_RAM_KEY)) != DEEPY_RESERVED_RAM_OFF or deepy_reserved_ram({**server_config, DEEPY_RESERVED_RAM_KEY: "base"}) == DEEPY_RESERVED_RAM_OFF:
        return ""  # (already kept, or no local Deepy)
    share = float(server_config.get("perc_reserved_mem_max", 0) or 0) / 100 or (0.40 if os.name == "nt" else 0.6)  # (MMGP's default share)
    budget = share * psutil.virtual_memory().total / 2**30
    weights = config["weights"] if config["weights"] in AVATAR_RAM_GB else auto_weights()
    avatar = AVATAR_RAM_GB[weights] + AVATAR_EXTRA_RAM_GB
    if budget < avatar + DEEPY_BASE_RAM_GB:
        return ""
    choice = "Base Model and All Experts" if budget >= avatar + DEEPY_ALL_RAM_GB else "Base Model"
    return (f"Your Reserved RAM ({budget:.0f} GB) can hold Deepy's model beside the avatar's: set Keep Deepy in Reserved RAM to {choice} in "
            f"Configuration > Deepy / Prompt Enhancer. Deepy then comes back to VRAM at full speed after the avatar speaks, so it answers sooner.")


def face_model(config):
    """(the avatar's model type, its loading config) for the Weights setting of config."""
    rtx50 = gpu_class()[1]
    key = config["weights"] if rtx50 in WEIGHTS.get(config["weights"], ("", "", {}))[2] else auto_weights()  # (Auto, or NVFP4 saved with another GPU)
    return WEIGHTS[key][2][rtx50], ""


def render_plan(config):
    """(the size the avatar is made at, as 'WxH'; the DLSS 5 upsampling value bringing it to the shown size, or "") for config's Video Quality
    and Upscaling settings."""
    from postprocessing import spatial_upsamplers
    key = config["upscaling"]
    key = auto_upscaling() if key == "auto" or UPSCALING[key][3] and dlss_reason() else key  # (a DLSS choice saved where DLSS 5 runs no more: Auto)
    _, _, share, mode = UPSCALING[key]
    width, height = (round(int(value) * share / 16) * 16 for value in RESOLUTIONS[config["resolution"]].split("x"))
    return f"{width}x{height}", "" if mode is None else spatial_upsamplers.build_upsampling_value("dlss5", mode)


class AvatarRun:
    """One avatar run: the session's Vidu S3 Avatar model reading a LiveFeed with a character's portrait, on a thread of its own. It ends when
    the feed is closed (the session ends, another character speaks) or at its longest video (RUN_FRAMES; the session then starts another).
    It holds the session's GPU lock while it works: from its start to its first idle, then from each speech it wakes for."""

    def __init__(self, session, avatar, shape, resolution):
        from shared.utils import live_stream
        # shape: its video's (height, width), KV cache and DLSS 5 upsampling, which the runs made in turns share (the model's caches); resolution:
        # the size it is made at ('WxH', the Video Quality's or a share of it)
        self.session, self.avatar, self.shape, self.resolution = session, avatar, shape, resolution
        self.turn = session.turn  # (shared by the characters' runs and the voice)
        self.feed, self.placeholder = live_stream.create_feed(rate=AVATAR_RATE, channels=2, lead=LEAD_SECONDS, turn=self.turn, idle_reads=WARMUP_READS, on_idle=self._on_idle)
        self.feed.listener = self._on_read
        self.feed.on_resume = self._on_resume
        self.idle = False  # waiting for speech (between lines): no read until the next push
        self.stream_id, self.ended, self.error, self.closing = None, threading.Event(), None, False
        self.first_speech_read = None
        self._speaking = False
        self.direction = None  # (text, refs) waiting for the stream (the run starting)
        self.idle_sent = False  # IDLE_PLAN directs the silence after the last line (sent, not replaced since)
        self.idle_start = None  # the read at whose chunk the model took it
        self.listen_start = 0  # the read from which the avatar listens (its direction a listening one; None: it speaks): the run starts listening
        self.references = {}  # position of a shown image in the stream -> {"description", "use"} (avatar_show)
        self.run_id, self.recorder, self.line = uuid.uuid4().hex[:8], None, None  # the line being spoken: its transcript entry
        self.spoken, self.lead, self.measured, self.line_chunks = 0.0, None, 0, []  # the line's seconds read so far and its chunks' times, the page's delay

    def start(self):
        threading.Thread(target=self._run, name="Avatar run", daemon=True).start()
        threading.Thread(target=self._follow, name="Avatar stream", daemon=True).start()

    def _run(self):
        session, face = self.session, self.session.service.face
        try:
            face.load(*session.face_model())
            with session.gpu.holding(self):
                # its warmup listens without blinking: the page keeps those reads as the character's spare loop (replayed back and forth, a blink
                # in them would flutter), the loop of the silence that follows its lines takes over (a blink placed by IDLE_PLAN)
                face.generate(self.avatar["portrait"], self.placeholder, LISTENING_STILL, self.resolution, random.randint(0, 2**31 - 1), RUN_FRAMES, *self.shape[1:])
        except Exception as error:
            if not self.closing:
                self.error = str(error) or type(error).__name__
                tqdm.write("[Avatar] The avatar stopped:\n" + traceback.format_exc())
        finally:
            self.feed.close()  # also when the model failed before reading it: its GPU turn goes back to the voice
            self.end_line()
            self.ended.set()
            session.on_run_ended(self)

    def _follow(self):
        """Publishes the run's stream once the model opened it (the page shows its frames from then on)."""
        while not self.ended.is_set():
            if self.feed.stream is not None:
                self.stream_id = self.feed.stream.id
                self.recorder = Recorder(self.session.session_dir / "recordings" / self.run_id, self.feed.stream, AVATAR_RATE)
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
        self.session.service.publish(event)

    def _on_read(self, index, audio, speech):
        """The avatar read its next half second (on its thread): the page plays its speech when the frames of that time are shown."""
        trace(f"avatar read {index} ({speech / AVATAR_RATE:.2f} s of speech)")
        if index + 1 == WARMUP_READS:  # warmed up: from now on the avatar stops after IDLE_READS reads of silence
            self.feed.idle_reads = IDLE_READS
            self.feed.forget_chunks()  # its pace from now on (the warmup's chunks captured graphs)
            # its reads 1-5 listened (the last one takes the line's direction): the page keeps them as its idle loop until a pause makes one
            self.session.service.publish({"type": "spare", "avatar": self.avatar["id"], "stream": self.stream_id, "from": HEAD_SECONDS + CHUNK_SECONDS,
                                          "to": HEAD_SECONDS + (WARMUP_READS - 1) * CHUNK_SECONDS})
        if speech:
            self.session.on_speech_read(self)
            mono = np.clip(audio[0, :speech] if audio.shape[0] else audio[:speech], -1, 1)
            pcm = (mono * 32767).astype(np.int16).tobytes()
            self.session.service.publish({"type": "audio", "avatar": self.avatar["id"], "stream": self.stream_id, "t": HEAD_SECONDS + index * CHUNK_SECONDS,
                                          "rate": AVATAR_RATE, "pcm": base64.b64encode(pcm).decode("ascii"), "line": self.line["id"] if self.line else None})
            if self.recorder is not None:
                self.recorder.speech(HEAD_SECONDS + index * CHUNK_SECONDS, speech / AVATAR_RATE, pcm)
            self._update_lead(speech / AVATAR_RATE)
        if bool(speech) != self._speaking:
            self._speaking = bool(speech)
            self.session.on_speaking(self, self._speaking)

    def _update_lead(self, spoken):
        """The page's playout delay for the rest of the line: what the avatar falls behind over it at its pace (its chunks' mean time,
        measured as it goes on, the warmup's left out), or the lateness its chunks built up within its recent lines (they come in bursts:
        the voice takes the GPU in turns), the larger, plus LEAD_MARGIN. If making 10 s takes 15 s, the line starts 5.1 s after its first
        frame. Sent at each line's first speech, then when it changes; the page takes it at a line's first frame, and at a frame come too
        late (it waits that long again)."""
        first = self.spoken == 0.0
        self.spoken += spoken
        if self.feed.chunks_measured != self.measured:
            self.measured = self.feed.chunks_measured
            self.line_chunks.append(self.feed.last_chunk())
        chunk = self.feed.chunk_seconds()
        if chunk is None or self.line is None:
            return
        rate = self.session.speech_rates.get(self.avatar["voice"], SPEECH_RATE)
        remaining = max(0.0, len(self.line["text"]) / rate - self.spoken)
        lead = round(max(remaining * (chunk / CHUNK_SECONDS - 1), self.session.lateness) + LEAD_MARGIN, 2)
        if first or self.lead is None or abs(lead - self.lead) >= 0.05:
            self.lead = lead
            self.session.service.publish({"type": "lead", "avatar": self.avatar["id"], "stream": self.stream_id, "lead": lead, "chunk": round(chunk, 3)})

    def _line_lateness(self):
        """How late the line's frames came at most against their time, its first frame taken as their start: the largest sum of the chunks'
        time beyond real time (the first two left out: the previous line's last, and the line's first, which encodes its direction before
        its first frame)."""
        chunks = self.line_chunks[2:]
        typical = sorted(chunks)[len(chunks) // 2] if chunks else 0.0
        peak = total = 0.0
        for chunk in chunks:
            if chunk > max(3 * typical, 1.5):  # a stall once (graphs captured after the VRAM changed): the page starts a stretch after it,
                continue  # and the next lines would wait for it in vain (a 5.8 s stall held the next lines 4.1, 2.9, 2.0 s back on a 24 GB card)
            total = max(0.0, total + chunk - CHUNK_SECONDS)
            peak = max(peak, total)
        return peak

    def begin_line(self, entry):
        """A line of this character starts (its transcript entry): its speech is recorded as a clip."""
        self.end_line()
        self.line, self.spoken, self.line_chunks = entry, 0.0, []

    def end_line(self, spoken=False):
        """The line spoken ends: its clip (the stream times of its speech) joins the conversation's, for replay. spoken: only once its speech
        was read (the avatar idles on the silence before a line's first words, at the end of its warmup: the line goes on)."""
        if spoken and (self.recorder is None or not self.recorder.speaking()):
            return
        entry, self.line = self.line, None
        if entry is not None and len(self.line_chunks) > 2:  # the bursts' lateness, for the next lines' delay (a slow line counts, then fades)
            self.session.lateness = max(self._line_lateness(), 0.7 * self.session.lateness)
        window = None if entry is None or self.recorder is None else self.recorder.close_line()
        if window is not None:
            self.session.add_clip({"id": entry["id"], "avatar": self.avatar["id"], "run": self.run_id, "from": window[0], "to": window[1], "text": entry["text"], "time": entry["time"]})
            if self.spoken > 1.0:  # the voice's speaking rate, for the next lines' playout delay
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
        stream.instruct([{"text": self._caption(text, refs, seconds), "seconds": seconds, "refs": list(refs), "idle": True, "listening": True} for text, seconds in IDLE_PLAN])
        return True

    def _taken(self, batches):
        """The model took instructions after its last read (on its thread): the newest batch directs it from that read's chunk."""
        newest, read = batches[-1][0], self.feed.reads - 1
        self.idle_start = read if newest.get("idle") else None
        self.listen_start = read if newest.get("listening") else None

    def instruct(self, text, refs=()):
        """The avatar's direction from its next chunk on (kept until its stream exists, while the run starts)."""
        self.idle_sent = False
        self.direction = (text, tuple(refs))
        stream = self.feed.stream
        if stream is not None and not self.ended.is_set():
            stream.on_take = self._taken
            stream.instruct([{"text": self._caption(text, refs, DIRECTION_SECONDS), "seconds": DIRECTION_SECONDS, "refs": list(refs), "listening": text in (LISTENING, LISTENING_SILENT, LISTENING_STILL)}])

    def _caption(self, text, refs, seconds):
        """A direction with the images a show gave: the seven-section caption declaring each one as Vidu S3 expects (described, its own
        subject or scene bound to its image); otherwise the direction alone (the model wraps it in a generic caption)."""
        from models.vidu_s3.captions import build_avatar_caption
        references = [self.references.get(ref) for ref in refs]
        return build_avatar_caption(text, len(refs), seconds, continuing=True, references=references) if refs and None not in references else text

    def end(self):
        self.closing = True
        self.feed.close()


class LiveSession:
    def __init__(self, service, mode, avatars, conversation_id):
        from shared.utils import live_stream
        self.service, self.mode, self.avatars = service, mode, avatars
        self.by_name = {avatar["name"].lower(): avatar for avatar in avatars}
        self.store, self.plugin = service.store, service.plugin
        self.cast_ids = [avatar["id"] for avatar in avatars]
        self.conversation_id = conversation_id
        self.session_dir = self.store.conversation_dir(conversation_id)  # its transcript, clips, recordings and uploads
        self.deepy_dir = self.store.deepy_dir(conversation_id)
        self.resumed = (self.deepy_dir / "session.json").is_file()
        self.keep_models = False  # set when another session starts at once: the models stay loaded for it
        self.ready = False  # the session spoke or listened once: everything is loaded
        self.alive, self.stopping, self.finished = True, threading.Event(), threading.Event()
        self.last_user_text = ""
        self.media = {}  # what the user shared: gallery id -> path
        self.showing = {}  # avatar id -> the direction of its last show, kept for its next line
        self.table = self.store.table(conversation_id)  # avatar id -> the media its character put on its table for the user (put_on_table)
        self.shows = self.store.shows(conversation_id)  # avatar id -> the images it took last (show): a resumed conversation gives them back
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
        self.speech_rates = {}  # voice -> characters spoken per second, measured on its lines
        self.lateness = 0.4  # the largest lateness of the avatar's frames within its recent lines, in seconds (the first lines: one chunk's jitter)
        self.failures = 0
        self.marks = {}
        self.refs = {}  # avatar id -> reference positions of its current run (show)
        self._after_say = False  # Deepy goes on after lines said (its turn ends, or it does what they announced): the status stays "listening"
        self._job_said = False  # Deepy's turn said lines: the plain text it ends the turn with is not spoken
        self._turn_running = False  # Deepy works on a turn (its job is held between turns: the next one is a steering message)
        self._silence = None  # (group) the timer of a silent user's request
        self._speech_done = threading.Event()
        self._speech_done.set()
        self._interrupt = threading.Event()
        self._job_lock = threading.Lock()
        self._warming = threading.Lock()  # held while the cast warms up at launch: the first lines wait for it
        # avatar_say calls Deepy wrote together in one answer (a batch) run one after the other before it reads their results: each call's
        # "running" event says whether Deepy thought since the previous one (_follow_job); a call of the batch after one that returned the
        # user's words is cancelled (_unread_reply)
        self._calls, self._call_seq, self._call_used, self._call_batched, self._thought, self._unread_reply = threading.Condition(), 0, 0, False, True, False
        self._call_ids = set()
        self._tool, self._superseded = None, set()  # the tool Deepy runs now (its events), the jobs cancelled for a new request
        self.gpu = GpuHolds(self.plugin.deepy, service.face.make_room)

    # ------------------------------------------------------------------------------------------------------------------------ state

    def describe(self):
        return {"mode": self.mode, "cast": self.cast_ids, "alive": self.alive, "ready": self.ready, "resumed": self.resumed, "conversation": self.conversation_id, "clips": self.clips[-200:],
                "streams": {avatar: run.stream_id for avatar, run in list(self.runs.items()) if run.stream_id is not None and not run.ended.is_set()},
                "speaking": self.speaking_avatar, "transcript": list(self.transcript), "table": self.table_view()}

    def table_view(self):
        return {avatar: [{key: item[key] for key in ("key", "kind", "name")} for item in items] for avatar, items in self.table.items()}

    def put_on_table(self, speaker, media, clear=False):
        """The "table" action: media [(path, kind)] put on the virtual table below the speaker's card (the user opens, plays and keeps them);
        a character keeps its last TABLE_ITEMS."""
        avatar = self.by_name.get(str(speaker or "").strip().lower()) or self._addressed()
        new = {os.path.normcase(path) for path, _ in media}
        items = [] if clear else [item for item in self.table.get(avatar["id"], []) if os.path.normcase(item["path"]) not in new]
        items += [{"key": uuid.uuid4().hex[:10], "path": path, "kind": kind, "name": Path(path).name} for path, kind in media]
        self.table[avatar["id"]] = items[-TABLE_ITEMS:]
        self.store.save_table(self.conversation_id, self.table)
        self.service.publish({"type": "table", "avatar": avatar["id"], "items": self.table_view()[avatar["id"]]})
        return {"status": "done", "note": f"On {avatar['name']}'s table, in front of the user, who can open, play and keep them. Go on with avatar_say."}

    def status(self, phase, text=""):
        self.ready = self.ready or phase in ("speaking", "listening", "hearing")  # launched: the page's start card goes
        self.service.publish({"type": "status", "phase": phase, "text": text})

    def say_line(self, role, name, text, avatar=None):
        entry = {"id": uuid.uuid4().hex[:10], "role": role, "name": name, "text": text, "avatar": avatar, "time": time.time()}
        self.transcript.append(entry)
        self.store.append(self.conversation_id, "transcript.jsonl", entry)
        self.service.publish({"type": "transcript", **entry})
        return entry

    def add_clip(self, clip):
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

    def _main(self):
        try:
            with self.gpu.holding("start"):  # no generation starts meanwhile: the models loaded beside (an idle model of the queue) leave
                self.plugin.hold_main_profile(GUEST_PROFILE, keep=OWN_MODELS)
            self.status("loading", "Loading the voice and the ears")
            self.service.voice.load(lambda text: self.status("loading", text))
            self.service.ears.load()
            if self.stopping.is_set():
                return
            self.status("loading", "Waking up Deepy")
            with self._warming:
                self._start_job(self._opening_request())
                self._warm_cast()
            if not self.ready and self.service.status["phase"] == "loading":
                self.status("loading", self._launch_left())
            self.stopping.wait()
        except Exception as error:
            tqdm.write("[Avatar] The session could not start:\n" + traceback.format_exc())
            self.service.publish({"type": "error", "text": f"The session could not start: {error}"})
        finally:
            try:
                self._shutdown()
            finally:
                self.finished.set()

    def _opening_request(self):
        user = self.store.config().get("user_name") or "the user"
        brief = cast_brief(self.avatars, user)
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
        self._job_said = self._after_say = False
        with self._job_lock:
            self._turn_running = True
            if self.job is not None and not self.job.done():
                self.job.steer(request)
                return
        avatar = self.avatars[0]
        assistant = ({"name": avatar["name"], "persona": avatar["personality"]} if len(self.avatars) == 1 else
                     {"name": " & ".join(a["name"] for a in self.avatars), "persona": "You voice several characters, each with the personality described in the conversation."})
        title = " & ".join(a["name"] for a in self.avatars)
        # the cast's own workspace (its media in the plugin's folder): the same for every session of the cast, a fresh start included
        workspace = self.plugin.deepy.ensure_workspace(f"Avatar · {title}", str(self.store.media / self.store.cast_key(self.cast_ids)))
        shared_memory = self._shared_memory()
        with self._job_lock:
            self.job = self.plugin.deepy.run(request, session_dir=self.deepy_dir, workspace=workspace, title=f"Avatar - {title}",
                                             instructions=INSTRUCTIONS + (MEMORY_RULES if shared_memory else ""), assistant=assistant, thinking=THINKING,
                                             beside_generation=True, shared_memory=shared_memory, hold=True)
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
                    if self._tool not in ("avatar_say", "avatar_show", "avatar_listen") and self._after_say:  # it does what its lines announced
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
        stopping = self.stopping.is_set()
        lines, images = written_calls(reply)
        if images and not stopping:  # a show call written as text
            tqdm.write(f"[Avatar] Deepy wrote its 'show' call as text: {self.plugin.avatar_show(images, speaker=(lines or [{}])[0].get('speaker', ''))}")
        prose = self._prose_lines(reply) if reply and not lines and not self._job_said else []
        played = not stopping and bool(lines or prose)
        if played:  # Deepy out of VRAM at once (back from reserved RAM at its next turn): the avatar finds its VRAM in one go
            self.plugin.deepy.release_vram(timeout=10, beside_generation=True)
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
        if media:
            request += "\nShared media: " + ", ".join(f"{item['id']} ({item['kind']}, {item['name']})" for item in media)
        return f"{request}\n\n({messages[-1]['note']})"

    def _wait_silence(self):
        """A group conversation goes on while the user stays silent: after a silence, a new request lets the characters talk together."""
        silence = SILENCE_SECONDS[self.mode]
        if silence is None:
            return
        def go_on():
            with self._job_lock:
                if self._turn_running or self.stopping.is_set() or self._silence is not timer or not self.inbox.empty():
                    return
                self._turn_running = True
            self._start_job(f"(The user said nothing for {int(silence)} seconds: let the characters talk to each other, briefly, then end your turn.)")
        timer = self._silence = threading.Timer(silence, go_on)
        timer.daemon = True
        timer.start()

    def stop(self):
        if self.stopping.is_set():
            return
        self.stopping.set()
        self.inbox.put(None)
        self._interrupt.set()

    def _shutdown(self):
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
        self.gpu.close()
        if not self.keep_models:  # (another session starts at once: they stay loaded for it)
            self.service.release_models()
            self.plugin.hold_main_profile(None)
        self.status("idle", "Session ended")
        self.service.publish({"type": "session", "session": None})

    # ------------------------------------------------------------------------------------------------------------------------ avatar runs

    def face_model(self):
        """The avatar's model type, loading config and memory profile (the plugin's settings, Profile 1 by default: its blocks kept in VRAM by
        the dynamic preload; streamed at every chunk, as in profiles 2, 4 and 5, it runs at a quarter of real time)."""
        config = self.store.config()
        return *face_model(config), auto_profile() if config["memory_profile"] == "auto" else config["memory_profile"]

    def _shape(self, avatar, config):
        """(the shape of avatar's run, the size it is made at) for config."""
        resolution, upscale = render_plan(config)
        return (self.service.face.size(avatar["portrait"], resolution, face_model(config)[0]), config["kv_cache"], upscale), resolution

    def end_runs(self):
        """The characters' runs end (each one starts again at its next line)."""
        runs = [run for run in self.runs.values() if not run.ended.is_set()]
        for run in runs:
            run.end()
        for run in runs:
            run.ended.wait(30)

    def _warm_cast(self):
        """At launch, while Deepy loads and writes its greeting: every character's run started and warmed up in turn (its cache filled, its
        graphs captured, its first idle loop made), then resting. No character then waits for its warmup at its first line: the runs are
        made in turns. Characters of another video size than the first one's warm up at their first line (they cannot share its caches)."""
        config = self.store.config()
        first = self._shape(self.avatars[0], config)[0]
        for avatar in [avatar for avatar in self.avatars if self._shape(avatar, config)[0] == first]:
            run = self._start_run(avatar)
            if run is None:
                return
            deadline = time.monotonic() + LAUNCH_SECONDS  # (its model loaded the first time: minutes from a cold drive)
            saved = [image for image in self.shows.get(avatar["id"], {}).get("images", ()) if os.path.isfile(image[0])]
            if saved:  # a resumed conversation: the character takes back the images it had (its warmup, and its spare loop, made with them)
                while run.feed.stream is None and not run.ended.is_set() and not self.stopping.is_set() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if run.feed.stream is not None:
                    self._take_images(run, avatar, [tuple(image) for image in saved])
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
        """Deepy is about to think: the avatar gives the GPU back at its next read instead of after its reads of silence."""
        run = self.run
        if run is not None and not run.ended.is_set():
            run.feed.rest()

    def _start_run(self, avatar):
        """The run of avatar's character, made the current one: the run kept since its last line (its video goes on where it was, without a
        warmup), or a new one (its warmup first). The character who spoke before rests (its run gives the GPU back at its next read and
        idles). The model makes videos in turns only of one size and KV cache (they share its caches): the runs of another end first."""
        if self.stopping.is_set():
            return None
        previous, run = self.run, self.runs.get(avatar["id"])
        if previous is not None and previous is not run and not previous.ended.is_set():
            previous.feed.rest()
        if run is not None and not run.ended.is_set():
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
            other.ended.wait(30)
        self.status("loading" if previous is None else self.service.status["phase"], f"Bringing {avatar['name']} on screen")
        self.run = self.runs[avatar["id"]] = AvatarRun(self, avatar, shape, resolution)
        self.refs.pop(avatar["id"], None)
        self.run.start()
        self.service.publish({"type": "cast", "active": avatar["id"]})
        return self.run

    def on_run_ended(self, run):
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
        threading.Thread(target=self._restart, args=(run.avatar,), daemon=True).start()  # the 10 minutes reached, or a failure: go on

    def _restart(self, avatar):
        self.run = None
        self._start_run(avatar)

    def on_speech_read(self, run):
        """The avatar read speech: the first time after the user's input, the turn's lag is measured."""
        marks = self.marks
        if "input" in marks and "avatar" not in marks:
            marks["avatar"] = time.perf_counter()
            parts = {name: marks[end] - marks[start] for name, start, end in (("ears", "input", "heard"), ("mind", "heard", "said"), ("voice", "said", "voiced"),
                                                                               ("avatar", "voiced", "avatar")) if start in marks and end in marks}
            self.service.publish({"type": "timing", "parts": parts, "total": marks["avatar"] - marks["input"], "lead": LEAD_SECONDS})

    def on_speaking(self, run, speaking):
        if not speaking and self.speaking_avatar != run.avatar["id"]:  # (the previous speaker's last read, after the next one started)
            return
        self.speaking_avatar = run.avatar["id"] if speaking else None
        self.service.publish({"type": "speaking", "avatar": self.speaking_avatar})

    # ------------------------------------------------------------------------------------------------------------------------ the user

    def user_input(self, text, media=(), source="text", started=None):
        text = " ".join(str(text or "").split())
        if not text and not media:
            return
        self.marks = {"input": started or time.perf_counter()}
        _TRACE["t0"] = time.perf_counter()
        _trace_encoder()
        trace("user input")
        self.last_user_text = text
        self.media.update({item["id"]: item["path"] for item in media})
        self.marks["heard"] = time.perf_counter()
        self.say_line("user", self.store.config().get("user_name") or "You", text or "(shared " + ", ".join(item["name"] for item in media) + ")")
        images = [item["id"] for item in media if item["kind"] == "image"]
        note = BRIEF + (f' To hold up, show or wear a shared image on screen, first call avatar_show(images={images}, action="<Subject1> holds up <Image1> to the camera.").' if images else "")
        message = {"user": text or None, "note": note, **({"media": [{"id": item["id"], "kind": item["kind"], "name": item["name"]} for item in media]} if media else {})}
        self._silence = None  # (a silent user's request no longer due)
        self._rest_avatar()  # Deepy answers: the avatar gives the GPU back at its next read (its idle loop cut short)
        with self._job_lock:
            job = self.job
            busy = job is not None and self._turn_running  # Deepy works on a turn
            working = busy and self._speech_done.is_set() and self._tool not in (None, "avatar_say", "avatar_show", "avatar_listen", "avatar_table")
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

    def hear(self, path, started=None):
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
        self.user_input(text, source="voice", started=started)
        return text

    # ------------------------------------------------------------------------------------------------------------------------ Deepy's turns

    def _call_started(self, data):
        """An avatar_say call starts (its "running" event, emitted just before Deepy calls it): whether Deepy wrote it with the previous one."""
        if data.get("name") != "avatar_say" or str(data.get("label", "")).startswith("Preparing") or data.get("id") in self._call_ids:
            return
        self._call_ids.add(data.get("id"))
        with self._calls:
            self._call_seq, self._call_batched, self._thought = self._call_seq + 1, not self._thought, False
            self._calls.notify_all()

    def _batched(self):
        """Whether this avatar_say call was written in one answer with the previous one (Deepy did not read its result): its "running" event
        is processed first (it comes before the call, after any "thinking" since the previous one)."""
        with self._calls:
            started = self._calls.wait_for(lambda: self._call_seq > self._call_used, timeout=1.0)
            self._call_used = self._call_seq
            return bool(started) and self._call_batched

    def say(self, lines, cancelled):
        """The "say" action: plays the lines and returns once they are said (Deepy does what they announced, or ends its turn: the user's next
        words start its next one), with the user's words if they spoke meanwhile. Returns the result Deepy reads."""
        if self.stopping.is_set():
            return {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}
        if self._batched() and self._unread_reply:  # written before Deepy read the user's words that an earlier call of the answer returned
            return {"status": "cancelled", "cancelled": [{"speaker": avatar["name"], "speech": speech} for avatar, _, speech, _ in self._planned_lines(lines)],
                    "note": "Not said: written in one answer with an earlier avatar_say whose result holds the user's words. Answer them."}
        self.marks["said"] = time.perf_counter()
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
            result = {"status": "said", "note": SAID}
        self._unread_reply = bool(result.get("user") or result.get("media") or result.get("interrupted"))
        if self._unread_reply:  # the user's words to answer: Deepy takes the GPU at the avatar's next read
            self._rest_avatar()
        # otherwise the avatar listens its reads of silence first (the pause's own idle loop): Deepy reloads once it is idle, during the
        # user's turn (their words make it rest at once)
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
            try:
                message = self.inbox.get(timeout=0.2)
            except queue.Empty:
                if deadline is not None and time.monotonic() > deadline:
                    return {"user": None, "note": f"The user said nothing for {int(silence)} seconds: let the characters talk to each other, briefly."}
                continue
            if message is None:
                return STOPPED
            self._after_say = False
            self.status("thinking", "")
            self._unread_reply = True
            return message

    def _planned_lines(self, lines):
        """The lines to speak: (avatar, voiced text with its emotion cues, text shown, direction). A show's direction lasts through its
        avatar's next line unless that line names images itself."""
        planned, shown_to = [], set()
        for line in merge_lines(lines):
            avatar = self.by_name.get(str(line.get("speaker", "")).strip().lower()) or self.avatars[0]
            voiced, speech = voice_cues(" ".join(EMOJI.sub("", str(line.get("speech", ""))).split()))
            if not speech:
                continue
            action = str(line.get("action", "")).strip()
            shown = "" if avatar["id"] in shown_to else self.showing.get(avatar["id"], "")
            shown_to.add(avatar["id"])
            if shown and "<Image" not in action:
                action = f"{shown} {action}".strip()
            planned.append((avatar, voiced, speech, action or SPEAKING))
        return planned

    def _encode_directions(self, lines):
        """The lines' directions encoded in one pass before the first line (the text encoder streamed once), as the captions the model builds
        from them with the references each line's run will have (a run started for a line has none, a run kept keeps its own): the chunk that
        takes each direction finds it in the text encoder's cache instead of encoding it while the voice waits for the GPU."""
        from models.vidu_s3.captions import build_avatar_caption
        face = self.service.face
        if face.model is None:  # loaded by the first run, whose chunk encodes its direction
            return
        captions = []
        for avatar, _, _, action in lines:
            run = self.runs.get(avatar["id"])
            refs = () if run is None or run.ended.is_set() else tuple(self.refs.get(avatar["id"], ()))
            captions.append(build_avatar_caption(run._caption(action, refs, DIRECTION_SECONDS) if refs else action, len(refs), DIRECTION_SECONDS, continuing=True))
        with self.turn.hold():  # between the runs' chunks
            face.encode_directions(captions)

    def _interrupted(self):
        """The user spoke since the lines started, or since Deepy wrote them (their words wait in the inbox)."""
        return self._interrupt.is_set() or not self.inbox.empty()

    def _speak_lines(self, lines, cancelled=lambda: False):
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
            for index, (avatar, voiced, speech, action) in enumerate(lines):
                if self.stopping.is_set():
                    return {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}
                if self._interrupted():  # before a line starts (the next character's warmup included): it and the next ones are not said
                    return self._cut_off(lines, index)
                run = self._start_run(avatar)
                if run is None:
                    break
                deadline = time.monotonic() + WARMUP_SECONDS  # the avatar's first chunks (graph capture, weights pinned) run on silence, not on speech
                while run.feed.reads < WARMUP_READS and not run.idle and not run.ended.is_set() and not self.stopping.is_set() and not self._interrupted() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if self._interrupted():
                    return self._cut_off(lines, index)
                self.showing.pop(avatar["id"], None)  # (its direction joined to this line)
                self._instruct(run, action)
                entry = self.say_line("avatar", avatar["name"], speech, avatar["id"])  # (the page shows it from its first words heard, as they are heard)
                run.begin_line(entry)
                self.status("speaking", avatar["name"])
                first = []

                def sink(audio, run=run):
                    if not first:
                        first.append(1)
                        self.marks.setdefault("voiced", time.perf_counter())
                    run.feed.push(audio)
                turn = run.turn if not run.ended.is_set() else None
                trace(f"voice start ({len(speech)} chars)")
                seconds = self.service.voice.speak(voiced, avatar.get("voice"), sink, turn=turn, cancelled=lambda: self._interrupted() or self.stopping.is_set() or cancelled(),
                                         ahead=lambda run=run: run.feed.pending_seconds, rest=index + 1 == len(lines))
                trace("voice end")
                self.service.publish({"type": "line_audio", "id": entry["id"], "avatar": avatar["id"], "seconds": round(seconds, 3)})  # its speech's length: the page's text ends with it
                # the line plays to its end (the next line, or the next character, waits for it)
                while run.feed.pending_seconds > 0 and not run.ended.is_set():
                    if self._interrupted() or self.stopping.is_set() or cancelled():
                        break
                    time.sleep(0.05)
                if self._interrupted():
                    run.feed.clear()
                    return self._cut_off(lines, index + 1, run)
                if index + 1 < len(lines) and lines[index + 1][0]["id"] != avatar["id"]:  # another character speaks next: this run ends at once (the
                    continue  # chunk of its last words, being made, is still shown; its player plays out what it has)
                if self.store.config()["idle_animation"]:  # its speech is read: the silence is directed from its first read (a next line replaces it)
                    run.instruct_idle(self.refs.get(run.avatar["id"], ()))
                else:
                    self._instruct(run, LISTENING)
                time.sleep(CHUNK_SECONDS + LEAD_SECONDS)  # its last half second is still on screen
        except Exception:
            if not self.stopping.is_set():  # (not left "speaking": a failed line, Deepy told by its tool's error)
                self.status("listening", "")
            raise
        finally:
            self._speech_done.set()
            self.service.voice.rest()  # (lines cut off: the voice kept for the next line gives its VRAM back)
            if self.run is not None and not self.stopping.is_set() and not self.run.idle_sent:
                self._instruct(self.run, LISTENING)
            self.gpu.free("speech")
        return None

    def _cut_off(self, lines, start, run=None):
        """What Deepy reads when the user spoke before its lines ended: the user's words, its lines never said nor shown (from start), and
        the character cut off in the middle of a line (run): the line's entry in the conversation keeps what it had said (removed if
        nothing), estimated from the seconds of it the avatar read."""
        result = {"interrupted": True, **(self._take_message() or {"user": None})}
        notes = ["The user spoke before your lines ended."]
        if run is not None and run.line is not None:
            entry = run.line
            words, rate = entry["text"].split(), self.speech_rates.get(run.avatar["voice"], SPEECH_RATE)
            said = " ".join(words[:round(len(words) * min(1.0, run.spoken * rate / max(1, len(entry["text"]))))])
            if said != entry["text"]:
                self.cut_line(entry, said)
            result["cut_off"] = {"speaker": run.avatar["name"], "said": said}
            notes.append(f"{run.avatar['name']} was cut off: cut_off.said is about what they said.")
        cancelled = [{"speaker": avatar["name"], "speech": speech} for avatar, _, speech, _ in lines[start:]]
        if cancelled:
            result["cancelled"] = cancelled
            notes.append("The lines in cancelled were never said nor shown.")
        result["note"] = " ".join(notes + [result.get("note") or ""]).strip()
        return result

    def cut_line(self, entry, said):
        """A line the user cut off: its entry in the conversation keeps what was said ("…" after it), or goes when nothing was."""
        if said:
            entry["text"] = said + "…"
            self.store.update_entry(self.conversation_id, "transcript.jsonl", entry["id"], {"text": entry["text"]})
            self.service.publish({"type": "transcript", **entry})
        else:
            self.transcript = collections.deque((item for item in self.transcript if item.get("id") != entry["id"]), maxlen=self.transcript.maxlen)
            self.store.update_entry(self.conversation_id, "transcript.jsonl", entry["id"], None)
            self.service.publish({"type": "transcript_removed", "id": entry["id"]})

    def _play_written(self, lines):
        """Lines Deepy's turn ended with outside a say call: played, then the next input starts a new request (user_input)."""
        self.marks.setdefault("said", time.perf_counter())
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
        action = re.sub(r"(?<!<)\b(Subject\d|Image\d)\b(?!>)", r"<\1>", action or "")
        if "<Image" not in action:  # a direction that does not name the images cannot use them
            action = "<Subject1> holds up <Image1> to the camera, smiling."
        refs = self._take_images(run, avatar, images[:3], action)
        self.shows[avatar["id"]] = {"images": [list(image) for image in images[:3]], "action": action}
        self.store.save_shows(self.conversation_id, self.shows)
        return {"status": "done", "references": len(refs), "note": f"{avatar['name']} uses them from now on; go on with say."}

    def _take_images(self, run, avatar, images, action=None):
        """A character's run takes images [(path, description, use)] as references from its next chunk: with this direction for its next line
        (show), or listening with them (a resumed conversation gives a character the images it had)."""
        from PIL import Image
        refs = run.feed.stream.add_references([Image.open(path).convert("RGB") for path, _, _ in images])
        run.references.update({ref: {"description": description, "use": use} for ref, (_, description, use) in zip(refs, images)})
        self.refs[avatar["id"]] = refs
        if action is not None:
            self.showing[avatar["id"]] = action
        self._instruct(run, action or LISTENING_STILL, refs)
        self.service.publish({"type": "refs", "avatar": avatar["id"], "count": len(refs)})
        return refs


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
