# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A live session: a Deepy Prime conversation (one long plugin job whose turns are the toolbox's "say" calls: each plays the characters' lines,
then waits for the user and returns what they said), the avatar (Vidu S3 Avatar Mini in an offload object of the plugin's own, outside the
queue: its runs read a LiveFeed this session fills with the voice's speech, the page shows their frames), the voice (ZONOS3 Mini) and the ears
(Whisper) kept loaded beside it. The queue stays free for generations using face.GUEST_PROFILE."""
import base64
import collections
import copy
from contextlib import nullcontext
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

from shared.deepy.assets import TRANSCRIBER_REGISTRY_NAMES
from shared.deepy.model_downloads import template_models
from shared.deepy.reply_preview import ReplyPreview

from . import presets
from .activity import Activity
from .checkpoints import Checkpoints, playback_state
from .face import GUEST_PROFILE, REGISTRY_NAME as FACE_REGISTRY, Face, GpuHolds, dlss_intensity
from .presets import CAST_VIDEO_GUIDANCE, GROUP_BATCH, INSTRUCTIONS, LISTENING, LISTENING_BLINK, LISTENING_POSES, LISTENING_SILENT, LISTENING_STILL, MEMORY_RULES, REPLY_LENGTHS, SPEAKING, UNHEARD, UNHEARD_NOTE, USER_VOICES, VIDEO_DURATION_GUIDANCE, VIDEO_OFF, VIDEO_ON, VOICE_GROUP_BATCH, VOICE_INSTRUCTIONS, VOICE_TOOLS, VOICES, cast_brief, cast_persona
from .recorder import Recorder
from .presets import PORTRAIT_FEATURES
from .residency import VideoResidency
from .playback import Playback, SPEECH_RATE
from .store import DEEPY_ENGINES, MAX_GROUP, PDD_WEIGHTS, RENDER_MODES, RESOLUTIONS, TEXT_ENCODERS, UPSCALERS, VOICE_WEIGHTS, WEIGHTS, require_portrait, saved_upscaling, saved_weights
from .tts import AVATAR_RATE, REGISTRY_NAME as VOICE_REGISTRY, SpeechDraft, Transcriber, Voice, VoiceDelivery, voice_cues

FPS = 24
HEAD_SECONDS = 1 / FPS  # the avatar's soundtrack starts after its head frame
CHUNK_SECONDS = 0.5
CHUNK_FRAMES = round(CHUNK_SECONDS * FPS)
LEAD_MARGIN = 0.1  # the page's playout delay beyond what the avatar's pace needs (lead events): its chunks' jitter
SILENCE_SECONDS = {"solo": None, "group": 14.0}  # a silent user: a new request lets the characters go on (a group); one avatar waits for the user
MAX_RUN_FAILURES = 3
_TRACE = {"t0": None}  # TEMPORARY latency trace (WANGP_SOULMANCER_TRACE=1): times from the user's last input


def trace(message):
    if os.environ.get("WANGP_SOULMANCER_TRACE", os.environ.get("WANGP_AVATAR_TRACE")) and _TRACE["t0"] is not None:
        tqdm.write(f"[Soulmancer trace +{time.perf_counter() - _TRACE['t0']:6.2f}s @{time.perf_counter():.2f}] {message}")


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
RUN_FRAMES = 24 * 86400 + 1  # a day: a run lasts as long as its character stays (the model looks at its last seconds only)
OWN_MODELS = (FACE_REGISTRY, VOICE_REGISTRY, *TRANSCRIBER_REGISTRY_NAMES.values())  # kept when a session starts (another one ended just before: switching avatars)
WARMUP_READS = 7  # a run's first reads, on silence before its first line: the 7th chunk fills the avatar's cache, from which its blocks run as CUDA graphs (captured at chunks 6 and 7: not during the line)
IDLE_READS, LOOP_READS = 6, 5  # the avatar stops after 3 s of silence; the page loops its last 2.5 s (reads 1-5 of the silence)
STAGE_IDLE_READS = 4  # one settling read and a three-read silent loop
# after a line the silence is directed read by read (IDLE_PLAN, from its first read): no blink for 3 reads, one blink, then none; the page
# loops the stretches without a blink and crosses the blink now and then (the model left to itself blinked about once a second)
BLINK_READ = 3
IDLE_PLAN = ((LISTENING_STILL, BLINK_READ * CHUNK_SECONDS), (LISTENING_BLINK, CHUNK_SECONDS), (LISTENING_STILL, DIRECTION_SECONDS))
THINKING = True  # without thinking, the LM degenerates after tool results (JSON, repetition)


def reply_brief(run, preferences="", avatars=(), video=True):
    """Only adapt the standard length, and only when the user opted in. Use the existing video timings."""
    length = "one to three short spoken sentences (under 50 words)"
    if preferences == "adaptive" and run is not None and run.pace_revision == run.session.pace_revision:
        # Completed batches count at their average cost per half-second. Ignore a lone stall.
        gaps = sorted(list(run._speech_chunks))
        if len(gaps) >= 4:
            typical = gaps[(len(gaps) - 1) // 2]
            if typical >= CHUNK_SECONDS * 1.6:
                length = "one short sentence per speaker (about 12 words)"
            elif typical >= CHUNK_SECONDS * 1.15:
                length = "one or two short sentences per speaker (under 25 words)"
    if len(avatars) > 1 and any(a.get("reply_length") in REPLY_LENGTHS for a in avatars):
        sizes = " ".join(f'{a["name"]}: {REPLY_LENGTHS.get(a.get("reply_length"), length)}.' for a in avatars)
        instruction = f"For casual conversation follow each speaker's length separately. {sizes}"
    else:
        if len(avatars) == 1:
            length = REPLY_LENGTHS.get(avatars[0].get("reply_length"), length)
        instruction = f"For casual conversation, prefer {length}."
    if len(avatars) > 1:
        speak = GROUP_BATCH if video else VOICE_GROUP_BATCH
    elif video:
        speak = 'Call soulmancer_say once, then soulmancer_listen. Use speech for words, animation for performances and speech="" for silence.'
    else:
        speak = "Call soulmancer_say with your reply in speech before calling soulmancer_listen."
    return (f"{speak} Plain text is silent. {instruction} "
            "Give the full requested reply for stories, explanations, exact wording or a requested length.")


SAID = "Visual changes are unverified. Playback may continue. Do announced work now and speak the result, otherwise call soulmancer_listen."
VOICE_SAID = SAID.replace("Visual changes are unverified. ", "")
SILENT_ACTION_DONE = "The silent performance is the reply. Playback may continue. Stay silent and call soulmancer_listen now."
PLAYBACK_CUT = ("Playback overrides the script for every speaker. Only 'heard' reached the user on the partial line. "
                "Treat its remaining words and all discarded lines as unwritten, even for jokes or reactions.")
INTERRUPTED = PLAYBACK_CUT + " Answer the new request first. If the user addresses one speaker, only that speaker replies."
STOPPED = {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}


SPEECH_KEYS = ("speech", "message", "text")
VISUAL_KEYS = ("action", "outfit", "background", "props", "new_look", "animation")
TABLE_ITEMS = 3  # the media a character keeps on its table (the oldest leave)
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")  # not spoken
DEEPY_LOADING = re.compile(r"(Please Wait While )?Loading|Starting Deepy|Preloading|Moving Weights", re.IGNORECASE)  # Deepy's model loading: the avatar wakes up


def python_calls(text):
    """soulmancer_say(...) / soulmancer_show(...) calls written as Python text: [(start, end, arguments dict)], literal keyword arguments only."""
    import ast
    calls = []
    for match in re.finditer(r"soulmancer_?(?:say|show)\w*\s*\(", text):
        for end in [index + 1 for index in range(match.end(), min(len(text), match.end() + 4000)) if text[index] == ")"]:
            try:
                node = ast.parse(text[match.start():end], mode="eval").body
            except SyntaxError:
                continue
            if isinstance(node, ast.Call):
                arguments = {}
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):  # soulmancer_say("words")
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
        if "speech_timing" in value:
            scene["speech_timing"] = value["speech_timing"]
        if isinstance(value.get("lines"), list):
            lines.extend({**scene, **line} if isinstance(line, dict) else {**scene, "speech": str(line)} for line in value["lines"] if isinstance(line, (dict, str)))
        else:
            speech = next((value[key] for key in SPEECH_KEYS if isinstance(value.get(key), str)), "")
            if value.get("animation"):
                scene["animation"] = value["animation"]
            if speech or "animation" in scene:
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
    for line in lines:
        if line.get("animation"):
            try:
                animation_segments(line)
            except ValueError:
                del line["animation"]  # recover any real words even if the written timeline was incomplete
    return [line for line in lines if str(line.get("speech", "")).strip() or line.get("animation")], shows


def merge_lines(lines):
    """A character's lines in a row as one line (their speech joined, their actions one after the other): no pause and no listening pose
    between them (Deepy splits an answer into several lines now and then)."""
    merged = []
    for line in lines:
        previous = merged[-1] if merged else None
        if (previous is not None and not (previous.get("animation") or line.get("animation"))
                and str(previous.get("speaker", "")).strip().lower() == str(line.get("speaker", "")).strip().lower()):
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
    # Keep both parts of an ordered request in the same encoder pass. Each
    # gets its own audio clock, playback cursor and interruption boundary.
    scheduled = []
    for line in merged:
        timing = line.get("speech_timing", "during")
        if line.get("animation") and str(line.get("speech") or "").strip() and timing in ("before", "after"):
            movement = dict(line, speech="")
            words = dict(speaker=line.get("speaker", ""), speech=line["speech"])
            scheduled.extend((words, movement) if timing == "before" else (movement, words))
        else:
            scheduled.append(line)
    return scheduled


def spoken_fallback(text, limit=1200):
    """Plain text Deepy ended a turn with (without thinking, it often answers after a tool result in prose rather than with soulmancer_say): what
    the character says, markdown removed and cut at a sentence end near the limit. Nothing for text holding JSON or tool markup."""
    import re
    text = str(text or "")
    if not text.strip() or any(mark in text for mark in ("{", "}", "<tool", "```", "soulmancer_say")):
        return ""
    text = re.sub(r"^\s*(?:#+|[-*•]|\d+[.)])\s+", "", text, flags=re.MULTILINE)
    # Keep starred words until voice_cues can apply the same emphasis as in a say call.
    lines = [line.strip() for line in re.sub(r"[_`#>]", "", text).splitlines() if line.strip().strip("*\\ ")]
    text = " ".join(line if line.rstrip("*\\")[-1] in ".!?:;," else line + "." for line in lines).lstrip(" .,;:!?-")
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


class SoulmancerService:
    """The plugin's live sessions, one at a time, and what the pages see of them."""

    def __init__(self, plugin, store):
        self.plugin, self.store = plugin, store
        self.checkpoints = None
        self.bus = EventBus()
        self.diagnosing = False
        self.run_lock = threading.RLock()  # a settings update and the retirement of the runs using the old settings are one operation
        self.ears, self.face = Transcriber(), Face(plugin)
        self.voice = Voice(plugin, before_resume=self.face.prepare_voice)
        self.session, self.saying = None, {}  # (saying: the voice messages being said, their ids and LiveWords)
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

    def delete_conversation(self, conversation_id):
        from shared.deepy.plugin_jobs import deleting_workspace
        from .theater import play_folder
        # Serialize the last-conversation check with starts, exports and other deletes.
        with self._lock:
            if self.session and self.session.conversation_id == conversation_id and not self.session.finished.is_set():
                raise RuntimeError("End this session before deleting it.")
            if self.export and self.export["conversation"] == conversation_id and self.export["state"] == "running":
                raise RuntimeError("Wait for the export to finish before deleting it.")
            store = self.store
            info = store.conversation_info(conversation_id)
            if info.get("theater") or info.get("performance"):
                folder = play_folder(store, conversation_id)
            elif info.get("cast"):
                folder = store.media / store.cast_key(info["cast"])
                if store.workspace_conversations(folder.resolve()) != [conversation_id]:
                    folder = None
            else:
                folder = None
            with deleting_workspace(folder) if folder is not None else nullcontext():
                store.delete_conversation(conversation_id)
                if store.conversation_dir(conversation_id).exists():
                    raise RuntimeError("Some files are still in use. Close the recording and try again.")
            self._forget_conversations([conversation_id])
        self.publish(self.snapshot())

    def _forget_conversations(self, conversations):
        if self.checkpoints is not None and self.checkpoints.conversation in conversations:
            self.checkpoints.clear()
            self.checkpoints = None
        if self.session and self.session.conversation_id in conversations:
            self.session = None
        if self.export and self.export["conversation"] in conversations:
            self.export = None

    def trash_workspace(self, folder, conversations):
        if not self._lock.acquire(blocking=False):
            raise ValueError("Wait for the session to finish starting or stopping.")
        try:
            session = self.session
            if session and session.conversation_id in conversations and not session.finished.is_set():
                raise ValueError("End this session before deleting its workspace.")
            if self.export and self.export["conversation"] in conversations and self.export["state"] == "running":
                raise ValueError("Wait for the export to finish before deleting this workspace.")
            self.store.trash_workspace(folder, conversations)
            self._forget_conversations(conversations)
        finally:
            self._lock.release()
        self.publish(self.snapshot())

    # ------------------------------------------------------------------------------------------------------------------------ export

    def export_conversation(self, conversation_id, *, clean=False, subtitles=False, ultra=False):
        """Makes the conversation's video in the background (export.build), its progress published as "export" events."""
        folder = self.store.conversation_dir(conversation_id)
        if not folder.is_dir():
            raise ValueError("This conversation does not exist.")
        with self._lock:
            if self.diagnosing:
                raise RuntimeError("Wait for Soulmancer diagnostics or cancel the test.")
            if self.export is not None and self.export["state"] == "running":
                raise RuntimeError("A conversation is being exported: wait for it to end.")
            if self.session and self.session.alive and self.session.theater and self.session.theater.edit:
                raise RuntimeError("Wait for the edit to finish before exporting.")
            self._export_cancel = threading.Event()
            if ultra:
                if not self.store.conversation_info(conversation_id).get("draft_video"):
                    raise ValueError("Choose a performance recorded with Preview quality.")
                if self.session and not self.session.finished.is_set() and (self.session.conversation_id != conversation_id
                        or not self.session.theater or self.session.theater.phase not in ("waiting", "finished")):
                    raise RuntimeError("End the current session before rendering in Ultra.")
            self.export = {"state": "running", "conversation": conversation_id, "progress": 0.0, "text": "Preparing", "ultra": ultra}
        self.publish({"type": "export", **self.export})
        threading.Thread(target=self._export, args=(conversation_id, self._export_cancel, clean, subtitles, ultra), name="Soulmancer export", daemon=True).start()

    def cancel_export(self):
        self._export_cancel.set()

    @property
    def rendering_play(self):
        job = getattr(self, "export", None)
        return bool(job and job["state"] == "running" and job.get("ultra"))

    def _export(self, conversation_id, cancel, clean=False, subtitles=False, ultra=False):
        """Makes the conversation's video with WanGP's output settings (video codec, container, soundtrack codec, NVENC when allowed) and
        writes WanGP's metadata in it: what made it (WanGP's version, the app), the cast's profiles, the user's, the settings of the
        conversation's sessions."""
        try:
            from shared.utils.audio_video import get_mp4_audio_codec_settings, get_video_audio_extra_args
            from shared.utils.video_codecs import get_video_container_extension, get_video_encode_args, video_output_settings
            from shared.utils.video_metadata import save_video_metadata
            from .export import HEIGHT, WIDTH, build
            started = time.time()
            folder = self.store.conversation_dir(conversation_id) / "exports"
            folder.mkdir(parents=True, exist_ok=True)
            info = self.store.conversation_info(conversation_id)
            play = self.store.play_cast(conversation_id) if info.get("theater") else None
            names = [re.sub(r"[^\w-]+", "_", info["title"])[:70]] if play else [
                re.sub(r"[^\w-]+", "_", (self.store.avatar(avatar_id) or {"name": avatar_id})["name"]) for avatar_id in info.get("cast", [])]
            video_codec, container, audio_codec = video_output_settings(self.plugin.server_config)
            suffix = ("_ultra" if ultra else "") + ("_clean" if clean else "") + ("_cc" if subtitles else "")
            target = folder / f"{'_'.join(names) or 'Conversation'}_{conversation_id}{suffix}{get_video_container_extension(container)}"
            audio = get_mp4_audio_codec_settings(audio_codec)
            audio_args = ["-c:a", audio["codec"], *(["-b:a", audio["bitrate"]] if audio.get("bitrate") else []), *get_video_audio_extra_args(audio_codec, target)]
            sent, voice = [0.0, ""], {}

            def progress(fraction, text):
                if fraction - sent[0] >= 0.01 or text != sent[1]:
                    sent[:] = fraction, text
                    self.export = {**self.export, "progress": fraction, "text": text}
                    self.publish({"type": "export", **self.export})

            rate = {"libx264_lossless": 20e6, "prores_422": 20e6, "prores_4444": 30e6, "dnxhr_hq": 20e6, "libx264_10": 4e6, "libx264_8": 2.5e6, "libx265_8": 2.5e6}.get(video_codec, 1e6)  # (1080p)
            render = None
            if ultra:
                from .theater_render import render_play
                self.end(wait=120)
                if self.session and not self.session.finished.is_set():
                    raise RuntimeError("Wait for the session to finish before rendering.")
                def render(segments, temp):
                    render_play(self, conversation_id, segments, temp, progress, cancel)
            encode_progress = (lambda fraction, text: progress(.85 + fraction * .15, text)) if ultra else progress
            facts = build(self.store, conversation_id, target, lambda texts: self._voice_lines(conversation_id, texts, voice), get_video_encode_args(video_codec, container, size=(WIDTH, HEIGHT)),
                          audio_args, encode_progress, cancel.is_set, bytes_per_second=rate, clean=clean, subtitles=subtitles, render=render)
            if facts is None:
                self.export = {"state": "cancelled", "conversation": conversation_id}
            else:
                config, avatars = self.store.config(), play or {avatar["id"]: avatar for avatar in self.store.avatars()}
                voices = {key: value["label"] for key, value in {**VOICES, **USER_VOICES}.items()}
                cast = [{"id": avatar_id, "name": avatars[avatar_id]["name"], "personality": avatars[avatar_id]["personality"], "look": avatars[avatar_id]["look"],
                         "voice": "own voice sample" if avatars[avatar_id]["voice"] == "sample" else voices.get(avatars[avatar_id]["voice"], avatars[avatar_id]["voice"]),
                         "expression": avatars[avatar_id].get("expression", ""), "speaking_style": avatars[avatar_id].get("speaking_style", ""),
                         "reply_length": avatars[avatar_id].get("reply_length", ""),
                         "builtin": avatars[avatar_id]["builtin"]} for avatar_id in facts.pop("cast") if avatar_id in avatars]
                metadata = {"type": f"WanGP v{self.plugin.WanGP_version} by DeepBeepMeep - Soulmancer Conversation", "app": "Soulmancer", "app_version": self.plugin.version,
                            "conversation": conversation_id, "conversation_created": datetime.datetime.fromtimestamp(info.get("created", 0)).isoformat(timespec="seconds"),
                            "cast": cast, "user": {"name": config["user_name"], "about": config["user_about"], "typed_requests_voice": voice.get("kind")},
                            "sessions": info.get("sessions", []), **facts, "video_codec": video_codec, "video_container": container, "audio_codec": audio_codec,
                            "generation_time": round(time.time() - started), "creation_date": datetime.datetime.now().isoformat(timespec="seconds"), "creation_timestamp": int(time.time())}
                if ultra:
                    metadata["theater_render"] = "Ultra · 720p · full refiner · 2x"
                save_video_metadata(str(target), metadata)
                self.export = {"state": "done", "conversation": conversation_id, "file": target.name, "url": f"api/exports/{conversation_id}/{target.name}"}
                if subtitles and target.with_suffix(".srt").is_file():
                    self.export["subtitles"] = self.export["url"] + "/subtitles"
                tqdm.write(f"[Soulmancer] Conversation exported in {time.time() - started:.1f} s ({facts['duration']:.0f} s of video): {target}")
        except Exception as error:
            if cancel.is_set():
                self.export = {"state": "cancelled", "conversation": conversation_id}
            else:
                tqdm.write("[Soulmancer] The conversation could not be exported:\n" + traceback.format_exc())
                self.export = {"state": "error", "conversation": conversation_id, "text": str(error) or type(error).__name__}
        self.publish({"type": "export", **self.export})

    def transcribe_edit(self, conversation_id, path):
        """Preview an edit without starting a play or interrupting its pending speech."""
        def recognize():
            self.ears.load()
            text, _ = self.ears.transcribe(path)
            if not text:
                raise ValueError("No speech detected. Record again or type your line.")
            return text

        session = self.session
        if session and session.alive:
            if not session.theater or session.conversation_id != conversation_id or not session.ready:
                raise ValueError("This production is no longer ready for edits.")
            with session.gpu.holding(object()), session.turn.hold():
                return recognize()
        self.plugin.deepy.acquire_gpu("soulmancer_transcript", "Transcribing Studio Recording")
        try:
            return recognize()
        finally:
            self.plugin.deepy.release_gpu("soulmancer_transcript")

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
                for index, text in enumerate(texts):
                    if not session.alive:  # (it ended meanwhile: its voice is being released)
                        raise RuntimeError("The session ended while its conversation was exported: export it again.")
                    parts = []
                    self.voice.speak(text, voice, parts.append, turn=turn, rest=index == len(texts) - 1 and session._speech_done.is_set(), sample=sample)
                    voiced.append(np.concatenate(parts) if parts else np.zeros(RATE // 2, np.float32))
            return voiced
        if session is not None and not session.finished.wait(120):  # a session ending releases its models first: the export then loads the voice
            raise RuntimeError("The session is still ending: export the conversation in a moment.")
        self._keep_voice()
        self.plugin.deepy.acquire_gpu("soulmancer_export", "Soulmancer Export")
        try:
            clock = time.perf_counter()
            self.voice.load(warmup=False, weights=voice_weights(self.store.config(), self.plugin.server_config))
            loading, clock = time.perf_counter() - clock, time.perf_counter()
            for text in texts:
                parts = []
                self.voice.speak(text, voice, parts.append, rest=False, sample=sample)
                voiced.append(np.concatenate(parts) if parts else np.zeros(RATE // 2, np.float32))
            tqdm.write(f"[Soulmancer] Export: the voice loaded in {loading:.1f} s, {len(texts)} typed requests voiced in {time.perf_counter() - clock:.1f} s")
        finally:
            self.voice.rest()  # (in reserved RAM: another export or a session soon reuses it, released 10 minutes later otherwise)
            self.plugin.deepy.release_gpu("soulmancer_export", "Soulmancer Export")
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

    def start(self, mode, cast_ids, conversation=None, rewind=None, replay=None, performance=False, theater=None, *, framing=None):
        """Starts a conversation of the cast: conversation an id of its own, "new", or None for its latest one (a new one when it has none).
        A running session ends first; its models stay loaded for this one (switching avatars or conversations is quick)."""
        if theater and self.session and self.session.alive:
            raise RuntimeError("End the current session before starting a production.")
        if performance and (rewind or replay):
            raise ValueError("Use Retake in Say Exactly.")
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
        # A failed cast switch must leave the current conversation and its history alone.
        archive = theater and theater.archive and theater.archive == conversation
        if theater or performance or not presets.DISTANT_VIEWS:
            framing = None
        available = self.store.play_cast(conversation) if archive else {actor["id"]: actor for actor in self.store.avatars(framing=framing)}
        for key in cast_ids:
            if (actor := available.get(key)) and actor.get("portrait"):
                require_portrait(actor)
                if not archive and actor.get("framing") == "body":
                    # The full-body view still needs the close-up for identity.
                    require_portrait(actor, self.store._portrait_path(actor))
                elif not archive and actor.get("framing") == "auto" and (body := self.store._body_path(actor)):
                    require_portrait(actor, body)
        self.end(wait=60, keep_models=True)
        self._keep_voice()
        with self._lock:
            if self.diagnosing or self.rendering_play:
                raise RuntimeError("Wait for diagnostics or the Ultra render to finish.")
            if self.session is not None and not self.session.finished.is_set():
                raise RuntimeError("The previous session is still ending: try again in a moment.")
            from shared.deepy.config import engine_scope
            config = self.store.config()
            if not (theater and theater.play.free_stage):
                with engine_scope(soulmancer_engine(config)):
                    reason = self.plugin.deepy.unavailable_reason
                if reason:
                    raise RuntimeError(f"Deepy is not available: {reason}")
                if self.plugin.deepy.deepy_type != "prime":
                    raise RuntimeError("Soulmancer needs Deepy Prime: choose it in Configuration > Deepy.")
            review = theater and theater.saved_review
            if review and (not conversation or self.store.conversation_info(conversation).get("review_draft") != review.name):
                raise ValueError("This production draft has changed. Select it again.")
            if archive and (list(available) != cast_ids or any(not a.get("portrait") for a in available.values())):
                raise ValueError("This production is missing an actor or portrait.")
            if not cast_ids or any(key not in available and not (theater and not key) for key in cast_ids):
                raise RuntimeError("Choose the avatar(s) of the session first.")
            avatars = [available.get(key) for key in cast_ids]
            conversations = [] if theater else [item for item in self.store.conversations(cast_ids) if bool(item.get("performance")) == performance]
            if not conversation:
                conversation = conversations[0]["id"] if conversations else "new"
            if conversation == "new":
                conversation = self.store.new_conversation(cast_ids, performance=performance, theater=bool(theater))
            elif not archive and not review and conversation not in {item["id"] for item in conversations}:
                raise ValueError("This conversation is not one of the cast's.")
            elif not theater and not performance:
                # Check before a rewind changes the conversation or the voice and video start loading.
                # Deepy still acquires the lock itself when it opens the session.
                from shared.deepy.session_store import session_lock_owner
                owner = session_lock_owner(self.store.deepy_dir(conversation))
                if owner is not None:
                    raise RuntimeError(f"This conversation is already open by process {owner}. End it in the other WanGP instance or start a new conversation.")
            if theater and not archive:
                keys = self.store.conversation_info(conversation)["cast"]
                avatars = [a or {"id": key, "name": f"Actor {i}"} for i, (a, key) in enumerate(zip(avatars, keys), 1)]
            if rewind:
                # A second page can start an export while the old session is shutting down.
                if self.export and self.export["state"] == "running":
                    raise RuntimeError("Wait for the export to finish before rewinding.")
                request = self.store.rewind(conversation, rewind, replay=bool(replay))
                if self.export and self.export["conversation"] == conversation:
                    self.export = None
            session = LiveSession(self, mode, avatars, conversation, replay=request, video=bool(theater or performance) or config["video"])
            session.framing = framing
            session.theater = theater
            if performance:
                from .performance import Performance
                session.performance = Performance()
            if not theater:
                # A live cast switch goes straight to session/start. Remember
                # the accepted choice without overwriting the other tab's cast.
                choice = cast_ids if mode == "group" else cast_ids[0]
                if mode != config["mode"] or choice != config[mode]:
                    self.store.update(mode=mode, **{mode: choice})
            self.session = session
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
            if self.rendering_play or (self.session is not None and not self.session.finished.is_set()):
                raise RuntimeError("End the session or finish rendering before unloading the transformer.")
            self.face.release()
            self.plugin.deepy.clear_cached_checkpoints()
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

    @property
    def render_config(self):
        """Mirror the command-line overrides used by WanGP's video loader."""
        server = self.plugin.server_config
        share = getattr(self.plugin.args, "perc_reserved_mem_max", 0)
        if share:
            server = dict(server, perc_reserved_mem_max=100 * share)
        preload = int(self.plugin.args.preload)
        return dict(server, video_preload_mode="manual", video_preload_in_VRAM=preload) if preload else server

    def avatar_settings_changed(self, unload):
        """The KV cache, rendering, weights or memory profile changed. End the runs (each one starts again with them
        at its next line). Unload the avatar if its weights or preload plan changed."""
        session = self.session
        if session is not None and not session.finished.is_set():
            session.end_runs()
            session.configure_residency()
        if unload:
            with session.turn.hold() if session is not None else _nullcontext():
                self.face.release()


LOW_RAM_GB = 32
FULL_VRAM_GB = 20
INT8_VRAM_GB = 28


def gpu_class():
    """(the card's VRAM in GiB, an emulated card's with --max-vram; an RTX 50): what the Auto choices read."""
    from mmgp import runtime
    import torch
    if not torch.cuda.is_available():
        return 0, False
    return runtime.vram_capacity() / 2**30, torch.cuda.get_device_capability()[0] >= 12


def auto_profile(config=None, server_config=None):
    """Choose from GPU capacity and the configured RAM budget, independent of temporary allocations and our own pins."""
    return profile_plan(config or {}, server_config or {}).profile


def deepy_engine_choice(choice):
    """Resolve Auto and the original Bonsai choice, leaving an explicit MTP preference alone."""
    import psutil
    if choice == "auto" and psutil.virtual_memory().total > 64 * 2**30:
        return "current"
    if choice in ("auto", "bonsai"):
        return "bonsai_mtp" if gpu_class()[0] >= 10 else "bonsai_no_mtp"
    return choice


def soulmancer_engine(config):
    """None follows the configured engine, including a remote agent. The decision lasts one conversation."""
    from shared.deepy.config import DEEPY_RESERVED_RAM_BASE, DEEPY_RESERVED_RAM_OFF, LocalEngine
    from shared.remote_llm.config import ENGINE_QWEN38_27B
    requested = config.get("deepy_engine", "auto")
    choice = deepy_engine_choice(requested)
    if choice == "current":
        return None
    keep = None
    if requested != "auto":
        keep = {"enabled": DEEPY_RESERVED_RAM_BASE, "disabled": DEEPY_RESERVED_RAM_OFF}.get(config.get("bonsai_reserved_ram"))
    return LocalEngine(ENGINE_QWEN38_27B, "gguf_ptq1_25", 32000, "mtp" if choice == "bonsai_mtp" else "disabled",
                       reserved_ram=keep, q4_kv_cache=True)


def deepy_engine_choices():
    choice = deepy_engine_choice("auto")
    selected = "your current Deepy engine" if choice == "current" else DEEPY_ENGINES[choice]
    details = {"auto": f"Uses {selected} here. Up to 64 GB of RAM, Auto selects Bonsai with MTP from 10 GB of VRAM and without MTP below that.",
               "current": "Uses the engine and settings from WanGP Configuration.",
               "bonsai_mtp": "Local 27B model, 32,000 tokens, Q4 KV cache. MTP uses extra VRAM to predict several tokens at once and can speed up replies.",
               "bonsai_no_mtp": "Local 27B model, 32,000 tokens, Q4 KV cache. Disables speculative decoding to leave more VRAM for Soulmancer."}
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
    plan = profile_plan(config or {}, server_config or {})
    encoder = "Reserved RAM" if plan.profile in (1, 2) else "ordinary RAM"
    preload = "Streams video layers" if plan.profile in (2, 4) else "Dynamic VRAM preload"
    return (f"Profile {plan.profile}, text encoder in {encoder}. {preload}. "
            f"Including the encoder needs about {plan.needed:.1f} GiB of your {plan.budget:.1f} GiB Reserved RAM budget.")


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
    from shared.utils.checkpoint_quantization import select_q4
    return select_q4(server_config)


def avatar_weights(config, server_config):
    """Choose the schedule independently of the Q4 checkpoint format."""
    key = saved_weights(config.get("weights", "auto"))
    if key in WEIGHTS:
        return key
    return "q4" if fast_gpu() else "dbm_pdd_q4"


def voice_weights(config, server_config):
    from shared.utils.checkpoint_quantization import select_q4
    if config["voice_weights"] == "bf16":
        return "bf16"
    return select_q4(server_config, set(VOICE_WEIGHTS) - {"bf16"})


def voice_choices(server_config):
    return [{"value": "auto", "label": "Auto (Q4)", "detail": "Follows the WanGP Q4 preference for the available voice formats."},
            {"value": "bf16", "label": VOICE_WEIGHTS["bf16"]},
            {"value": "q4", "label": "Q4 + Q4 Residual", "detail": "Uses the Q4 preference from WanGP Performance."}]


def w4_kernels_advice(config, server_config):
    """The advice to update WGPKernels where the avatar runs 4-bit weights (its own or its text encoder's) without their kernels (WGPKernels
    1.8.0's W4 GEMM, several times faster): empty otherwise."""
    if w4_kernels():
        return ""
    weights = avatar_weights(config, server_config)
    text_encoder = config["text_encoder"] if config["text_encoder"] in TEXT_ENCODER_RAM_GB else auto_text_encoder(config, server_config)
    if (weights == "int8" or auto_weights(server_config) != "w4a8") and text_encoder != "w4a8":
        return ""
    return ("The avatar's 4-bit weights run here without their fast kernels: update WGPKernels to 1.8.0 (choose Upgrade in WanGP's update script, "
            "see the Installation guide) and the avatar runs several times faster.")


def reserved_ram_gb(server_config):
    """Match MMGP's configured ceiling, including its defaults and emulated RAM limit, in GiB."""
    import psutil
    from mmgp import runtime, virtual_gpu
    share = float(server_config.get("perc_reserved_mem_max", 0) or 0) / 100
    if share <= 0:
        share = float(os.getenv("perc_reserved_mem_max") or 0)
    if share <= 0:
        share = .40 if os.name == "nt" and not runtime.shared_memory() else .60
    total = psutil.virtual_memory().total
    return min(total, share * virtual_gpu.ram_state.get("machine", total)) / 2**30


FAST_GPU_SMS = 170  # an RTX 5090's streaming multiprocessors


def fast_gpu():
    """The RTX 5090 performance tier, including the RTX PRO 6000 when enough VRAM is available."""
    import torch
    return gpu_class()[0] >= 28 and torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count >= FAST_GPU_SMS


def _streams_full_avatar(config, server_config, gigabytes):
    """Estimate streaming before loading any weights, using the full model as the baseline."""
    if gigabytes < (INT8_VRAM_GB if config.get("weights") == "int8" else FULL_VRAM_GB):
        return True
    profile = config.get("memory_profile", "auto")
    preload = server_config.get("video_preload_mode", "default")
    if preload == "manual" and profile in (0, 2, 4, 4.5, 5):
        size = AVATAR_RAM_GB[avatar_weights(config, server_config)]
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
            {"value": "dlss5", "label": "DLSS", "disabled": bool(reason), "active": bool(mode.scale and selected_upscaler(config) == "dlss5"),
             "detail": f"Uses NVIDIA DLSS 5 Neural Rendering. {usage}"},
            {"value": "fsrcnn", "label": "FSRCNN", "detail": f"A small network sharpens each frame independently. {usage}"}]


def auto_upscaling(config=None, server_config=None):
    """Select a rendering mode independently of the upscaler and current free VRAM."""
    config, server_config = config or {}, server_config or {}
    gigabytes = gpu_class()[0]
    large = config.get("resolution") == "720p"
    high_end = fast_gpu()
    if high_end and not large and not _streams_full_avatar(config, server_config, gigabytes):
        return "quality"
    if gigabytes < FULL_VRAM_GB or (large and not high_end):
        return "direct_two_thirds_x2"
    return "fast"


def render_mode(config, server_config=None):
    key = saved_upscaling(config)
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
    key = avatar_weights({}, server_config)
    auto = WEIGHTS[key]
    where = f"this {gigabytes:.0f} GB GPU"
    return [{"value": "auto", "label": f"Auto: {auto[0]}", "detail": f"{auto[0]} on {where}. {auto[1]}"},
            *({"value": key, "label": label, "detail": detail}
              for key, (label, detail, models) in WEIGHTS.items()
              if rtx50 in models)]


def upscaling_choices(config, server_config=None):
    """Use the same decision for the Auto label, settings preview and model loader."""
    import psutil
    name = UPSCALERS[selected_upscaler(config)]
    key = auto_upscaling(config, server_config)
    auto = RENDER_MODES[key].with_upscaler(name)
    detail = f"{auto.label} on this PC ({psutil.virtual_memory().total / 2**30:.0f} GB RAM, {gpu_class()[0]:.0f} GB VRAM). {auto.detail}"
    choices = [{"value": "auto", "label": f"Auto · {auto.menu_label}", "detail": detail}]
    for key, mode in RENDER_MODES.items():
        group = "With Refiner" if mode.refinement == "full" else "Without Refiner"
        detail = mode.with_upscaler(name).detail
        choices.append({"value": key, "label": mode.menu_label, "detail": detail, "group": group})
    return choices


# Conservative estimates for the total Reserved RAM plan in GiB. MMGP checks actual bytes including promised pins at placement.
AVATAR_RAM_GB = {"int8": 24.1, "q4": 13.7, **dict.fromkeys(PDD_WEIGHTS, 10.7)}
TEXT_ENCODER_RAM_GB = {"int8": 8.3, "w4a8": 4.7}
AVATAR_EXTRA_RAM_GB = 4.0  # quantized voice, audio encoders, VAE and avatar cache records
DEEPY_BASE_RAM_GB, DEEPY_ALL_RAM_GB = 4, 22
BONSAI_RAM_GB = 6  # 5,668 MiB of dense weights, rounded up for planning
BONSAI_VRAM_GB = 7  # including the 32k context and graph pools at the speech handoff
DEEPY_RAM_MARGIN = 1.15  # allow more room before recommending extra Deepy pins


def avatar_weight_gb(config, weights, server_config=None):
    """Approximate resident weights from the checkpoint tensors. Direction banks are mapped on demand."""
    size = AVATAR_RAM_GB[weights]
    if render_mode(config, server_config).refinement == "direct":
        if weights in PDD_WEIGHTS:
            return 8.2
        size -= 9.65 if weights == "int8" else 5.43
    return size


def _avatar_ram(config, server_config):
    size = avatar_weight_gb(config, avatar_weights(config, server_config), server_config)
    voice_extra = .8 if config.get("voice_weights") == "bf16" else 0
    return size + AVATAR_EXTRA_RAM_GB + voice_extra


def _deepy_ram(config, server_config):
    from shared.deepy.config import DEEPY_RESERVED_RAM_EXPERTS, DEEPY_RESERVED_RAM_HOT, DEEPY_RESERVED_RAM_OFF, deepy_reserved_ram
    engine = soulmancer_engine(config)
    mode = deepy_reserved_ram(engine.apply(server_config) if engine else server_config)
    if mode == DEEPY_RESERVED_RAM_OFF:
        return 0
    from shared.remote_llm.config import ENGINE_QWEN38_27B, resolve_role_engine
    if engine or (resolve_role_engine(server_config, "deepy") == ENGINE_QWEN38_27B and
                  server_config.get("prompt_enhancer_quantization") in ("gguf_ptq1", "gguf_ptq1_25")):
        return BONSAI_RAM_GB
    if mode == DEEPY_RESERVED_RAM_EXPERTS:
        return DEEPY_ALL_RAM_GB
    return DEEPY_BASE_RAM_GB + (int(mode.partition(":")[2] or 8) if mode.startswith(DEEPY_RESERVED_RAM_HOT) else 0)


class ProfilePlan(NamedTuple):
    profile: int
    budget: float
    needed: float
    encoder: str
    auto_encoder: str


def profile_plan(config, server_config):
    """Estimate the whole session once without counting a running session's existing pins a second time."""
    budget = reserved_ram_gb(server_config)
    base = _avatar_ram(config, server_config) + _deepy_ram(config, server_config)
    auto = "int8" if budget >= base + TEXT_ENCODER_RAM_GB["int8"] else "w4a8"
    encoder = config.get("text_encoder")
    if encoder not in TEXT_ENCODER_RAM_GB:
        encoder = auto
    needed = base + TEXT_ENCODER_RAM_GB[encoder]
    # Through 7 GiB, or 8 GiB with the refiner, preloading video blocks repeatedly evicts the
    # voice and video cache. At 8 GiB without refinement the extra resident blocks pay off.
    vram = gpu_class()[0]
    stream = (server_config.get("video_preload_mode", "default") == "default" and 0 < vram <= 8
              and (vram <= 7 or render_mode(config, server_config).refinement == "full"))
    if stream:
        profile = 2 if budget >= needed else 4
    else:
        profile = 1 if budget >= needed else 3
    return ProfilePlan(profile, budget, needed, encoder, auto)


def auto_text_encoder(config, server_config):
    return profile_plan(config, server_config).auto_encoder


def text_encoder_choices(config, server_config):
    """The Text Encoder setting's choices: Auto (what it picks with this RAM), then 8-bit and 4-bit."""
    plan = profile_plan(config, server_config)
    auto = TEXT_ENCODERS[plan.auto_encoder]
    why = "holds" if plan.auto_encoder == "int8" else "cannot hold"
    detail = f"{auto[0]} here. Your {plan.budget:.1f} GiB of Reserved RAM {why} the 8-bit encoder alongside the other models. {auto[1]}"
    return [{"value": "auto", "label": f"Auto: {auto[0]}", "detail": detail}, *({"value": key, "label": label, "detail": detail} for key, (label, detail, _) in TEXT_ENCODERS.items())]


def deepy_ram_advice(config, server_config):
    """Use the session's RAM policy. Only recommend extra pins with headroom beside the avatar."""
    from shared.deepy.config import DEEPY_RESERVED_RAM_BASE, DEEPY_RESERVED_RAM_KEY, DEEPY_RESERVED_RAM_OFF, deepy_reserved_ram, normalize_deepy_reserved_ram
    engine = soulmancer_engine(config)
    if engine is not None:
        from mmgp import runtime
        if config.get("deepy_engine", "auto") == "auto" or runtime.shared_memory():
            return ""
        # Price the proposed plan, including any change of the Auto encoder and profile.
        pinned = dict(config, bonsai_reserved_ram="enabled")
        if not _deepy_ram(pinned, server_config):
            return ""
        plan = profile_plan(pinned, server_config)
        needed = plan.needed if config["video"] else AVATAR_EXTRA_RAM_GB + BONSAI_RAM_GB
        if _deepy_ram(config, server_config):
            if plan.budget < needed:
                return ("Set Keep Bonsai in Reserved RAM to Disabled in Settings > Performance. "
                        f"Your models need about {needed:.1f} GiB together and your Reserved RAM budget is {plan.budget:.1f} GiB.")
            return ""
        if not config["video"] or plan.budget < needed * DEEPY_RAM_MARGIN:
            return ""
        profile = plan.profile if config["memory_profile"] == "auto" else config["memory_profile"]
        # Vidu streams the encoder. Only the avatar, voice and Deepy need to fit between turns.
        together = _avatar_ram(config, server_config) + BONSAI_VRAM_GB + VideoResidency.initial_margin / 2**30
        if VideoResidency.supported(profile) and gpu_class()[0] >= together:
            return ""
        return ("Set Keep Bonsai in Reserved RAM to Enabled in Settings > Performance to resume Deepy faster after the avatar speaks. "
                "Your Reserved RAM budget has room for about 5.5 GiB of Bonsai weights.")
    if deepy_reserved_ram({**server_config, DEEPY_RESERVED_RAM_KEY: DEEPY_RESERVED_RAM_BASE}) == DEEPY_RESERVED_RAM_OFF:
        return ""
    budget = reserved_ram_gb(server_config)
    encoder = config["text_encoder"] if config["text_encoder"] in TEXT_ENCODER_RAM_GB else auto_text_encoder(config, server_config)
    avatar = _avatar_ram(config, server_config) + TEXT_ENCODER_RAM_GB[encoder] if config["video"] else AVATAR_EXTRA_RAM_GB
    needed = lambda deepy: (avatar + deepy) * DEEPY_RAM_MARGIN
    mode = normalize_deepy_reserved_ram(server_config.get(DEEPY_RESERVED_RAM_KEY))
    if mode != DEEPY_RESERVED_RAM_OFF:
        deepy = _deepy_ram(config, server_config)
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


def face_model(config, server_config, *, encoder=None):
    """Return the avatar model type and Vidu S3 loading config for the Weights and Text Encoder settings."""
    rtx50 = gpu_class()[1]
    key = avatar_weights(config, server_config)
    encoder = encoder or config["text_encoder"]
    if encoder not in TEXT_ENCODERS:
        encoder = auto_text_encoder(config, server_config)
    return WEIGHTS[key][2][rtx50], TEXT_ENCODERS[encoder][2]


def render_plan(config, server_config=None):
    """Return the requested model size and post-decode spatial upscaling value."""
    from postprocessing import spatial_upsamplers
    mode = render_mode(config, server_config)
    width, height = mode.size(config["resolution"])
    return f"{width}x{height}", "" if mode.scale is None else spatial_upsamplers.build_upsampling_value(selected_upscaler(config), mode.scale)


def avatar_model_label(model_type, options):
    if options.get("pdd") or options.get("slim") == "w4a8":
        return model_type + " (PDD, 2 passes)"
    return model_type


def face_spec(config, server_config):
    """All settings affecting loaded weights and MMGP's preload plan, shared with the settings change check."""
    mode = render_mode(config, server_config)
    options = {"refinement": mode.refinement}
    weights = avatar_weights(config, server_config)
    if weights != "int8":
        # Include the resolved format in the load key even when the model type stays the same.
        options["q4_format"] = auto_weights(server_config)
    if weights in PDD_WEIGHTS:
        options.update(slim=options["q4_format"], pdd=True)
    profile = config["memory_profile"]
    if profile == "auto":
        plan = profile_plan(config, server_config)
        return *face_model(config, server_config, encoder=plan.encoder), plan.profile, options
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


def animation_segments(line, name=""):
    """Keep the director's timed directions on Vidu's half-second audio clock."""
    parts = line.get("animation") or []
    if not isinstance(parts, list) or len(parts) > 6:
        raise ValueError("Give animation as a list of one to six movements with seconds and action.")
    if parts and line.get("speech_timing", "during") not in ("before", "during", "after"):
        raise ValueError('Use speech_timing="before", "during" or "after" the animation.')
    result = []
    for part in parts:
        seconds = part.get("seconds") if isinstance(part, dict) else None
        if (type(seconds) not in (int, float) or not CHUNK_SECONDS <= seconds <= 5 or seconds % CHUNK_SECONDS
                or not isinstance(part.get("action"), str) or not part["action"].strip()):
            raise ValueError('Each animation item needs an action and 0.5 to 5 seconds in half-second steps, e.g. {"seconds":4,"action":"<Subject1> dances."}.')
        direction = _direction(" ".join(part["action"].split()))
        if name and "<Subject1>" not in direction:
            # A director may address the performer by name. Vidu knows the portrait by its label.
            direction = re.sub(rf"^{re.escape(name)}(?=\s|['’]s\b)", "<Subject1>", direction, flags=re.I)
        result.append((direction, seconds))
    if sum(seconds for _, seconds in result) > 15:
        raise ValueError("Keep the total animation within 15 seconds per line.")
    return result


def _needs_full_body(line):
    """Choose one shot for the entire performance. Only read direction text, never the dialogue."""
    parts = line.get("animation", ())
    for part in parts:
        if "full_body" in part:
            return str(part["full_body"]).lower() == "true"
    # Older directors and recovered calls may omit the shot choice.
    direction = " ".join(part["action"] for part in parts)
    if re.search(r"\b(?:close[- ]?up|waist[- ]up)\b", direction, re.I):
        return False
    if re.search(r"\b(?:sit(?:s|ting)? down|reclin\w*|stands? up|mounts?|rides?|riding|pedal(?:s|ing|ling)?)\b", direction, re.I):
        return True
    if _performance_setup(parts):
        return True
    if re.search(r"\b(?:seated|chair|sitting)\b", direction, re.I):
        return False
    return bool(re.search(r"\b(?:full[- ]body|head[- ]to[- ]toe|footwork|danc(?:e[sd]?|ing)|jump(?:s|ing)?|"
                          r"squat(?:s|ting)?|cartwheels?|kick(?:s|ing)?|sidestep(?:s|ping)?|lunges?|kneels?|"
                          r"march(?:es|ing)?|walk(?:s|ing)?|ballet|on one foot|deep bow)\b", direction, re.I))


def _performance_setup(parts):
    """The first pose of a wide performance. Never carry the temporary set into the saved look."""
    if not parts:
        return ""
    setup = parts[0].get("setup")
    setup = _direction(" ".join(setup.split())[:240]).rstrip(".") if isinstance(setup, str) else ""
    direction = f'{setup} {parts[0]["action"]}'
    bike = re.search(r"\b(?:a |the |one )((?:[\w-]+ ){0,3}(?:bicycle|bike))\b|\b(bicycle|bike)\b", direction, re.I)
    if bike and re.search(r"\b(?:ride[rs]?|riding|cycl\w*|pedal\w*|handlebars)\b", direction, re.I):
        return (f"<Subject1> rides a {bike[1] or bike[2]} in side view. Hips rest on the saddle, both hands grip the handlebars, "
                "feet press opposite pedals in circles, both wheels roll along the ground")
    seat = re.search(r"\b(sofa|couch|armchair|bench|chair|stool)\b", direction, re.I)
    if seat:
        # A seat beside the subject tends to remain empty while a second one appears.
        # Preserve its description and position it where the movement actually starts.
        detail = re.search(rf"\b(?:a|an|the|one) ((?:[\w-]+ ){{0,3}}{seat[1]})\b", direction, re.I)
        furniture = detail[1] if detail else seat[1]
        if re.search(r"\b(?:sits? down|sitting down|lower\w*|settle\w*)\b", direction, re.I):
            return f"<Subject1> stands with a single {furniture} behind <Subject1>'s knees, seat facing the camera"
        if setup:
            return re.sub(r"\b(?:directly )?in front of <Subject1>(?!\w)", "behind <Subject1>'s knees", setup, flags=re.I)
        if re.search(r"\b(?:sit(?:s|ting)?|reclin\w*|lies?|lying)\b", direction, re.I):
            return f"a single {furniture} appears just behind <Subject1>'s knees"
    return setup


def _switching_view(run, avatar):
    if run is None or avatar.get("framing") not in ("auto", "body"):
        return False
    if (run.avatar.get("framing") == "body") != (avatar["framing"] == "body"):
        return True
    return "setup" in avatar and avatar["setup"] != run.avatar.get("setup", "")


class _Animation(NamedTuple):
    segments: tuple
    continuation: str

    @property
    def silent(self):
        return not self.continuation

    @property
    def seconds(self):
        return sum(seconds for _, seconds in self.segments)


def _directions(action):
    """Pre-encoding and live playback must construct exactly the same captions."""
    if isinstance(action, _Animation):
        for text, seconds in action.segments:
            if action.silent:
                # The director may have included a vocal reaction in a physical cue.
                text = re.sub(r"\b(?:laugh|giggle|chuckle|talk|speak)(s|ing)?\b(?: breathlessly)?",
                              lambda m: ("smiling" if m[1] == "ing" else "smiles") + " with closed lips", text, flags=re.I)
            yield text, seconds, "silent" if action.silent else "speaking"
        if not action.silent:
            # Vidu holds the final direction indefinitely. Let any remaining words play naturally.
            yield action.continuation, DIRECTION_SECONDS, ""
    else:
        yield action, DIRECTION_SECONDS, ""


class _SpeechLine(NamedTuple):
    avatar: dict
    voiced: str
    speech: str
    action: str | _Animation
    look: dict
    new_look: bool


def _continues_performance(lines, index):
    """Consecutive parts by the same actor share one final listening loop."""
    if index + 1 >= len(lines):
        return False
    current, following = lines[index:index + 2]
    return (current.avatar["id"] == following.avatar["id"]
            and current.avatar.get("framing") == following.avatar.get("framing")
            and (isinstance(current.action, _Animation) or isinstance(following.action, _Animation)))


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


@functools.lru_cache(maxsize=64)
def _plain_backdrop(path, updated):
    """Recognize plain studio portraits from both upper margins. Cache only the description."""
    from PIL import Image
    try:
        with Image.open(path) as image:
            rgb = np.asarray(image.resize((64, 64)).convert("RGB"))
    except (OSError, ValueError):
        return ""
    margins = np.concatenate((rgb[1:28, 1:7], rgb[1:28, -7:-1]), axis=1).reshape(-1, 3)
    low, high = np.percentile(margins, (10, 90), axis=0)
    if low.min() >= 246:
        return "a seamless white studio backdrop"
    if high.max() > 54 or (high - low).max() > 24:
        return ""
    if high.max() <= 10:
        return "a solid black backdrop"
    red, green, blue = np.median(margins, axis=0)
    if min(red, green) > blue + 7 and abs(red - green) < 9:
        return "a plain dark olive-green backdrop"
    return "a plain dark backdrop in its original color"


def _backdrop(avatar, look):
    # Portrait continuity is a caption hint, never a saved scene or an extra image reference.
    if not avatar.get("portrait") or (look and look.get("background")):
        return ""
    if look and any(img[2] == "background" for img in look.get("images", ())):
        return ""
    return _plain_backdrop(avatar["portrait"], avatar.get("updated"))


def _scene_appearance(look):
    """Clothes and setting established at the start of this speaker's video, excluding props."""
    look = look or {}
    images = tuple((ref[0], ref[2]) for ref in look.get("images", ()) if ref[2] in ("garment", "background"))
    return look.get("outfit"), look.get("background"), images


def _continuity(avatar, look):
    """Describe the two independent visual anchors without turning a portrait into a wardrobe change."""
    look = look or {}
    uses = {image[2] for image in look.get("images", ())}
    clothes = ""
    if not look.get("outfit") and "garment" not in uses:
        # The free-form portrait description may also mention a place. Never carry it
        # across a scene change, or repeat the wearer's biography in the caption.
        match = re.search(r"\b(?:wears?|wearing|dressed in)\s+([^.!?;\n]+)", avatar.get("look") or "", re.I)
        if match:
            clothes = re.split(r"\s+(?:against|in front of|with (?:a |the )?(?:background|backdrop)\b)|,\s+(?:in|on|at|standing|sitting)\b",
                               match[1], maxsplit=1, flags=re.I)[0].strip(" ,")
    source = avatar.get("id") if avatar.get("builtin") else avatar.get("portrait_source")
    identity = PORTRAIT_FEATURES.get(source, "")
    if source in ("zoe", "jack"):
        outfit = look.get("outfit") or ""
        if avatar.get("framing") != "body" or re.search(r"\b(?:hair|wig|beard|ponytail)\b", outfit, re.I):
            identity = ""
        elif source == "zoe" and not re.search(r"\bheadphones\b", outfit, re.I):
            # A wardrobe note about an accessory must not turn off hair continuity.
            identity += " and black headphones around her neck"
    return dict(outfit=look.get("outfit"), portrait_clothes=clothes, backdrop=_backdrop(avatar, look), full_body=avatar.get("framing") == "body",
                close_up=avatar.get("framing") == "close",
                identity=identity,
                background=look.get("background") if "background" not in uses else None)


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
    occupied = []
    for phase, begin, finish, tokens in job.inference_timings():
        if begin < start or finish > end or finish < begin:
            continue  # never assign an interrupted previous reply's token count to the new input
        part = parts.setdefault(phase, {"seconds": 0., "tokens": 0})
        part["seconds"] += finish - begin
        part["tokens"] += tokens
        occupied.append((begin, finish))
    if parts:
        # Charge the innermost measured work first, including prompt processing within context sync.
        spans = getattr(job, "stage_timings", lambda: ())()
        for label, begin, finish in sorted(spans, key=lambda span: span[2] - span[1]):
            if begin < start or finish > end or finish <= begin:
                continue
            cursor, elapsed = begin, 0.
            for left, right in sorted(occupied):
                if left >= finish:
                    break
                elapsed += max(0., left - cursor)
                cursor = max(cursor, right)
            elapsed += max(0., finish - cursor)
            if elapsed > 0:
                occupied.append((begin, finish))
                part = parts.setdefault(label, {"seconds": 0.})
                part["seconds"] += elapsed
        parts["other"] = {"seconds": max(0., end - start - sum(part["seconds"] for part in parts.values()))}
    return parts


def _preparation_parts(marks):
    """Partition only the time before the first synthesis, even in a multi-speaker call."""
    if "said" not in marks or "synthesis" not in marks:
        return {}
    previous, parts = marks["said"], {}
    for phase in ("planning", "gpu", "encoding", "speaker"):
        end = marks.get("prepared_" + phase)
        if end is not None:
            end = min(marks["synthesis"], max(previous, end))
            parts[phase] = end - previous
            previous = end
    parts["handoff"] = max(0., marks["synthesis"] - previous)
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


class _LoopAppearance:
    """Compare the margins of the last real listening loop with recent speech.

    Sample at most once per half second, without keeping images. Ignore one-sided
    movement (a waving hand), and changes shorter than two successive samples.
    """
    def __init__(self, *, spare=False):
        self.recent = ()
        self.loop = None
        self.spare = spare

    def observe(self, frames, times):
        if not len(times):
            return
        index = (round(times[-1] * FPS) - 1) // CHUNK_FRAMES
        if index < 0 or self.recent and index <= self.recent[-1][0]:
            return
        frame = frames[-1]
        h, w = frame.shape[:2]
        if h < 32 or w < 32:
            return
        colors = np.array([frame[int(h * y):int(h * bottom):max(1, h // 64),
                                 int(w * x):int(w * right):max(1, w // 64)].mean((0, 1), dtype=np.float32)
                           for y, bottom in ((.02, .29), (.83, .99)) for x, right in ((.01, .14), (.86, .99))])
        self.recent = (*self.recent[-3:], (index, colors))
        if self.spare and index == WARMUP_READS - 2:
            # The first line can start before a separate idle event is sent.
            self.remember(1)

    def remember(self, first):
        samples = [colors for index, colors in self.recent[-2:] if index >= first]
        if samples:
            self.loop = np.mean(samples, axis=0)

    def changed(self, first, end):
        recent = [colors for index, colors in self.recent if max(first, end - 4) <= index < end]
        if self.loop is None or len(recent) < 2:
            return False
        # Require a change on both sides for successive samples. A partial
        # fade at the end of a line still warrants a fresh listening loop.
        delta = np.abs(np.stack(recent) - self.loop).mean(-1).reshape(-1, 2, 2)
        changed = (delta.min(-1) > 15) & (delta.mean(-1) > 36)
        return bool((changed[:-1] & changed[1:] & (delta[-1].max(-1) > 30)).any())


class _ListeningSamples:
    """Join speech pauses to the CPU pictures before JPEG encoding. A viewer may be seconds
    behind this thread. Only that viewer can choose a loop matching the actual cut."""
    def __init__(self):
        self.quiet = {}

    def audio(self, index, mono):
        # A partial final frame and the padding at the end of a read aren't evidence of a pause.
        size = AVATAR_RATE // FPS
        rows = mono[:len(mono) // size * size].reshape(-1, size)
        energy = np.einsum("ij,ij->i", rows, rows)
        self.quiet[index] = (energy < size * .005 ** 2).tolist()
        if len(self.quiet) > 32:  # bound the audio lead even if no pictures arrive
            del self.quiet[next(iter(self.quiet))]

    def pictures(self, frames, times):
        # One RGB sample per cell. Never keep a view of the borrowed full-size frames.
        h, w = frames.shape[1:3]
        if min(h, w) < 16:
            return []
        y, x = h // 16, w // 16
        samples = frames[:, y//2::y, x//2::x, :][:, :16, :16]
        result = []
        for sample, stamp in zip(samples, times):
            number = round(stamp * FPS)
            index, offset = divmod(number - 1, CHUNK_FRAMES)  # frame zero is the portrait
            quiet = self.quiet.get(index, ())
            result.append((number, offset < len(quiet) and quiet[offset], base64.b64encode(sample.tobytes()).decode("ascii")))
        return result


def _stage_reference(image):
    _, description, use = image
    return {"description": description, "use": "prop" if use == "kept_prop" else use}


def _opening_images(look):
    return [tuple(image) for image in look.get("images", ()) if image[2] != "prop" and os.path.isfile(image[0])]


def _staged_video(session):
    # Manual work with a regular cast uses the same captions, K/V settings
    # and full idle loops as Avatar, including an already warm encoder cache.
    stage = getattr(session, "theater", None)
    return bool(stage and not getattr(stage, "plain_stage", False))


def _opening_caption(session, avatar, look, images, resume=False, reframe=False):
    from models.vidu_s3.captions import build_avatar_caption
    look = look or {}
    opening = f"{LISTENING_STILL} {_image_direction(images)}" if images else LISTENING_STILL
    if reframe and not resume:
        setting = next((f"<Image{i}>" for i, (_, _, use) in enumerate(images, 1) if use == "background"), look.get("background"))
        outfit = next((f"the garment from <Image{i}>" for i, (_, _, use) in enumerate(images, 1) if use == "garment"), look.get("outfit"))
        if avatar.get("setup"):
            opening = f"{avatar['setup']}. The entire subject and the object fill the frame. "
            if outfit:
                opening += f"<Subject1> immediately puts on {outfit}. Keep all other clothes and footwear unchanged. "
            if setting:
                opening += f"The background immediately becomes {setting}. "
            opening += _image_direction(images) if images else ""
        else:
            if outfit:
                opening = f"Immediately <Subject1> changes into {outfit}. Keep all other garments and their colors unchanged. {opening}"
            if setting:
                opening = f"The old background dissolves immediately into {setting}, filling the scene behind <Subject1>. {opening}"
            if avatar.get("framing") == "body":
                opening = f"Hold a full-length view with <Subject1> filling the frame from head to feet. {opening}"
    if _staged_video(session):
        setting = next((f"<Image{i}>" for i, (_, _, use) in enumerate(images, 1) if use == "background"),
                       (look or {}).get("background"))
        if setting and not resume:
            # Give the image-to-video model a change to perform. A static
            # description alone tends to keep the portrait's original room.
            opening = (f"Immediately the entire old background dissolves completely into {setting}. "
                       "In the first second the new setting fills the frame behind <Subject1>'s head and shoulders "
                       f"and stays there. {opening}")
        opening = f"{opening} {session.theater.solo}"
    return build_avatar_caption(f"{opening} {_appearance(look)}".strip(), len(images),
                                references=[_stage_reference(image) for image in images] or None,
                                listening=True, motion="silent" if avatar.get("setup") else "", **_continuity(avatar, look))


class AvatarRun:
    """One avatar run: the session's Vidu S3 Avatar model reading a LiveFeed with a character's portrait, on a thread of its own. It ends when
    the feed is closed (the session ends, its settings change, the user cuts the character off): a conversation can last hours on one run.
    It holds the session's GPU lock while it works: from its start to its first idle, then from each speech it wakes for.
    Voice only (session.video off), the portrait takes the model's place on the stream (still.show): it reads the speech without the GPU,
    needs no warmup and takes no direction."""

    stage_idle = False
    _silent_motion = None

    def __init__(self, session, avatar, shape, resolution, look=(), resume=None, *, reframe=False):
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
        self.stage_idle = _staged_video(session)
        self.warmup = 1 if resume or not session.video else WARMUP_READS
        # The first four silent reads let the portrait acquire the set. Keep the final
        # three for the idle loop, with original stream times for speech and retakes.
        self.present_from = HEAD_SECONDS + 4 * CHUNK_SECONDS if self.stage_idle and not resume else 0
        self.reframe = reframe
        self.zoom = None
        if reframe:
            # Keep the old view on screen while the other portrait acquires the current scene.
            needs_setup = avatar.get("setup") or look or any((session.looks.get(avatar["id"]) or {}).values())
            self.warmup = 1 if resume or not needs_setup else 4
            self.present_from = HEAD_SECONDS + self.warmup * CHUNK_SECONDS
        self.drained = threading.Event()
        self.refresh_loop = (bool(resume) or reframe) and session.video
        self.idle_pose = 0
        self.appearance = _LoopAppearance(spare=not resume)
        self.listening_samples = None
        self.initial_look = session.looks.get(avatar["id"])
        self.reference_files = dict(enumerate(look, 1))
        self.feed, self.placeholder = live_stream.create_feed(rate=AVATAR_RATE, channels=2, lead=None, turn=self.turn if session.video else None, idle_reads=self.warmup, on_idle=self._on_idle)
        if not resume:
            # Warm until idle before the first line. Vidu may share the streamed
            # blocks for these known silent reads, never across the speech boundary.
            self.feed.opening_silence = self.warmup
        self.feed.keep_audio = False  # the recorder has the speech
        self.feed.listener = self._on_read
        self.feed.on_resume = self._on_resume
        self.seed = None
        self.idle = False  # waiting for speech (between lines): no read until the next push
        self.stream_id, self.ended, self.error, self.closing = None, threading.Event(), None, False
        self.first_speech_read = None
        self._speaking = False
        self.direction = None  # (text, refs) waiting for the stream (the run starting)
        self.idle_sent = False  # IDLE_PLAN directs the silence after the last line (sent, not replaced since)
        self.pending_idle = None  # listening instructions for the first silent read after the last words
        self._continuing_performance = False
        self.idle_start = None  # the read at whose chunk the model took it
        self.listen_start = 0  # the read from which the avatar listens (its direction a listening one; None: it speaks): the run starts listening
        self.references = {position: _stage_reference(image) for position, image in enumerate(look, 1)}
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
        threading.Thread(target=self._run, name="Soulmancer run", daemon=True).start()
        if self.session.video:
            threading.Thread(target=self._follow, name="Soulmancer stream", daemon=True).start()

    def _run(self):
        session, face = self.session, self.session.service.face
        try:
            if not session.video:
                from . import still
                portrait = face._fitted(self.avatar["portrait"], self.resolution, self.model_spec[0], tuple(2 * side for side in self.shape[0]),
                                        solo=len(session.avatars) == 1)[0]
                still.show(self.feed, portrait, FPS, CHUNK_FRAMES, self._opened)
                return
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
                from PIL import Image
                caption = _opening_caption(session, self.avatar, self.initial_look, self.look, self.resume, self.reframe)
                self.seed = random.randint(0, 2**31 - 1)
                first = self.resume or session.rewind_frames.pop(self.avatar["id"], None)
                portrait = io.BytesIO(first) if first else self.avatar["portrait"]
                if session.theater and session.theater.play.draft_video:
                    from .theater_render import save_opening
                    save_opening(self, caption, first)
                size, precision, upscale, idle, stabilize = self.shape
                face.generate(portrait, self.placeholder, caption, self.resolution, self.seed, RUN_FRAMES, precision, upscale, idle,
                              size=size, references=[Image.open(path).convert("RGB") for path, _, _ in self.look],
                              spatial_handoff=self.spatial_handoff, dlss_stabilize=stabilize,
                              identity_portrait=self.avatar["portrait"] if self.resume else None,
                              full_body=self.avatar.get("framing") == "body", solo=len(session.avatars) == 1,
                              close_portrait=session.store._portrait_path(self.avatar) if self.avatar.get("framing") == "body" and (not first or self.resume) else None,
                              preview_feed=self.feed,
                              replace_background=bool((self.initial_look or {}).get("background") or any(use == "background" for _, _, use in self.look)),
                              prepare_during_opening=True)
        except Exception as error:
            fatal = _fatal_cuda_error(error)
            if fatal or not self.closing:
                self.error = str(error) or type(error).__name__
                tqdm.write("[Soulmancer] The avatar stopped:\n" + traceback.format_exc())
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
                return self._opened()
            time.sleep(0.05)

    def _opened(self):
        self.stream_id = self.feed.stream.id
        # A performance can be interrupted before its first pause. Keep the final silent
        # half-second in the new view, unless it is already acting with furniture or a vehicle.
        setup_idle = bool(self.reframe and not self.avatar.get("setup") and self.session.idle_animation)
        keep_from = self.present_from
        if self.reframe:
            keep_from -= CHUNK_SECONDS if setup_idle else HEAD_SECONDS
        self.recorder = Recorder(self.session.session_dir / "recordings" / self.run_id, self.feed.stream, AVATAR_RATE, seed=self.seed,
                                 keep=(keep_from, HEAD_SECONDS + self.warmup * CHUNK_SECONDS))
        self.feed.stream.on_publish = self._on_publish
        self._sync_listening_samples()
        self.feed.stream.on_pixels = self._on_pixels
        self.feed.stream.viewer_paces = True  # AvatarPlayer schedules timestamps with its own audio clock
        if self.direction is not None:
            self.instruct(*self.direction)
        self.session.service.publish({"type": "stream", "avatar": self.avatar["id"], "stream": self.stream_id, "head": HEAD_SECONDS,
                                      "present_from": self.present_from, "zoom": self.zoom, "setup_idle": setup_idle})

    def _sync_listening_samples(self):
        enabled = not self.session.theater and self.session.performance is None and self.session.idle_animation
        if enabled != (self.listening_samples is not None):
            self.listening_samples = _ListeningSamples() if enabled else None

    def _on_pixels(self, frames, times):
        self.appearance.observe(frames, times)
        samples = self.listening_samples
        if samples is not None and len(times):
            self.session.service.publish({"type": "listening_samples", "avatar": self.avatar["id"], "stream": self.stream_id,
                                          "frames": samples.pictures(frames, times)})

    def _on_resume(self):
        self.idle = False
        if self.session.video:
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
        if self.reframe and last < self.warmup:
            # The player never received these setup frames. The first visible
            # line must still supply a listening loop for this camera distance.
            self.drained.set()
            return
        animate = self.session.idle_animation  # (without a loop of its own, the page replays the avatar's last one)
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
            self.appearance.remember(first)
            self.refresh_loop = False
        elif self.refresh_loop:
            # A user interruption can truncate a replacement loop. Never replay
            # the previous setting even if the change was detected after lead.
            event["animate"] = False
        self.session.service.publish(event)
        self.drained.set()

    def _on_read(self, index, audio, speech):
        """The avatar read its next half second (on its thread): the page plays its speech when the frames of that time are shown."""
        trace(f"avatar read {index} ({speech / AVATAR_RATE:.2f} s of speech)")
        idle = self.pending_idle
        if not speech and idle is not None:
            animate, refs, optional = idle
            self.pending_idle = None
            if not animate and not self._continuing_performance and self.line_from is not None:
                start = round((self.line_from - HEAD_SECONDS) / CHUNK_SECONDS)
                if self.appearance.changed(start, index) and self.session.idle_animation and not self.session._interrupted():
                    self.refresh_loop = animate = True
            if self.stage_idle:
                # If the visual detector saw a new look, reuse the prepared still
                # listening direction. The first read settles the mouth, the next
                # three form a loop. Avoid a second encoder pass for a surprise blink.
                if animate:
                    self.feed.idle_reads = STAGE_IDLE_READS
                    if self.recorder is not None:
                        self.recorder.listening(HEAD_SECONDS + index * CHUNK_SECONDS, HEAD_SECONDS + (index + STAGE_IDLE_READS) * CHUNK_SECONDS)
                self.instruct(LISTENING_STILL, refs)
            elif animate or (optional and self._can_refresh_idle()):
                self.feed.idle_reads = IDLE_READS
                if self.recorder is not None:
                    self.recorder.listening(HEAD_SECONDS + index * CHUNK_SECONDS, HEAD_SECONDS + (index + IDLE_READS) * CHUNK_SECONDS)
                self.instruct_idle(refs)
                if not self.refresh_loop and self.line_chunks and sum(self.line_chunks) > len(self.line_chunks) * CHUNK_SECONDS:
                    self.session.service.publish({"type": "listening", "avatar": self.avatar["id"], "stream": self.stream_id,
                                                  "from": HEAD_SECONDS + index * CHUNK_SECONDS,
                                                  "to": HEAD_SECONDS + (index + IDLE_READS) * CHUNK_SECONDS})
            else:
                self.instruct(LISTENING, refs)
        if index + 1 == self.warmup and not self.resume and not self.reframe:
            self.feed.forget_chunks()  # its pace from now on (the warmup's chunks captured graphs)
            # its reads 1-5 listened (the last one takes the line's direction): the page keeps them as its idle loop until a pause makes one
            if self.session.video:
                self.session.service.publish({"type": "spare", "avatar": self.avatar["id"], "stream": self.stream_id, "from": max(self.present_from, HEAD_SECONDS + CHUNK_SECONDS),
                                              "to": HEAD_SECONDS + (WARMUP_READS - 1) * CHUNK_SECONDS})
        if speech:
            if self._silent_motion and self.line and 0 < self.line.get("speech_seconds", 0) <= self.spoken + 1e-6:
                self._continue_silently()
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
            samples = self.listening_samples
            if samples is not None and not (self.line and self.line.get("animation")):
                samples.audio(index, mono)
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
                    self._first_publish_stamp = stamp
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
                if not marks.get("continuation"):
                    tqdm.write(f"[Soulmancer] Input to first {'speaking video chunk' if self.session.video else 'words'}: {now - marks['input']:.2f} s (before playback buffering)")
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
                                          "seconds": seconds, "published": self.published_at, "line": marks.get("timed_line")})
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
            rate = self.session.speech_rates.get(self.voice_key, SPEECH_RATE)
            # Allow one chunk for uncertainty in the text estimate until synthesis ends.
            duration = len(line["text"]) / rate
            if self.voice_key not in self.session.speech_rates:
                # The cold rate models continuous speech. Allow for internal pauses until
                # the voice has a measured rate (which already includes its pauses).
                duration += .3 * len(re.findall(r"[.,!?;:…—]+\s+", line["text"]))
            duration = max(duration + CHUNK_SECONDS, self.spoken + self.feed.pending_seconds, line.get("animation", 0))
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
            event = {"from": self.line_from, "refresh_loop": self.refresh_loop, "measure": self.session.video and self.model_spec[2] in (2, 4, 5) and remaining > 0}
            if self.line_marks and self.line_marks.get("following_lines"):
                event["following_lines"] = self.line_marks["following_lines"]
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
        if self.line_marks and self.line_marks.get("line_number") and chunk > 0:
            event["fps"] = round(CHUNK_FRAMES / chunk, 1)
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
            self._sync_listening_samples()
            self._warm_chunks.clear()
            self._speech_chunks.clear()
        self.voice_seed = None
        self.line_marks = marks  # a late publication from an interrupted line cannot time the next reply
        self.line, self.spoken, self.line_chunks, self.line_from, self.line_to, self.first_frames = entry, 0.0, [], None, None, False
        self._last_publish = None
        self.line_duration = None
        self.batches = None

    @property
    def voice_key(self):
        return self.avatar["voice_sample"] if self.avatar["voice"] == "sample" else self.avatar["voice"]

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
            if not self.session.video:
                clip["video"] = False  # the page replays it with its voice's ring
            elif self.avatar.get("framing") == "body":
                clip["full_body"] = True
            if self.session.video and len(self.line_chunks) >= 3:
                # First picture of the first published chunk to first picture of
                # the last. Count media time, not callbacks (upscaling and batching).
                last, stamp = self._last_publish
                frames = round((stamp - self._first_publish_stamp) * FPS)
                elapsed = last - self._first_publish
                if frames > 0 and elapsed > 0:
                    rate = round(frames / elapsed, 1)
                    clip["video_generation"] = {"frames": frames, "seconds": round(elapsed, 4), "fps": rate}
                    tqdm.write(f"[Soulmancer] Avatar video generation between chunks: {rate:.1f} fps "
                               f"({frames} frames in {elapsed:.2f} s, playback {FPS} fps)")
            if self.avatar.get("voice") and self.avatar["voice"] != "sample" and not entry.get("recorded"):
                clip["voice_preset"] = self.avatar["voice"]
            if (seed := getattr(self, "voice_seed", None)) is not None:
                clip["voice_seed"] = seed
            timing = getattr(self, "line_marks", None) or {}
            if timing.get("timed_line") == entry["id"] and "response_ms" in timing:
                clip["response_ms"] = timing["response_ms"]
                if timing.get("direction_io"):
                    clip["direction_io"] = timing["direction_io"]
            self.session.add_clip(clip)
            self.session.playback.generated(entry["id"], self.recorder, window[1])
            if current and self.spoken > 1.0 and not entry.get("recorded") and not entry.get("animation") and not self.session.playback.cancelled(entry["id"]):
                rates, voice = self.session.speech_rates, self.voice_key
                rates[voice] = 0.5 * rates.get(voice, SPEECH_RATE) + 0.5 * len(entry["text"]) / self.spoken

    def prepare_idle(self, last_speaker, refs, *, continuing=False):
        self._continuing_performance = continuing
        animate = self.session.idle_animation and not continuing
        required = animate and self.refresh_loop
        optional = animate and last_speaker and not required
        self.feed.idle_reads = (STAGE_IDLE_READS if self.stage_idle else IDLE_READS) if required else 1
        self.pending_idle = required, tuple(refs), optional

    def _can_refresh_idle(self):
        # TTS often ends before the first picture. Decide on the first silent read,
        # with actual speech timings and enough unplayed speech to cover the work.
        gaps = list(self._speech_chunks)
        if not self._last_publish or len(gaps) < 4 or max(gaps) >= CHUNK_SECONDS or self.session._interrupted():
            return False
        ahead = self.spoken - (time.perf_counter() - self._first_publish)
        return ahead >= IDLE_READS * max(gaps) + .25

    def _idle_captions(self, refs, look=None, pose_index=None, *, avatar=None):
        pose = LISTENING_POSES[self.idle_pose if pose_index is None else pose_index]
        return [(self._caption(pose if text == LISTENING_STILL else text, refs, seconds, listening=True, look=look, avatar=avatar), seconds)
                for text, seconds in IDLE_PLAN]

    def instruct_idle(self, refs=()):
        """The silence after a line, directed read by read from the next one (IDLE_PLAN); False before the stream exists."""
        stream = self.feed.stream
        if stream is None or self.ended.is_set():
            return False
        self.direction = (LISTENING, tuple(refs))
        self._silent_motion = None
        self.idle_sent, self.idle_start = True, None
        stream.on_take = self._taken
        captions = self._idle_captions(refs)
        self.idle_pose = (self.idle_pose + 1) % len(LISTENING_POSES)
        changes = self._opening_changes()
        stream.instruct([{"text": caption,
                          "seconds": seconds, "refs": list(refs), "clear_refs": not refs, "idle": True, "listening": True,
                          **changes} for caption, seconds in captions])
        return True

    def _taken(self, batches):
        """The model took instructions after its last read (on its thread): the newest batch directs it from that read's chunk."""
        newest, read = batches[-1][0], self.feed.reads - 1
        if getattr(self, "recipe", None):
            from .theater_render import save_direction
            save_direction(self, read, batches)
        self.idle_start = read if newest.get("idle") else None
        self.listen_start = read if newest.get("listening") else None

    def instruct(self, text, refs=()):
        """The avatar's direction from its next chunk on (kept until its stream exists, while the run starts)."""
        self.pending_idle = None
        self.idle_sent = False
        self.direction = (text, tuple(refs))
        self._silent_motion = None
        stream = self.feed.stream
        if self.session.video and stream is not None and not self.ended.is_set():
            stream.on_take = self._taken
            listening = text in (LISTENING, LISTENING_SILENT, LISTENING_STILL)
            changes = self._opening_changes()
            def batch(action):
                return [{"text": self._caption(part, refs, seconds, listening, motion=motion), "seconds": seconds,
                         "refs": list(refs), "clear_refs": not refs, "listening": listening, **changes}
                        for part, seconds, motion in _directions(action)]

            instructions = batch(text)
            if isinstance(text, _Animation):
                instructions[0]["motion_seconds"] = text.seconds
                if not text.silent:
                    self._silent_motion = batch(text._replace(continuation=""))
            stream.instruct(instructions)

    def _continue_silently(self):
        """First entirely unvoiced read. Keep the original phase boundaries and the pre-encoded captions."""
        remaining, self._silent_motion = self._silent_motion, None
        elapsed = self.spoken
        while remaining and remaining[0]["seconds"] <= elapsed:
            elapsed -= remaining.pop(0)["seconds"]
        if remaining:
            remaining[0]["seconds"] -= elapsed
            remaining[0]["motion_seconds"] = sum(part["seconds"] for part in remaining)
            self.feed.stream.instruct(remaining)

    def _opening_changes(self):
        """A new backdrop can compete with the original portrait even during idle reads."""
        now = _scene_appearance(self.session.looks.get(self.avatar["id"]))
        opening = _scene_appearance(self.initial_look)
        def background(scene):
            return scene[1], tuple(path for path, use in scene[2] if use == "background")
        return {"opening_changed": now != opening,
                "portrait_background_changed": self.avatar.get("framing") == "close" and background(now) != background(opening)}

    def _caption(self, text, refs, seconds, listening=False, look=None, motion="", *, avatar=None):
        """Use the same wardrobe when encoding directions in advance, speaking and listening."""
        from models.vidu_s3.captions import build_avatar_caption
        if look is None:
            look = self.session.looks.get(self.avatar["id"], {})
        if listening:
            text = f"{text} {_appearance(look)}".strip()
            if _staged_video(self.session):
                text = f"{self.session.theater.solo} {text}"
        references = [self.references.get(ref) for ref in refs]
        return build_avatar_caption(text, len(refs), seconds, continuing=True, references=references if None not in references else None,
                                    listening=listening, motion=motion, **_continuity(avatar or self.avatar, look))

    def end(self):
        self.closing = True
        self.feed.finish()


class LiveSession:
    performance = None
    theater = None
    framing = None
    residency = None

    video = True  # off, the conversation is voice only: Vidu S3 is not loaded, the voice and the ears stay in VRAM beside Deepy and each
    # one gives its blocks back only when the one working needs the room

    def __init__(self, service, mode, avatars, conversation_id, replay=None, video=True):
        from shared.utils import live_stream
        self.service, self.mode, self.avatars, self.video = service, mode, avatars, video
        self.by_name = {avatar["name"].lower(): avatar for avatar in avatars}
        self.store, self.plugin = service.store, service.plugin
        self.cast_ids = [avatar["id"] for avatar in avatars]
        self.conversation_id = conversation_id
        self.session_dir = self.store.conversation_dir(conversation_id)  # its transcript, clips, recordings and uploads
        self.deepy_dir = self.store.deepy_dir(conversation_id)
        self.resumed = (self.deepy_dir / "session.json").is_file()
        from shared.deepy.config import engine_key, get_deepy_runtime_config
        from shared.remote_llm.config import is_remote_engine, resolve_role_engine
        config = self.store.config()
        self.show_deepy_tab = config["show_deepy_tab"]
        self.theater_workspace = None
        self.live_stats = ""
        self.activity = {}
        self.engine_setting = config["deepy_engine"]
        self.bonsai_reserved_ram = config.get("bonsai_reserved_ram", "follow")
        self.engine = soulmancer_engine(config)
        self.remote = self.engine is None and is_remote_engine(resolve_role_engine(get_deepy_runtime_config(), "deepy"))
        self.keep_models = False  # normal End Session and switching keep the models, failures release them
        self.unload_video = False
        self.ready = False  # the session spoke or listened once: everything is loaded
        self.alive, self.stopping, self.finished = True, threading.Event(), threading.Event()
        self.last_user_text = ""
        self._last_voice = None  # latest spoken entry, until the user gets a reply or sends other input
        self._queued_voice = None  # an unclaimed inbox message can still be extended
        self.media = {}  # what the user shared: gallery id -> path
        self.showing = {}  # avatar id -> the direction of its last show, kept for its next line
        self.table = self.store.table(conversation_id)  # avatar id -> the media its character put on its table for the user (put_on_table)
        self.looks = self.store.looks(conversation_id)  # each speaker's outfit, setting and any persistent image references
        self.inbox = queue.Queue()
        self.reply_preview = ReplyPreview()
        self._voice_candidate = None
        self.job = self.run = None  # self.run: the run of the character speaking, or who spoke last
        # every character's run, kept between its lines (its video and its cache go on where they were: no warmup when it speaks again);
        # they share one GPU turn with the voice, the model making their chunks in turns
        self.runs = {}
        self.turn = live_stream.GpuTurn()
        self.workspace = None
        self.speaking_avatar = None
        history = self.store.transcript(conversation_id)
        info = self.store.conversation_info(conversation_id)
        before = (info.get("sessions") or [{"video": video}])[-1].get("video", True)
        self.switched = "" if before == video else VIDEO_ON if video else VIDEO_OFF  # told to Deepy, whose context has the conversation's other mode
        key = self.engine, engine_key(get_deepy_runtime_config())
        previous = getattr(service, "checkpoints", None)
        if previous is not None and (previous.conversation != conversation_id or previous.engine != key):
            previous.clear()
            previous = None
        self.checkpoints = service.checkpoints = previous or Checkpoints(conversation_id, self.deepy_dir, key)
        self.checkpoints.sync(history)
        self.transcript = collections.deque(history, maxlen=200)
        self.clips = self.store.clips(conversation_id)
        self.line_seconds = {}  # line id -> the seconds of its speech (line_audio events), in the snapshot: a page that reconnected lost the events
        self.reset_pacing()
        self.delivery = VoiceDelivery()
        self.failures = 0
        self.marks = {}
        self.user_turn = 0
        self._last_animation = None
        self.refs = {}  # avatar id -> reference positions of its current run (show)
        self._after_say = False  # Deepy goes on after lines said (its turn ends, or it does what they announced): the status stays "listening"
        self._answered = self._listen_reminded = False  # scoped to one user request within a held job
        self._turn_running = False  # Deepy works on a turn (its job is held between turns: the next one is a steering message)
        self._silence = None  # (group) the timer of a silent user's request
        self.pause_revision = 0
        self.paused = False  # Pause: no line is said and a group does not talk on its own until resume() or the user's words; models stay loaded
        self._go_on = False  # (group) resumed: a listen waiting returns at once, the characters go on
        self._typed_at = 0.0  # (group) when the user last typed or held Talk: the silence counts from then
        self._speech_done = threading.Event()
        self._speech_done.set()
        self._interrupt = threading.Event()
        through = max((e.get("avatar_through", e.get("line_number", 0)) for e in history), default=0)
        self.playback = Playback(self, max(through, self.checkpoints.through, info.get("avatar_through", 0)))
        self.replay_request = replay
        self.rewind_history, self.rewind_frames = None, {}
        self.rewind_mark = None
        if not self.resumed and info.get("rewind"):
            # A replay card stays on screen but must enter Deepy exactly once.
            rows = [e for e in history if not replay or e["id"] != replay["id"]]
            if (self.checkpoints.directory / "session.json").is_file():
                self.rewind_mark, self.rewind_history = self.checkpoints.rewind(rows, self.playback.last_number)
            if self.rewind_mark:
                self.deepy_dir = self.checkpoints.directory
            else:
                self.checkpoints.clear()
                self.checkpoints.directory = self.deepy_dir
                self.rewind_history = playback_state(rows, self.playback.last_number, limit=16000)
            self.checkpoints.sync(history)
            self.playback.last_completed = self.rewind_history["last_completed_line"]
            for avatar in self.avatars:
                aid = avatar["id"]
                frame = self.playback.photos.restored_frame(aid, full_body=avatar.get("framing") == "body")
                if frame:
                    self.rewind_frames[aid] = frame
        self._job_lock = threading.RLock()  # a turn ending drains the inbox under this same lock
        self._warming = threading.Lock()  # held while the cast warms up at launch: the first lines wait for it
        self._run_revision = 0
        # soulmancer_say calls Deepy wrote together in one answer (a batch) run one after the other before it reads their results: each call's
        # "running" event says whether Deepy thought since the previous one (_follow_job); a call of the batch after one that returned the
        # user's words is cancelled (_unread_reply)
        self._calls, self._call_seq, self._call_used, self._call_batched, self._thought, self._unread_reply = threading.Condition(), 0, 0, False, True, False
        self._call_ids = set()
        self._tool, self._superseded = None, set()  # the tool Deepy runs now (its events), the jobs cancelled for a new request
        self.gpu = GpuHolds(self.plugin.deepy, self._make_room)

    def configure_residency(self):
        if self.video and not (self.remote or self.theater or self.performance):
            config, server = self.video_config(), self.service.render_config
            _, _, profile, _ = face_spec(config, server)
            self.residency = VideoResidency(profile, _avatar_ram(config, server))

    def _speech_pause(self):
        # A settings change replaces the plan while this Deepy job stays open.
        reason = self.residency.pause_reason()
        return "stream" if reason == "tool" and self.residency.enabled else reason

    def _make_room(self):
        # An interrupted batch may have stopped before its final line could park the voice.
        try:
            self.service.voice.park()
        finally:
            self.service.face.make_room(self.residency)

    # ------------------------------------------------------------------------------------------------------------------------ state

    @property
    def idle_animation(self):
        return self.video and self.store.config()["idle_animation"]

    @property
    def live_words(self):
        """Whether the page sends a message's sound while the user says it, to show its words."""
        return not self.theater and self.performance is None and self.service.ears.live

    def describe(self):
        return {"mode": self.mode, "cast": self.cast_ids, "video": self.video, "framing": self.framing, "alive": self.alive, "ready": self.ready, "resumed": self.resumed, "conversation": self.conversation_id, "clips": self.clips[-200:],
                "performance": self.performance is not None, "activity": self.activity, "stats": self.live_stats, "live_words": self.live_words,
                **({"theater": self.theater.describe()} if self.theater else {}),
                "streams": {avatar: run.stream_id for avatar, run in list(self.runs.items()) if run.stream_id is not None and not run.ended.is_set()},
                "present_from": {run.stream_id: run.present_from for run in list(self.runs.values()) if run.stream_id and run.present_from},
                "speaking": self.speaking_avatar, "transcript": list(self.transcript), "table": self.table_view(), "line_seconds": dict(self.line_seconds), **self.pause_state()}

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
            self.checkpoints.append(entry)
            self.service.publish({"type": "transcript", **entry})
        self.service.publish({"type": "table", "avatar": avatar["id"], "items": self.table_view()[avatar["id"]]})
        return {"status": "done", "note": f"On {avatar['name']}'s table, in front of the user, who can open, play and keep them. Go on with soulmancer_say."}

    def status(self, phase, text=""):
        self.ready = self.ready or phase in ("speaking", "listening", "hearing")  # launched: the page's start card goes
        if self.paused and phase in ("listening", "thinking", "speaking"):  # (Deepy may still end its turn: the page says paused)
            phase, text = "paused", ""
        self.service.publish({"type": "status", "phase": phase, "text": text})

    def say_line(self, role, name, text, avatar=None, recording=None, media=(), take=None, line_number=None, story_change=None, visible=None, animation=None):
        """recording: the audio file of the user's spoken words, kept with the conversation (voices/<entry id>.<suffix>) for its export."""
        entry = {"id": uuid.uuid4().hex[:10], "role": role, "name": name, "text": text, "avatar": avatar, "time": time.time()}
        if animation:
            entry["animation"] = animation.seconds
            if animation.silent:
                entry["speech_seconds"] = 0
        if story_change:
            entry["story_change"] = story_change
        if line_number is not None:
            entry["line_number"] = line_number
        elif role == "user" and self.playback.last_number:
            # A cut removes queued transcript entries. Keep their numbers reserved on resume.
            entry["avatar_through"] = self.playback.last_number
        if take:
            entry["take"] = {"text": take["speech"], "action": take["action"]}
            if take.get("recorded"):
                entry["recorded"] = True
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
        if self.theater:
            self.theater.remember(self, entry, visible)
        self.transcript.append(entry)
        if not self.theater or self.theater.preview is None:
            self.store.append(self.conversation_id, "transcript.jsonl", entry)
            self.checkpoints.append(entry)
        self.service.publish({"type": "transcript", **entry})
        return entry

    def add_clip(self, clip):
        with self.playback.lock:
            if self.theater and self.theater.preview is not None:
                self.theater.preview["clip"] = clip
                return
            if self.playback.trim(clip):
                self.clips.append(clip)
                self.store.append(self.conversation_id, "clips.jsonl", clip)
                self.service.publish({"type": "clip", **clip})

    def deepy_status(self, text="", progress=None, detail=""):
        event = {"type": "deepy", "conversation": self.conversation_id, "text": text, "progress": progress, "detail": detail}
        if self.activity != event:
            self.activity = event
            self.service.publish(event)

    def chat_update(self, update):
        if self.show_deepy_tab:
            self.service.publish({"type": "deepy_chat", "conversation": self.conversation_id,
                                  "update": update})

    def writer_options(self):
        # The play owns one Deepy session, even with its window closed. Between
        # requests return the GPU to speech/video and let other plugins use Deepy.
        title = self.theater.draft.title if self.theater and self.theater.draft else ""
        if self.theater_workspace is None:
            from .theater import play_workspace
            self.theater_workspace = play_workspace(self.plugin.deepy, self.store, self.conversation_id,
                                                    title if self.theater and self.theater.play.free_stage else "")
        return dict(session_dir=self.deepy_dir, workspace=self.theater_workspace, title=title[:120] or "Studio", thinking=THINKING,
                    on_activity=Activity(self), chat_events=self.chat_update)

    # ------------------------------------------------------------------------------------------------------------------------ lifecycle

    def start(self):
        threading.Thread(target=self._main, name="Soulmancer session", daemon=True).start()

    def _settings(self):
        """What this session runs with, kept in its conversation (store.note_session) for the metadata of its exported video."""
        from shared.deepy.config import get_deepy_runtime_config
        from shared.remote_llm.config import resolve_role_engine
        config = self.video_config()
        video = {}
        if self.video:
            model_type, encoder, profile, options = face_spec(config, self.service.render_config)
            made, upsampling = render_plan(config, self.service.render_config)
            intensity = dlss_intensity(upsampling)
            video = {"avatar_model": avatar_model_label(model_type, options), "refinement": options["refinement"],
                     "text_encoder": TEXT_ENCODERS["w4a8" if encoder else "int8"][0],
                     "memory_profile": profile, "video_quality": RESOLUTIONS[config["resolution"]], "made_at": made, "upsampling": upsampling or None,
                     "upscaler": config["upscaler"], "rendering": config["upscaling"],
                     "dlss_intensity": intensity,
                     "dlss_stabilize": config.get("dlss_stabilize", True) if intensity is not None else None,
                     "kv_cache": video_kv_cache(config, self.service.render_config), "idle_kv": idle_cache_modes(config, self.service.render_config),
                     "idle_animation": config["idle_animation"]}
        deepy = get_deepy_runtime_config()
        if self.engine is not None:
            deepy = self.engine.apply(deepy)
        return {"started": datetime.datetime.now().isoformat(timespec="seconds"), "video": self.video, **video, "voice_weights": voice_weights(config, self.plugin.server_config),
                "deepy": resolve_role_engine(deepy, "deepy"), **({} if self.remote else {"deepy_quantization": deepy.get("prompt_enhancer_quantization"),
                "deepy_context_tokens": deepy.get("deepy_context_tokens"), "deepy_speculative_decoding": deepy.get("prompt_enhancer_speculative_decoding")})}

    def _main(self):
        # Theater releases Deepy between requests, including during director review.
        with self.plugin.deepy.keep_chat_open(self.deepy_dir) if self.theater else nullcontext():
            self._run_session()

    def _run_session(self):
        try:
            self.store.note_session(self.conversation_id, self._settings())
            if self.theater and not self.theater.prepare(self):
                return
            if self.theater:
                self.theater.prepare_production(self)
                if self.stopping.is_set():
                    return
            with self.gpu.holding("start"):  # no generation starts meanwhile: the models loaded beside (an idle model of the queue) leave
                self.plugin.hold_main_profile(GUEST_PROFILE, keep=OWN_MODELS)
                self.configure_residency()
                if not self.video and self.service.face.model is not None:  # (kept by a session with video that ended just before)
                    self.service.face.release()
                    self.service.publish({"type": "transformer", "loaded": False})
            if self.theater and os.environ.get("WANGP_SOULMANCER_TRACE", os.environ.get("WANGP_AVATAR_TRACE")):
                _TRACE["t0"] = time.perf_counter()
                _trace_encoder()
                trace("play approved")
            self.status("loading", "Loading the Voice" if self.performance or self.theater else "Loading the voice and the ears")
            self.service.voice.stays = not self.video or bool(self.residency and self.residency.audio)
            self.service.voice.load(lambda text: self.status("loading", text), weights=voice_weights(self.store.config(), self.plugin.server_config))
            if self.theater:
                self.theater.run(self)
                return
            if self.performance:
                self.performance.run(self)
                return
            self.service.ears.load()
            if self.service.voice.stays:
                self.service.ears.stay()  # (before Deepy, which places its experts in the VRAM it finds free)
            self.service.ears.wake()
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
            tqdm.write("[Soulmancer] The session could not start:\n" + traceback.format_exc())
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
        brief = cast_brief(self.avatars, user, config.get("user_about", ""), self.video)
        today = datetime.datetime.now().strftime("%A %d %B %Y, %H:%M")
        if self.resumed:
            start = (f"{user} is back for a new session ({today}). Greet them again briefly in character with soulmancer_say, and you may mention what you "
                     "talked about last time. If the last session ended before you did something you had announced (an image to make or show, "
                     "something to look up), say so in your greeting and do it now, then speak again when it is done.")
        elif len(self.avatars) == 1:
            start = f"The session starts now ({today}). Greet {user} and introduce yourself in character with soulmancer_say, in one or two short sentences."
        else:
            start = f"The session starts now ({today}). The characters greet {user} and introduce themselves briefly, one line each, in one soulmancer_say call."
        start += self.switched
        if self.video:
            start += " Keep the existing setting and lighting. For the greeting, use a small gesture or expression only."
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
            brief = ""
            if self.rewind_mark is None:
                config = self.store.config()
                brief = cast_brief(self.avatars, config.get("user_name") or "the user", config.get("user_about", ""), self.video) + "\n"
            history = json.dumps(self.rewind_history, ensure_ascii=False, separators=(",", ":"))
            request = (f"{brief}Playback rewound.{self.switched} Only retained lines happened after the restored point. "
                       f"Ignore discarded lines and the unheard end of a partial line. Earlier requests are already answered.\n{history}"
                       f"\nContinue directly without another greeting. Here is the user's new request.\n{request}")
            self.rewind_history = None
        self._answered = self._listen_reminded = self._after_say = self._unread_reply = False
        with self._job_lock:
            self._turn_running = True
            if self.job is not None and not self.job.done() and not self.job.yield_requested.is_set():
                self.job.steer(request)
                return
        title = " & ".join(a["name"] for a in self.avatars)
        assistant = {"name": title, "persona": cast_persona(self.avatars)}
        # the cast's own workspace (its media in the plugin's folder): the same for every session of the cast, a fresh start included
        folder = self.store.media / self.store.cast_key(self.cast_ids)
        workspace = self.plugin.deepy.ensure_workspace(title[:120], str(folder))
        references = self.playback.photos.attachments(folder)
        if self.replay_request:
            references.extend(item["path"] for item in self.replay_request["media"] if item["kind"] != "document")
            self.replay_request = None
        shared_memory = self._shared_memory()
        options = {"on_prompt_checkpoint": self._remember_prompt}
        if self.rewind_mark is not None:
            options["rewind"] = self.rewind_mark
        tools = None if self.video else VOICE_TOOLS
        if self.residency is not None:
            tools = {"soulmancer_say": {"pause_reason": self._speech_pause}}
        if not self.remote and not self.theater and not self.performance:
            tools = {**(tools or {}), "soulmancer_listen": {"reply_preview": self.reply_preview}}
        with self._job_lock:
            self.job = self.plugin.deepy.run(request, media=references, session_dir=self.deepy_dir, workspace=workspace, title=title[:120],
                                             documents=self.session_dir / "documents",
                                             generation_skill=True, plugin_toolboxes=False, required_models=template_models("edit_image", "gen_video_with_refs"),
                                             instructions=(INSTRUCTIONS if self.video else VOICE_INSTRUCTIONS) + (MEMORY_RULES if shared_memory else ""),
                                             tool_overrides=tools, assistant=assistant, thinking=THINKING,
                                             beside_generation=True, shared_memory=shared_memory, hold=True, engine=self.engine, yield_on_request=True,
                                             chat_events=self.chat_update if self.show_deepy_tab else False, on_activity=Activity(self), **options)
            job = self.job
        threading.Thread(target=self._follow_job, args=(job,), name="Soulmancer Deepy job", daemon=True).start()
        deadline = time.monotonic() + 60
        while self.workspace is None and time.monotonic() < deadline and not self.stopping.is_set() and not job._done.is_set():
            time.sleep(0.05)

    def _remember_prompt(self, mark):
        # A long held job can take many inputs through soulmancer_listen alone.
        # Never bind an unsent user card to the preceding model response.
        if self.stopping.is_set() or not self.inbox.empty() or self.playback.feedback:
            mark.release()
            return
        self.checkpoints.receiver()(mark)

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
        failure = None
        try:
            for event in job.events():
                if event.kind in ("status", "stats", "tool", "started"):
                    trace(f"deepy {event.kind}: {str(event.data)[:140]}")
                if event.kind == "started":
                    if self.rewind_mark is not None:
                        self.store.resumed_context(self.conversation_id, self.deepy_dir)
                        self.rewind_mark = None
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

                elif event.kind == "tool" and event.data and event.data.get("status") == "running":
                    self._tool = event.data.get("name")
                    if self._tool not in ("soulmancer_say", "soulmancer_show", "soulmancer_photos", "soulmancer_listen") and self._after_say:  # it does what its lines announced
                        self._after_say = False
                        self.status("thinking", "")
                    self._call_started(event.data)

                elif event.kind == "tool" and event.data and event.data.get("status") == "error":
                    self._tool = None  # (Deepy reads the error and tries again: the console has it, the page shows no alarm for it)
                    tqdm.write(f"[Soulmancer] Deepy's tool {event.data.get('name', '')} failed: {event.data.get('error', '')}")
                if event.kind == "tool" and event.data and event.data.get("status") in ("done", "cancelled", "interrupted"):
                    self._tool = None
                if event.kind == "turn":
                    self._turn_end(job, (event.data or {}).get("reply", ""))
            result = job.result()
            if result.status == "error" and not self.stopping.is_set():
                tqdm.write(f"[Soulmancer] Deepy's job ended with an error: {result.error}")
                failure = f"Deepy: {result.error}"
        except Exception as error:
            failure = f"Deepy stopped: {error}"
        finally:  # the job ended (the session, a cancellation or a failure)
            if failure and not self.stopping.is_set() and job not in self._superseded:
                # The opening job can fail while the cast is warming up. Nothing
                # will finish the greeting, so return to the picker instead of listening.
                if not self.ready:
                    self.stop()
                self.service.publish({"type": "error", "text": failure})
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
            tqdm.write(f"[Soulmancer] Deepy's turn failed: {reply[len(ASSISTANT_CRASHED):]}")
            self.service.publish({"type": "error", "text": f"Deepy failed: {reply[len(ASSISTANT_CRASHED):]}"})
            reply = ""
        elif reply and self._unread_reply:
            # A held job reports its last markdown, which may precede the last
            # listen. Never replay that earlier answer on an empty turn.
            reply = job.current_reply()
        lines, shows = written_calls(reply)
        if not stopping:
            for show in shows:
                show["speaker"] = show["speaker"] or (lines or [{}])[0].get("speaker", "")
                tqdm.write(f"[Soulmancer] Deepy wrote its 'show' call as text: {self.plugin.soulmancer_show(**show)}")
        prose = self._prose_lines(reply) if reply and not lines and not self._answered else []
        played = not stopping and bool(lines or prose)
        if played and not self.remote and self.video and not (self.residency and self.residency.sharing):
            self.plugin.deepy.release_vram(timeout=10, beside_generation=True, job=job)  # (its held job stays open between turns)
        if not stopping and lines:  # Deepy wrote its say call as text: played as if called
            tqdm.write("[Soulmancer] Deepy wrote its 'say' call as text: playing its lines")
            threading.Thread(target=self._play_written, args=(lines,), daemon=True).start()
        elif not stopping and prose:  # Deepy answered in plain text: a short reply is spoken by the first character
            tqdm.write("[Soulmancer] Deepy ended its turn without 'say': speaking its short reply")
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
                request += "\nPlayback interrupted. " + json.dumps(message["playback"], ensure_ascii=False, separators=(",", ":"))
        if media:
            request += "\nShared media: " + ", ".join(f"{item['id']} ({item['kind']}, {item['name']})" for item in media)
        # Deepy can split a steering message at blank lines. Keep the cast's
        # directions and playback report in the same prompt as the user's words.
        return f"{request}\n({messages[-1]['note']})"

    def _wait_silence(self, delay=None):
        """A group conversation goes on while the user stays silent: after a silence (or delay), a new request lets the characters talk
        together. Not while paused."""
        silence = SILENCE_SECONDS[self.mode]
        if silence is None or self.paused or self.performance or self.theater:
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

    def pause_state(self):
        return {"paused": self.paused, "pause_revision": self.pause_revision}

    def _publish_pause(self):
        self.pause_revision += 1
        self.service.publish({"type": "paused", "conversation": self.conversation_id, **self.pause_state()})

    def pause(self):
        """Pause the browser clock. Finish generating the current line, then wait between lines."""
        if self.paused or self.stopping.is_set():
            return
        self.paused, self._silence, self._go_on = True, None, False
        self.reply_preview.cancel()
        self._publish_pause()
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
        self._publish_pause()
        self.status("listening", "")
        if self.theater:
            self.theater.resumed(self)
        elif SILENCE_SECONDS[self.mode] is not None:
            self._go_on = not self.playback.viewers
            self._wait_silence(0.5 if self._go_on else None)

    def stop(self):
        if self.stopping.is_set():
            return
        self.stopping.set()
        self.reply_preview.cancel()
        if self.theater:
            self.theater.wake.set()
        self.inbox.put(None)
        self._interrupt.set()

    def _shutdown(self):
        from shared import diagnostics
        diagnostics.end_session("Soulmancer", self.plugin.deepy._service._session)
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
        if self.theater:
            self.theater.discard_commands()
        self.service.voice.stays = False
        self.service.ears.rest()
        try:
            if self.keep_models:
                if self.unload_video:
                    self.service.face.release()
                    self.plugin.deepy.clear_cached_checkpoints()
                else:
                    self.service.face.make_room()
                self.service.voice.rest()
            else:
                self.service.release_models()
        finally:
            self.gpu.close()
            self.plugin.hold_main_profile(None)
        self.status("idle", "Session ended")
        self.service.publish({"type": "session", "session": None})

    # ------------------------------------------------------------------------------------------------------------------------ avatar runs

    def video_config(self, config=None):
        # The running Deepy job keeps its engine and RAM choice until the conversation reopens.
        config = self.store.config() if config is None else config.copy()
        config.update(deepy_engine=self.engine_setting, bonsai_reserved_ram=self.bonsai_reserved_ram)
        if self.theater and self.theater.play.draft_video:
            return dict(config, upscaling="maximum_speed")
        return config

    def face_model(self):
        spec = face_spec(self.video_config(), self.service.render_config)
        if self.residency and self.residency.enabled:
            spec[3]["stream_directions"] = True
        return spec

    def _shape(self, avatar, config):
        """A solo performance follows the photo. A group's characters share one size, the narrowest fitted portrait's
        (with a roughly 3:4 minimum aspect). Runs of one size share the model's caches, so they all warm up at launch and keep their
        runs between turns, where characters of different sizes would end each other's runs at every change of speaker."""
        server_config = self.service.render_config
        resolution, upscale = render_plan(config, server_config)
        face, model_type = self.service.face, face_model(config, server_config)[0]
        if len(self.avatars) == 1:
            size = face.size(avatar["portrait"], resolution, model_type, solo=True, full_body=self.video and avatar.get("framing") == "body")
        else:
            size = min((face.size(other["portrait"], resolution, model_type) for other in self.avatars), key=lambda size: size[1] / size[0])
        stabilize = dlss_intensity(upscale) is not None and config.get("dlss_stabilize", True)
        idle = idle_cache_modes(config, server_config)
        if _staged_video(self) and len(self.avatars) > 1:
            # The video ring and audio already follow the speaker. Preserve image K/V as
            # well so the next entrance needn't encode the same stage references again.
            if config.get("idle_reference", "auto") == "auto":
                idle["reference"] = "bf16"
        return (size, video_kv_cache(config, server_config), upscale, idle, stabilize), resolution

    def reset_pacing(self):
        """A new configuration starts with no measurements, even if a run can be reused."""
        self.pace_revision = object()
        self.speech_rates = {}
        self.lateness = 0.4 if self.video else 0.0  # (without a video to make, the voice alone sets the pace)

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

    def _stage_aspect(self, config):
        resolution = render_plan(config, self.service.render_config)[0]
        model_type = face_model(config, self.service.render_config)[0]
        aspect = min(self.service.face.frame_aspect(a["portrait"], resolution, model_type, solo=len(self.avatars) == 1) for a in self.avatars)
        for actor in self.theater.cast:
            actor["aspect"] = aspect

    def _prime_entrances(self, actors):
        """One text encoder pass before starting the individual video streams."""
        planned = _staged_video(self)
        if not self.video or not actors or (not planned and len(actors) == 1) or self.stopping.is_set() or self._interrupted():
            return
        captions = []
        for actor in actors:
            look = self.looks.get(actor["id"], {})
            captions.append(_opening_caption(self, actor, look, _opening_images(look)))
        # A shared opening is already cached by the first stream. Leave it on
        # that path so loading the face model can overlap Deepy's greeting.
        if not planned and len(set(captions)) == 1:
            return
        with self.gpu.holding("cast"), self.turn.hold():
            face = self.service.face
            face.load(*self.face_model())
            if any(caption not in face.model.text_encoder_cache for caption in captions):
                if planned:
                    captions.extend(self._stage_captions())
                face.encode_directions(captions)

    def _stage_captions(self):
        """Prime only known, reference-free captions. The live path checks the
        exact text again after each change of stage, speaker or appearance."""
        from models.vidu_s3.captions import build_avatar_caption
        captions, listening = [], set()
        rows, looks = self.theater.upcoming_rows(self)
        for aid, look in looks.items():
            if aid not in self.looks and not look.get("images"):
                actor = self.avatars[self.cast_ids.index(aid)]
                captions.append(_opening_caption(self, actor, look, ()))
        for actor, _, _, action, look, _ in self._planned_lines(rows, initial_looks=looks):
            if look.get("images"):
                continue
            captions.append(build_avatar_caption(action, seconds=DIRECTION_SECONDS, continuing=True, **_continuity(actor, look)))
            # A queued costume or set change also changes that actor's silent
            # direction. Include it now to avoid streaming the encoder on entry.
            still = f"{self.theater.solo} {LISTENING_STILL} {_appearance(look)}".strip()
            if (actor["id"], still) not in listening:
                listening.add((actor["id"], still))
                captions.append(build_avatar_caption(still, seconds=DIRECTION_SECONDS, continuing=True,
                                                     listening=True, **_continuity(actor, look)))
        return captions

    def _warm_cast(self):
        """At launch, while Deepy loads and writes its greeting: every character's run started and warmed up in turn (its cache filled, its
        graphs captured, its first idle loop made), then resting. No character then waits for its warmup at its first line: the runs are
        made in turns. Characters of another video size than the first one's warm up at their first line (they cannot share its caches)."""
        revision = self._run_revision
        config = self.video_config()
        actors = [self.avatars[i-1] for i in self.theater.visible] if self.theater else self.avatars
        if not actors:
            return
        first = self._shape(actors[0], config)[0]
        if self.theater:
            self._stage_aspect(config)
        actors = [avatar for avatar in actors if self._shape(avatar, config)[0] == first]
        self._prime_entrances(actors)
        for avatar in actors:
            with self.service.run_lock:
                if revision != self._run_revision:
                    return
                run = self._start_run(avatar)
            if run is None:
                return
            deadline = time.monotonic() + LAUNCH_SECONDS  # (its model loaded the first time: minutes from a cold drive)
            while run.feed.reads < run.warmup and not run.ended.is_set() and not self.stopping.is_set() and time.monotonic() < deadline:
                time.sleep(0.05)
            if run.feed.reads >= run.warmup:  # warm: it rests (resting earlier, it would wait for speech with its warmup unfinished)
                run.feed.rest()

    def _warm_actor(self, avatar, *, backstage=None):
        """One late entrance, on the ordinary GPU turn. A returning actor is already warm."""
        run = self._start_run(avatar, backstage=backstage)
        if run is None:
            return
        deadline = time.monotonic() + WARMUP_SECONDS
        while not run.drained.wait(.05):
            if run.ended.is_set() or self.stopping.is_set() or self._interrupted():
                break
            if time.monotonic() >= deadline:
                run.end()
                raise RuntimeError(f"{avatar['name']} did not finish preparing the video stream.")
        return run

    def _launch_left(self):
        """The launch's loading status once Deepy is loaded: the cast warming up, then Deepy's greeting."""
        if self.video and self._warming.locked():
            names = [avatar["name"] for avatar in self.avatars]
            return f"Bringing {' & '.join(names) if len(names) < 3 else ', '.join(names[:-1]) + ' & ' + names[-1]} on screen"
        return "Writing the greeting"

    def _rest_avatar(self):
        """Deepy is about to think: the avatar gives the GPU back at its next read instead of after its reads of silence (a remote Deepy needs
        none: the avatar listens on)."""
        run = self.run
        if run is not None and not run.ended.is_set() and not self.remote:
            run.feed.rest()

    def _start_run(self, avatar, *, backstage=None, original=False):
        """The run of avatar's character, made the current one: the run kept since its last line (its video goes on where it was, without a
        warmup), or a new one (its warmup first). The character who spoke before rests (its run gives the GPU back at its next read and
        idles). The model makes videos in turns only of one size and KV cache (they share its caches): the runs of another end first."""
        with self.service.run_lock:
            if backstage is not None and (avatar["id"] in self.runs or self._interrupted()):
                return None
            return self._start_run_locked(avatar, backstage=backstage, original=original)

    def _start_run_locked(self, avatar, *, backstage=None, original=False):
        if self.stopping.is_set():
            return None
        previous, run = self.run, self.runs.get(avatar["id"])
        # Close stale causal state under Soulmancer's GPU ownership, never on a browser request while Deepy is using it.
        restart = self.playback.take_restart(avatar["id"])
        switching = _switching_view(run, avatar)
        if original:
            # A caption can restore the clothing but leave the last scene in the rolling history.
            # Use the same one-read restart as an interruption, seeded from the portrait.
            restart = {"frame": Path(avatar["portrait"]).read_bytes(), "references": ()}
        elif switching:
            current = self.looks.get(avatar["id"], {})
            frame = None
            if not avatar.get("setup"):
                frame = self.playback.matching_frame(avatar, current)
                # With no saved frame, use the actual portrait path. Passing the photo
                # as a resume frame bypasses matching and encodes the same photo twice.
            refs = restart["references"] if restart else [run.reference_files[i] for i in self.refs.get(avatar["id"], ()) if i in run.reference_files]
            restart = {"frame": frame, "references": refs}
        if previous is not None and previous is not run and not previous.ended.is_set():
            previous.feed.rest()
        if not restart and run is not None and not run.ended.is_set():
            if run is not previous:
                self.run = run
                self.service.publish({"type": "cast", "active": avatar["id"]})
            return run
        config = self.video_config()
        shape, resolution = self._shape(avatar, config)
        others = [other for other in self.runs.values() if other.shape != shape and not other.ended.is_set()]
        for other in others:
            other.end()
        for other in others:
            other.ended.wait()
        if backstage is None:
            if self.theater:
                self.status("loading", f"Preparing {avatar['name']}")
            elif self.video:
                self.status("loading" if previous is None else self.service.status["phase"], f"Bringing {avatar['name']} on screen")
        if self.theater and backstage is None and not restart and not self._warming.locked() and self.theater.current_scene:
            self._prime_entrances([avatar])
        opening = self.looks.get(avatar["id"], {}) if backstage is None else backstage
        look = _opening_images(opening)
        if restart:
            look = restart["references"]
        replacement = AvatarRun(self, avatar, shape, resolution, look, restart and restart["frame"], reframe=switching)
        if switching and run.avatar.get("framing") != avatar.get("framing"):
            replacement.zoom = "out" if avatar["framing"] == "body" else "in"
        if original:
            replacement.initial_look = {}
        elif backstage is not None:
            replacement.initial_look = backstage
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
        if backstage is None:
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
        self._restart(run)  # a failure: go on

    def _restart(self, run):
        with self.service.run_lock:
            if self.run is run and not run.closing:
                self.run = None
                self._start_run_locked(run.avatar)

    @staticmethod
    def mark_script(marks, job):
        marks["said"] = time.perf_counter()
        marks["thinking_parts"] = _thinking_parts(marks, job)

    def mark_answer(self, marks, lead, stream, start):
        """Report the first speaking picture per Studio line or per Avatar reply."""
        if marks is not None and marks is self.marks and "input" in marks and "avatar" not in marks:
            marks["avatar"] = marks["first_chunk"]
            elapsed = marks["first_chunk"] - marks["input"]
            voice_start = "synthesis" if "synthesis" in marks else "said"
            parts = {name: marks[end] - marks[start] for name, start, end in (("ears", "input", "heard"), ("mind", "heard", "said"),
                                                                               ("prepare", "said", "synthesis"), ("voice", voice_start, "voiced"),
                                                                               ("avatar", "voiced", "first_chunk")) if start in marks and end in marks}
            preparation = _preparation_parts(marks)
            marks["response_ms"] = {k: round(v * 1000) for k, v in parts.items()}
            marks["response_ms"]["preparation"] = {k: round(v * 1000) for k, v in preparation.items()}
            if marks.get("thinking_parts"):
                marks["response_ms"]["thinking"] = {k: round(v["seconds"] * 1000) for k, v in marks["thinking_parts"].items()}
            self.service.publish({"type": "timing", "parts": parts, "face_parts": _face_parts(marks), "thinking_parts": marks.get("thinking_parts", {}),
                                  "drafts": [dict(d) for d in marks.get("drafts", ()) if "seconds" in d and ("accepted" in d or "rewind" in d)],
                                  "preparation_parts": preparation, "direction_io": marks.get("direction_io"),
                                  "diagnostic_id": getattr(marks.get("diagnostic"), "id", None),
                                  "total": elapsed, "lead": lead, "line": marks.get("timed_line"),
                                  "line_number": marks.get("line_number"),
                                  "avatar_stream": stream, "from": start, "client_started": marks.get("client_started"),
                                  "first_chunk": elapsed})

    def on_speaking(self, run, speaking):
        if not speaking and self.speaking_avatar != run.avatar["id"]:  # (the previous speaker's last read, after the next one started)
            return
        self.speaking_avatar = run.avatar["id"] if speaking else None
        self.service.publish({"type": "speaking", "avatar": self.speaking_avatar})

    # ------------------------------------------------------------------------------------------------------------------------ the user

    def _awaiting_voice_reply(self, playback=None):
        """A reply still queued on this page hasn't answered the user's voice yet."""
        with self.playback.lock:
            if self._last_voice is None or not self.transcript:
                return False
            if self.transcript[-1] is self._last_voice:
                return True
            if playback and not playback.played:
                # The cut has not been applied yet. Check what immediately preceded the first unheard line.
                entries = reversed(self.transcript)
                for entry in entries:
                    if entry["id"] == playback.line:
                        return next(entries, None) is self._last_voice
            return False

    def user_input(self, text, media=(), source="text", started=None, recording=None, client_started=None, playback=None, delivery="", preferences="", thinking_grace_ms=None, live=None):
        text = " ".join(str(text or "").split())
        if not text and not media:
            return
        # An interruption carries both the cursor and the user's words.
        # Don't let the active say call return half the request and force an extra listen.
        with self.playback.lock if playback or source == "voice" else _nullcontext():
            if playback:
                self.playback.interrupt(playback)
            self._receive_input(text, media, source, started, recording, client_started, delivery, preferences, thinking_grace_ms, live)

    def preview_voice(self, text, samples, preferences, deadline=0):
        if (not self.reply_preview.waiting or self.stopping.is_set() or self.paused or not self._speech_done.is_set()
                or not self.inbox.empty() or self._awaiting_voice_reply() or self.playback.feedback):
            return None
        text = " ".join(text.split())
        delivery = ""
        if self.store.config()["voice_delivery"] and len(self.delivery.recent) >= 3:
            delivery = copy.deepcopy(self.delivery).observe(text, samples.float().cpu().numpy())
        note = self._input_note(text, "voice", [], False, delivery, preferences, preview=True)
        return self.reply_preview.offer({"user": text, "turn": self.user_turn + 1, "note": note},
                                        prepare_audio=lambda calls, finished, timing: self._preview_audio(calls, finished, timing, deadline))

    def _preview_audio(self, calls, finished, timing, deadline):
        """Only synthesize an explicit first say. The real call still plans the line and checks it before use."""
        if not calls or calls[0].get("name") != "soulmancer_say" or deadline - time.monotonic() < .06:
            return None
        args = calls[0]["arguments"]
        lines = args.get("lines") or [args]
        if not isinstance(lines, list) or not all(isinstance(line, dict) for line in lines):
            return None
        if any(line.get("animation") for line in lines):
            return None
        line = merge_lines(lines)[0]
        avatar, voiced, speech = self._spoken_line(line)
        voice = self.service.voice
        if not speech or voice.pipeline is None or voice.speaking.locked():
            return None
        from mmgp import runtime
        # Keep Deepy's live checkpoint intact. Only use room left over for the warmed voice.
        if runtime.free_vram() < 2 * 2**30:
            return None

        def cancelled():
            return finished() or self.paused or self.stopping.is_set() or time.monotonic() >= deadline

        if not cancelled():
            draft = SpeechDraft(avatar, voiced, timing).synthesize(voice, self.turn, cancelled)
            if draft is not None and self.video and not cancelled() and deadline - time.monotonic() >= .025:
                try:
                    self._preview_video(draft, line, cancelled)
                except Exception as exc:
                    tqdm.write(f"[Soulmancer] Skipping speculative video: {exc}")
            return draft

    def _preview_video(self, draft, line, cancelled):
        """Use a warm speaker only. A preview must not switch shots, apply looks or wake another run."""
        from mmgp import runtime
        if not self.residency or not self.residency.enabled or self.performance or self.theater or runtime.free_vram() < 4 * 2**30:
            return
        planned = self._planned_lines([line])
        if not planned:
            return
        avatar, _, _, action, look, changed = planned[0]
        aid = avatar["id"]
        run = self.runs.get(aid)
        if (run is None or changed or self.refs.get(aid) or look != self.looks.get(aid, {})
                or _switching_view(run, avatar) or not run.drained.is_set() or not run.idle):
            return
        # With suspension, starting the transformer beside Deepy makes MMGP
        # stream the blocks again on subsequent passes. Only warm the video
        # inputs and decoder until the ordinary handoff frees the weights.
        caption = run._caption(action, (), DIRECTION_SECONDS) if self.residency.sharing else None
        with self.turn.hold():
            prepare = run.feed.preview_chunk
            if prepare is None or run.closing or run.ended.is_set() or not run.idle or cancelled():
                return
            started = time.perf_counter()
            try:
                draft.video = self.service.face.preview_video(prepare, draft.chunks, caption, run._opening_changes(), draft.timing, cancelled)
            finally:
                draft.timing["video_seconds"] = time.perf_counter() - started

    def _receive_input(self, text, media, source, started, recording, client_started, delivery, preferences, thinking_grace_ms, live=None):
        if self.paused:  # the user's words resume a paused conversation
            self.paused = False
            self._publish_pause()
        if previous := self.marks.get("diagnostic"):
            previous.finish("cancelled", "Interrupted by a new message")
        self.marks = {"input": started if started is not None else time.perf_counter(), "client_started": client_started}
        self._voice_candidate = live.confirmed if live is not None else None
        if live is not None and live.draft_timings:
            self.marks["drafts"] = live.draft_timings
        _TRACE["t0"] = time.perf_counter()
        _trace_encoder()
        trace("user input")
        self.media.update({item["id"]: item["path"] for item in media if item["kind"] != "document"})
        self.marks["heard"] = time.perf_counter()
        from .diagnostics import begin
        begin(self, self.marks)
        voice = source == "voice" and text != UNHEARD
        continued = voice and self._awaiting_voice_reply()
        self._last_voice = None
        if source != "replay":
            entry = self.say_line("user", self.store.config().get("user_name") or "You", text, recording=recording, media=media)
            if voice:
                self._last_voice = entry
        # Keep each recording and transcript separate. Give Deepy one complete
        # request even if it had already started preparing the previous part.
        if continued:
            text = self.last_user_text + "\n" + text
        self.last_user_text = text
        documents = [item for item in media if item["kind"] == "document"]
        if documents:
            from shared.deepy.documents import plugin_references
            text = "\n".join(filter(None, (text, plugin_references(documents))))
            media = [item for item in media if item["kind"] != "document"]
        images = [item["id"] for item in media if item["kind"] == "image"]
        note = self._input_note(text, source, images, continued, delivery, preferences)
        self._submit_input(text, media, voice, continued, note, thinking_grace_ms)

    def _input_note(self, text, source, images, continued, delivery, preferences, *, preview=False):
        photos = self.playback.photos
        note = reply_brief(self.run, preferences, self.avatars, self.video) + delivery + (photos.take_note(preview=True) if preview else photos.take_note())
        if continued:
            note += " The user continued speaking before hearing an answer. These lines form one request. Address all parts together, applying any corrections."
        if source == "replay":
            note += " Give a fresh take on this request where there is room for creativity. Keep the user's explicit instructions and facts."
        if self.mode == "group":
            group = r"all three" if len(self.avatars) == 3 else r"both of you|you both"
            if re.search(rf"\b(?:every\s*body|everyone|(?:all|each) of you|you all|{group})\b", text, re.I):
                cast = ", ".join(a["name"] for a in self.avatars)
                note += (f" Group requests include {cast}, except anyone the user excludes. "
                         "Give each addressed speaker a line." + (" Repeat any visual change in each action with new_look=true." if self.video else ""))
        if self.video and re.search(r"\b(?:can(?:not|['’]?t) see|(?:not|isn['’]?t|aren['’]?t|still barely) (?:visible|showing|wearing)|"
                     r"nothing (?:changed|happened)|still missing|no change)\b", text, re.I):
            note += (" If the live change failed, trust the user. Acknowledge it and retry with soulmancer_say only. For clothing, set outfit again, "
                     "include visible details at the collar and shoulders. Do not generate or fetch a substitute image. "
                     "Never claim the result is visible. You can check the current appearance with inspect_media.")
        if self.video and re.search(r"\b(?:background|scenery|setting|(?:go|travel|move|fly|take us|let's go) to)\b", text, re.I):
            note += " For a live location change, set soulmancer_say background to the scenery behind the faces."
            if self.mode == "group":
                note += " For individual places set background inside each line of the same call. Only put it outside lines for a shared place."
        if re.search(r"\b(?:videos?|clips?|movies?|films?)\b", text, re.I):
            note += (f" {CAST_VIDEO_GUIDANCE} {VIDEO_DURATION_GUIDANCE} Script brief exact dialogue or explicitly direct silence. "
                     "For dialogue use matching voice references if supported by the selected model.")
        elif re.search(r"\b(?:images?|pictures?|photos?|portraits?|selfies?|posters?)\b", text, re.I):
            note += (" For a separate picture featuring the cast, follow template discovery for edit_image, then use soulmancer_photos "
                     "and pass its image_refs to wangp_generate." + (" For live changes use soulmancer_say directly." if self.video else ""))
        elif re.search(r"\b(?:audio|recordings?|speech|voiceovers?|voice notes?)\b", text, re.I):
            note += " For a separate recording of a character, get their voice_refs with soulmancer_photos(voices_only=true)."
        if images and self.video:
            note += f' For a live interaction with {images}, use soulmancer_show with each image id, description and use, then soulmancer_say. A photo can supply the actual object or creature in the scene.'
        return note

    def _submit_input(self, text, media, voice, continued, note, thinking_grace_ms):
        # A held Deepy job can receive the same words on successive turns. Distinguish those real inputs so
        # soulmancer_listen is not mistaken for a tool repeating the same result within one answer.
        self.user_turn += 1
        message = {"user": text or None, "turn": self.user_turn, "note": note, **({"media": [{"id": item["id"], "kind": item["kind"], "name": item["name"]} for item in media]} if media else {})}
        self._silence = None  # (a silent user's request no longer due)
        self._rest_avatar()  # Deepy answers: the avatar gives the GPU back at its next read (its idle loop cut short)
        with self.playback.lock, self._job_lock:
            feedback = self.playback.take_feedback()
            if feedback:
                message.update(interrupted=True, playback=feedback)
                message["note"] += " " + INTERRUPTED
            job = self.job
            busy = job is not None and self._turn_running  # Deepy works on a turn
            working = busy and self._speech_done.is_set() and self._tool not in (None, "soulmancer_say", "soulmancer_show", "soulmancer_photos", "soulmancer_listen", "soulmancer_table")
            cancel = working and self.store.config()["while_working"] == "cancel"
            if busy and not cancel:
                # Check Deepy's actual tool state before waking a waiting listen
                # call, or we could stop the very reply to this message.
                if thinking_grace_ms is not None and self._speech_done.is_set() and not working and self.inbox.empty():
                    request = self._request([message]) + "\nThe user spoke while you were thinking. They did not hear the unfinished reply. Answer the full request above in character."
                    if job.steer_thinking(request, grace_seconds=thinking_grace_ms / 1000):
                        self._answered = self._listen_reminded = self._after_say = False
                        self._unread_reply = self._thought = True
                        self.status("thinking", "")
                        return
                if continued and self._queued_voice is not None:
                    # Deepy has not taken the first part yet. Preserve any playback report it carried.
                    if not feedback and self._queued_voice.get("playback"):
                        message["note"] += " " + INTERRUPTED
                    self._queued_voice.update(message)
                else:
                    self._queued_voice = message if voice else None
                    self.inbox.put(message)  # the lines cut off give it to Deepy, or a turn ending takes it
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
            message["note"] = "What you were making when the user spoke was cancelled. " + message["note"]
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

    def ears_turn(self):
        """The GPU for the transcriber, between two chunks of the avatar's video."""
        run = self.run
        return run.turn.hold() if run is not None and not run.ended.is_set() else self.turn.hold()

    def hear(self, path, started=None, client_started=None, preferences="", held=False, live=None, samples=0, thinking_grace_ms=None, pause_revision=None, playback=None):
        """Transcribe one manual or hands-free utterance between video chunks. After a recording the user held the button for (held) without
        a voice in it, the character says it cannot hear them; a sound that automatic listening took for speech gets no reply. live: the
        LiveWords that read this message while the user said it, all of its `samples` or up to where the connection was lost.
        Return a draft if Pause overtook the upload. A recording made on purpose while paused can still resume the session."""
        started = started or time.perf_counter()
        awaiting = not held and self._awaiting_voice_reply(playback)
        # A speculative live reading can turn out to be room noise. Leave
        # the avatar's current speaking or thinking status in place until then.
        announce = (held or live is None) and not awaiting and not self.paused and (pause_revision is None or pause_revision == self.pause_revision)
        if announce:
            self.status("hearing", "Transcribing")
        measured, read = self.store.config()["voice_delivery"], live.finish(samples) if live is not None else None
        if read is None:
            with self.ears_turn():
                read = self.service.ears.transcribe(path, include_audio=measured)
        text, sound = read
        if self.stopping.is_set():
            return ""
        # A little noise just after a question can transcribe as a hum. It
        # must not cancel the answer. A deliberate hold or an actual response
        # to a speaker can still be "mm-hmm", and "yes" and "no" always count.
        if awaiting:
            syllable = re.sub(r"[\s.,!?…‐‑–—-]", "", text.casefold())
            if len(syllable) > 1 and re.fullmatch(r"h?m+(?:h+m+)*", syllable):
                return {"text": "", "ignored": True}
            # A second automatic acknowledgement before the reply can be
            # background speech. Keep it separate from the pending request.
            if syllable == "yeah":
                return {"text": "", "unsent": text}
        delivery = self.delivery.observe(text, sound) if text and measured and sound is not None else ""
        # A quick Resume must not send a recording that Pause set aside.
        if pause_revision is not None and self.pause_revision != pause_revision:
            return {"text": "", "draft": text}
        if not text:
            if held:
                self.user_input(UNHEARD, source="voice", started=started, client_started=client_started, delivery=UNHEARD_NOTE)
            elif announce:
                self.status("listening", "")
            elif live is not None and live.no_voice:
                return {"text": "", "ignored": True}
            return ""
        if live is not None and not held and playback is None:
            live.confirm(samples)
        self.user_input(text, source="voice", started=started, recording=path, client_started=client_started,
                        playback=playback, delivery=delivery, preferences=preferences, thinking_grace_ms=thinking_grace_ms,
                        live=live)
        return text

    # ------------------------------------------------------------------------------------------------------------------------ Deepy's turns

    def _call_started(self, data):
        """An soulmancer_say call starts (its "running" event, emitted just before Deepy calls it): whether Deepy wrote it with the previous one."""
        if data.get("name") != "soulmancer_say" or str(data.get("label", "")).startswith("Preparing") or data.get("id") in self._call_ids:
            return
        self._call_ids.add(data.get("id"))
        with self._calls:  # (a remote agent thinks between its calls without saying so: none of its calls counts as written together)
            self._call_seq, self._call_batched, self._thought = self._call_seq + 1, not self.remote and not self._thought, False
            self._calls.notify_all()

    def _batched(self):
        """Whether this soulmancer_say call was written in one answer with the previous one (Deepy did not read its result): its "running" event
        is processed first (it comes before the call, after any "thinking" since the previous one)."""
        with self._calls:
            started = self._calls.wait_for(lambda: self._call_seq > self._call_used, timeout=1.0)
            self._call_used = self._call_seq
            return bool(started) and self._call_batched

    def say(self, lines, cancelled):
        """The "say" action returns when the lines are generated. Playback can continue while Deepy works (the user's next
        words start its next one), with the user's words if they spoke meanwhile. Returns the result Deepy reads."""
        if self.residency is not None:
            self.residency.speaking()
        if self.stopping.is_set():
            return {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}
        if self._batched() and self._unread_reply:  # written before Deepy read the user's words that an earlier call of the answer returned
            return {"status": "cancelled", "note": "Discard this entire call. It was queued before the interruption. Answer the user first."}
        # Deepy can repeat the identical timed tool call while the first one
        # is still playing. A new user request (including "again") always wins.
        motion = (self.user_turn, lines) if len(lines) == 1 and lines[0].get("animation") else None
        if motion and self._after_say and motion == self._last_animation and self.inbox.empty():
            return {"status": "said", "turn": self.user_turn, "note": "Already performed. Call soulmancer_listen now."}
        self._last_animation = None
        result = self._deliver(lines, cancelled)
        if result.get("status") == "said":
            self._last_animation = motion
        return result

    def _deliver(self, lines, cancelled):
        # A failed render is reported by the tool. A later listen must not
        # retry it as an unanswered request.
        self._answered = True
        numbers = []
        interrupted = self._speak_lines(lines, cancelled, line_numbers=numbers)
        message = self._take_message() if interrupted is None else None
        if interrupted is not None:
            result = interrupted
            # A microphone cut can precede its transcription. Only a tool that
            # returns this report to Deepy can consume it ahead of user_input.
            if result.get("interrupted") and "playback" not in result:
                report = self.playback.take_feedback()
                if report:
                    result["playback"] = report
        elif message is not None:  # the user spoke as the lines ended
            result = message
        else:
            self._after_say = True
            self.status("thinking", "")  # (listening once Deepy listens: it may first do what the lines announced)
            note = SAID if self.video else VOICE_SAID
            if self.video and lines and all(line.get("animation") and not str(line.get("speech") or "").strip() for line in lines):
                note = SILENT_ACTION_DONE
            result = {"status": "said", "turn": self.user_turn, "note": note}
        if numbers:
            result["line_numbers"] = numbers
        received = bool(result.get("user") or result.get("media"))
        self._unread_reply = received or bool(result.get("interrupted"))
        if self._unread_reply:
            # A playback cut invalidates later lines in the batch, but the
            # microphone may still be recording. Let listen wait for the words
            # instead of asking the character to answer the old question again.
            self._answered = not received
            self._listen_reminded = False
            self._rest_avatar()
        return result

    def listen(self):
        """The "listen" action (after lines said, Deepy has nothing more to do): waits for the user's words, in the same turn (a tool result:
        Deepy goes on at once, where a new turn would first prepare its request), or {"user": None} after a silence in a group."""
        if self.residency and self.residency.audio != self.service.voice.stays:
            # The first measured handoff or a profile change can supersede the warmup estimate.
            # Change the microphone policy here, outside both GPU holds and between spoken lines.
            self.service.voice.stays = self.residency.audio
            if self.residency.audio:
                self.service.ears.stay()
            else:
                self.service.ears.rest()
        job = self.job
        if (self.inbox.empty() and not self._answered and not self.stopping.is_set() and not self.paused
                and job is not None and not job.yield_requested.is_set()):
            # A single model response can contain both a plain-text answer
            # and soulmancer_listen. A turn-end event cannot arrive until we return.
            reply = job.current_reply(before_tool="soulmancer_listen")
            lines, shows = written_calls(reply)
            if not lines and not shows and reply:
                lines = self._prose_lines(reply)
            if lines:
                for line in lines:
                    line["speaker"] = line.get("speaker") or self._addressed()["name"]
                for show in shows:
                    show["speaker"] = show["speaker"] or lines[0]["speaker"]
                    self.plugin.soulmancer_show(**show)
                result = self._deliver(lines, lambda: False)
                if result.get("status") != "said":
                    return result
            elif not self._listen_reminded:
                self._listen_reminded = True
                return {"status": "reply_required", "turn": self.user_turn,
                        "note": "The user is still waiting. Call soulmancer_say with your answer now, then soulmancer_listen."}
            else:
                self.service.publish({"type": "error", "text": "Deepy returned to listening without an answer."})
        silence = SILENCE_SECONDS[self.mode]
        deadline = None if silence is None else time.monotonic() + silence
        self.status("listening", "")
        while True:
            if self.stopping.is_set():
                return STOPPED
            job = self.job
            if job is not None and job.yield_requested.is_set():
                # Another Deepy client needs its own session. The next Soulmancer request opens this conversation again.
                self._silence = None
                job.cancel()
                return STOPPED
            try:
                message = self._claim_message(self.inbox.get(timeout=0.2))
            except queue.Empty:
                if self.paused or self.playback.viewers:  # A rendered line can still be playing.
                    deadline = None if silence is None else time.monotonic() + silence
                    continue
                if self._go_on or (deadline is not None and time.monotonic() > max(deadline, self._typed_at + silence)):
                    self._go_on = False
                    self._answered = self._listen_reminded = self._after_say = False  # (typing starts the silence again)
                    return {"user": None, "note": f"The user said nothing for {int(silence)} seconds: let the characters talk to each other, briefly." + self.playback.photos.take_note()}
                continue
            if message is None:
                return STOPPED
            self._answered = self._listen_reminded = self._after_say = False
            self.status("thinking", "")
            self._unread_reply = True
            return message

    def _spoken_line(self, line):
        avatar = self.by_name.get(str(line.get("speaker", "")).strip().lower()) or self.avatars[0]
        if (self.performance or self.theater) and line.get("recorded"):
            return avatar, "", line["speech"] or "Recorded audio"
        text = " ".join(EMOJI.sub("", str(line.get("speech", ""))).split())
        return avatar, *voice_cues(text, emphasize=self.performance is None)

    def _planned_lines(self, lines, *, initial_looks=None, stage_lines=None):
        """The lines to speak: (avatar, voiced text with its emotion cues, text shown, direction, look, refresh). A show's direction lasts through its
        avatar's next line unless that line names images itself."""
        planned, shown_to, looks = [], set(), dict(self.looks if initial_looks is None else initial_looks)
        if not self.video:  # (the characters' saved looks stay as they are for their next conversation with video)
            lines = [{key: value for key, value in line.items() if key not in VISUAL_KEYS} for line in lines]
        for line in (lines if self.performance or self.theater else merge_lines(lines)):
            avatar, voiced, speech = self._spoken_line(line)
            parts = animation_segments(line, avatar["name"]) if self.video and not (self.performance or self.theater) else []
            if parts and avatar.get("framing") == "auto" and _needs_full_body(line):
                body = self.store._body_path(avatar)
                if body:
                    avatar = dict(avatar, framing="body", portrait=str(body))
            if parts and avatar.get("framing") == "body":
                avatar = dict(avatar, setup=_performance_setup(line["animation"]))
            if not speech and not parts:
                continue
            action = _direction(line.get("action"))
            if parts:
                action = f"{action} {parts[0][0]}".strip()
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
            # Only the legacy single direction can imply a wardrobe change. Choreography
            # may mention other clothes or mime trying them on without changing the look.
            outfit = " ".join(str(line.get("outfit") or ("" if parts else _outfit(action, change))).split()).rstrip(".")
            props = " ".join(str(line.get("props") or "").split()).rstrip(".")
            # A director can describe a temporary prop alongside the choreography.
            # Use it in this performance only, without displacing an existing prop
            # or bringing it back in the next listening pose.
            temporary = ""
            if parts and props and not change and props.lower() not in ("none", "original"):
                temporary, props = props, ""
            if props:
                if props.lower() in ("none", "original"):
                    look.pop("props", None)
                    if "images" in look:
                        look["images"] = [image for image in look["images"] if image[2] != "kept_prop"]
                else:
                    look["props"] = props
            restoring = (outfit.lower() == background.lower() == "original" and not (self.theater or self.performance or look.get("props"))
                         and all(image[2] in ("garment", "background") for image in look.get("images", ())))
            costume_change = outfit and outfit != look.get("outfit") and outfit.lower() != "original"
            scene_change = background and background != look.get("background") and background.lower() != "original"
            for key, value, use in (("outfit", outfit, "garment"), ("background", background, "background")):
                if not value:
                    continue
                if value.lower() == "original":
                    look.pop(key, None)
                    if not restoring:
                        action = f"{action} The original {key} returns.".strip()
                else:
                    look[key] = value
                if "images" in look:
                    look["images"] = [image for image in look["images"] if image[2] != use]
            looks[aid] = look
            new_look = bool(background or outfit or props or shown or change or _LOOK_CHANGE.search(action))
            # A change needs an explicit transition once. A repeated description
            # should only preserve the look, including on the next spoken line.
            appearance = dict(look)
            if scene_change:
                appearance.pop("background")
                subject = "<Subject1>" if avatar.get("framing") == "body" else "<Subject1>'s head and shoulders"
                action = (f"The old background dissolves completely into {background}. "
                          f"The new setting fills the frame behind {subject}. {action}").strip()
            if avatar.get("framing") in ("body", "close") and costume_change:
                action = f"The previous clothes transform completely. <Subject1> now wears {outfit}. {action}"
                appearance.pop("outfit")
            # The timed captions already put clothing and background in Static Description.
            # Repeating them in each movement competes with the physical direction.
            if parts:
                description = _appearance({"props": look.get("props")})
                if temporary and temporary != look.get("props"):
                    description = f"{description} {temporary}.".strip()
            else:
                description = _appearance(appearance)
            action = f"{action or SPEAKING} {description}".strip()
            if _staged_video(self):
                action = f"{self.theater.solo} {action}"
            elif avatar.get("framing") not in ("body", "close") and ((outfit and look.get("outfit")) or (shown and any(image[2] == "garment" for image in look.get("images", ())))):
                from models.vidu_s3.captions import frame_avatar_outfit
                action = frame_avatar_outfit(action)
            if parts:
                # Only the first phase introduces a new look. Subsequent phases inherit the result.
                rest = [(f"{text} {description}".strip(), seconds) for text, seconds in parts[1:]]
                continuation = f"{SPEAKING} {_appearance(look)}".strip() if speech else ""
                action = _Animation(((action, parts[0][1]), *rest), continuation)
                speech = speech or "[Silent action]"
                new_look = True  # settle into a fresh listening pose in the final framing
            planned.append(_SpeechLine(avatar, voiced, speech, action, look, new_look))
            if stage_lines is not None:
                # Keep staging aligned with spoken lines even if a cue-only row was skipped.
                stage_lines.append(line)
        return planned

    def _line_refs(self, run, look):
        # A text change supersedes the reference for that attribute only. A
        # background change must leave a shirt (or any unrelated prop) in place.
        active = self.refs.get(run.avatar["id"], ())
        return tuple(ref for ref in active if ref not in run.reference_files
                     or run.reference_files[ref][2] not in ("garment", "background", "kept_prop")
                     or list(run.reference_files[ref]) in look.get("images", ()))

    def _encode_directions(self, lines, marks=None):
        """The lines' directions encoded in one pass before the first line (the text encoder streamed once), as the captions the model builds
        from them with the references each line's run will have (a run started for a line has none, a run kept keeps its own): the chunk that
        takes each direction finds it in the text encoder's cache instead of encoding it while the voice waits for the GPU."""
        from models.vidu_s3.captions import build_avatar_caption
        face = self.service.face
        captions, optional = [], []
        listening, poses = set(), {}
        deferred = None
        staged = _staged_video(self)
        animate = not staged and self.store.config()["idle_animation"]
        for index, (avatar, _, _, action, look, changed) in enumerate(lines):
            aid = avatar["id"]
            run = self.runs.get(aid)
            active = run is not None and not run.ended.is_set()
            refs = self._line_refs(run, look) if active else ()
            directions = list(_directions(action))
            if isinstance(action, _Animation) and not action.silent:
                directions.extend(_directions(action._replace(continuation="")))
            for part, seconds, motion in directions:
                if refs:
                    captions.append(run._caption(part, refs, seconds, look=look, motion=motion, avatar=avatar))
                else:
                    captions.append(build_avatar_caption(part, seconds=seconds, continuing=True, motion=motion,
                                                         **_continuity(avatar, look)))
            if not active:
                continue
            if staged:
                if aid not in listening and len(listening) < MAX_GROUP:
                    listening.add(aid)
                    captions.append(run._caption(LISTENING_STILL, refs, DIRECTION_SECONDS, listening=True, look=look))
                continue
            # Mirror prepare_idle without changing the live pose. Only the first
            # silent read can tell whether there's time for an optional loop.
            switching = _switching_view(run, avatar)
            required = animate and (changed or switching or deferred == aid or (aid not in poses and run.refresh_loop))
            continuing = _continues_performance(lines, index)
            deferred = aid if required and continuing else None
            required = required and not continuing
            if not required:
                captions.append(run._caption(LISTENING, refs, DIRECTION_SECONDS, listening=True, look=look, avatar=avatar))
            if required or (animate and index == len(lines) - 1):
                pose = 0 if switching else poses.get(aid, run.idle_pose)
                target = captions if required else optional
                target.extend(text for text, _ in run._idle_captions(refs, look, pose, avatar=avatar))
                poses[aid] = (pose + 1) % len(LISTENING_POSES)
        with self.turn.hold():  # between the runs' chunks
            if marks is not None:
                marks["prepared_gpu"] = time.perf_counter()
            if face.model is not None and face.model.text_encoder is not None:
                # Windows buffered reads can transfer several GiB from RAM with no disk I/O.
                # Keep the two counters separate. Other processes can contribute to the second.
                before = None
                if marks is not None and (os.name == "nt" or marks.get("diagnostic")):
                    import psutil
                    from shared.diagnostics import probes
                    try:
                        before = probes.io_counters()
                    except (OSError, AttributeError, NotImplementedError, psutil.Error):
                        pass
                cache = face.model.text_encoder_cache
                captions = [caption for caption in dict.fromkeys(captions) if caption not in cache]
                if captions:
                    # Never wake the encoder just to speculate about a pose.
                    extra = self._stage_captions() if staged else optional
                    captions.extend(caption for caption in extra if caption not in cache)
                    face.encode_directions(captions)
                if before is not None:
                    try:
                        marks["direction_io"] = probes.io_delta(before)
                    except (OSError, AttributeError, NotImplementedError, psutil.Error):
                        pass
            if marks is not None:
                marks["prepared_encoding"] = time.perf_counter()

    def _interrupted(self):
        """The user spoke since the lines started, or since Deepy wrote them (their words wait in the inbox)."""
        return self._interrupt.is_set() or not self.inbox.empty()

    def _speak_lines(self, lines, cancelled=lambda: False, recording=None, line_numbers=None):
        marks = self.marks
        candidate, self._voice_candidate = self._voice_candidate, None
        draft = candidate.audio if candidate is not None and not candidate.cancelled.is_set() else None
        if "said" not in marks:
            self.mark_script(marks, self.job)
        with self._warming:  # (the cast warming up at launch)
            pass
        takes = lines if self.performance or (self.theater and lines and "recorded" in lines[0]) else None
        sources = []
        lines = self._planned_lines(lines, stage_lines=sources)
        stage_lines = sources if self.theater else None
        with self.playback.lock:
            if not self.theater:
                self._interrupt.clear()
            self._speech_done.clear()
            if self.playback.feedback or self._interrupted():  # interrupted before this batch was queued
                self._speech_done.set()
                return {"status": "cancelled", **self._cut_off([], 0)}
            numbers = self.playback.reserve(len(lines))
            if line_numbers is not None:
                line_numbers.extend(numbers)
        preparing = "synthesis" not in marks
        if preparing:
            marks["prepared_planning"] = time.perf_counter()
        self.gpu.hold("speech")  # a generation running pauses at its next step: the voice and the avatar work in turns until the lines end
        try:
            if self.video:
                self._encode_directions(lines, marks if preparing else None)
            index = -1
            while index + 1 < len(lines):
                index += 1
                avatar, voiced, speech, action, look, new_look = lines[index]
                self._wait_resumed()
                if self.stopping.is_set():
                    return {"status": "stopped", "note": "The session is over: end your turn without calling any tool."}
                if self._interrupted():  # before a line starts (the next character's warmup included): it and the next ones are not said
                    return self._cut_off(lines, index)
                if stage_lines:
                    # Deepy can write several chapters in one call. Its first line
                    # owns that work. Later lines time only their own preparation.
                    if index or "synthesis" in marks:
                        now = time.perf_counter()
                        self.marks = marks = {"input": now, "said": now}
                    marks["line_number"] = numbers[index]
                    marks["following_lines"] = stage_lines[index].get("following_lines", 0)
                    marks["continuation"] = "heard" not in marks
                original = (self.video and not (self.theater or self.performance) and not any(look.values())
                            and all(str(sources[index].get(key, "")).strip().lower() == "original" for key in ("outfit", "background")))
                if _switching_view(self.runs.get(avatar["id"]), avatar):
                    # Connecting a new stream discards the old player's queued frames and audio.
                    while self.playback.viewers and not self._interrupted() and not self.stopping.is_set() and not cancelled():
                        time.sleep(.025)
                    if self._interrupted() or self.stopping.is_set() or cancelled():
                        return self._cut_off(lines, index)
                run = self._start_run(avatar, original=True) if original else self._start_run(avatar)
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
                if "synthesis" not in marks:
                    marks["prepared_speaker"] = time.perf_counter()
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
                        if not self.theater or self.theater.preview is None:
                            self.store.save_looks(self.conversation_id, self.looks)
                    self._instruct(run, action)
                    animation = action if isinstance(action, _Animation) else None
                    stage_line = stage_lines[index] if stage_lines else None
                    entry = self.say_line("avatar", avatar["name"], speech, avatar["id"], take=takes[index] if takes else None,
                                          line_number=numbers[index], story_change=stage_line and stage_line.get("story_change"),
                                          visible=stage_line and stage_line.get("visible"), animation=animation)
                    run.begin_line(entry, marks)
                    on_reading = self.playback.register(run, entry, self.speech_rates.get(run.voice_key, SPEECH_RATE))
                self.status("speaking", avatar["name"])
                # A fresh token on every line, including a retry of an interrupted sentence.
                token = object()
                video = None

                def sink(audio, run=run):
                    nonlocal video
                    marks.setdefault("voiced", time.perf_counter())
                    if video is not None:
                        run.feed.push(audio, line=token, prepared=video)
                        video = None
                    else:
                        run.feed.push(audio, line=token)
                turn = run.turn
                if "synthesis" not in marks:
                    marks["timed_line"] = entry["id"]
                    marks["synthesis"] = time.perf_counter()
                trace(f"voice start ({len(speech)} chars)")
                run.drained.clear()
                run.feed.begin_speech()
                try:
                    if animation and animation.silent:
                        seconds = 0
                    elif index == 0 and recording is None and draft is not None and draft.matches(avatar, voiced):
                        video, draft.video = draft.video, None
                        seconds = draft.play(self.service.voice, run, sink, on_reading,
                                             lambda: run.closing or self._interrupted() or self.stopping.is_set() or cancelled())
                    elif recording is None:
                        following = lines[index + 1].action if index + 1 < len(lines) else None
                        rest_voice = following is None or (isinstance(following, _Animation) and following.silent)
                        seconds = self.service.voice.speak(voiced, avatar.get("voice"), sink, turn=turn, sample=avatar.get("voice_sample") if avatar.get("voice") == "sample" else None,
                                                           cancelled=lambda: run.closing or self._interrupted() or self.stopping.is_set() or cancelled(),
                                                           ahead=lambda run=run: run.feed.pending_seconds if run.feed.joint_reads else None,
                                                           rest=rest_voice, on_reading=on_reading,
                                                           on_seed=lambda seed: setattr(run, "voice_seed", seed))
                    else:
                        run.line_duration = seconds = len(recording) / AVATAR_RATE
                        sink(recording)
                    trace("voice end")
                    if animation:
                        entry["speech_seconds"] = seconds
                        # Only real samples advance Vidu. Keep the line open and the same token until the
                        # movement ends. These silent samples are part of playback and the saved clip.
                        tail = round((animation.seconds - seconds) * AVATAR_RATE)
                        if tail > 0 and not (run.closing or self._interrupted() or self.stopping.is_set() or cancelled()):
                            run.line_duration = animation.seconds
                            marks.setdefault("voiced", time.perf_counter())
                            run.feed.push(np.zeros(tail, dtype=np.float32), line=token, new_cue=not animation.silent)
                            seconds = animation.seconds
                    run.finish_speech(seconds)
                    with self.playback.lock:
                        if not self.playback.cancelled(entry["id"]):
                            self.line_seconds[entry["id"]] = round(seconds, 3)
                            if not seconds:
                                self.playback.silent(entry["id"])
                            self.service.publish({"type": "line_audio", "id": entry["id"], "avatar": avatar["id"], "seconds": self.line_seconds[entry["id"]],
                                                  **({"speech_seconds": entry["speech_seconds"]} if animation else {})})
                    run.prepare_idle(index + 1 == len(lines), self.refs.get(avatar["id"], ()),
                                     continuing=_continues_performance(lines, index))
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
            if self.run is not None and not self.stopping.is_set() and not self.run.idle_sent and self.run.pending_idle is None:
                self._instruct(self.run, LISTENING)
            self.gpu.free("speech")
        return None

    def _cut_off(self, lines, start, run=None):
        """A browser cursor can be several speakers behind the line being generated."""
        with self.playback.lock:
            result = {"interrupted": True, **(self._take_message() or {"user": None})}
            reported = "playback" in result
            if not reported and not self.playback.feedback:
                # No browser cursor. The model's read is only an upper bound on playback.
                end = self.playback.last_number
                report = {"discard_through": end, "estimated": True}
                if start < len(lines):
                    report["discard_from"] = end - len(lines) + start + 1
                if run is not None and run.line is not None and not self.playback.cancelled(run.line["id"]):
                    entry = run.line
                    if run.spoken:
                        report.update(self.playback.partial(entry, run.spoken))
                    else:
                        report["discard_from"] = entry["line_number"]
                    heard = report.get("heard", "")
                    if heard != entry["text"]:
                        self.cut_line(entry, heard)
                result["playback"] = report
        if not result.get("user") and not result.get("media"):
            result["note"] = PLAYBACK_CUT + " The user's words are still pending. Call soulmancer_listen now and wait for them before speaking again."
        elif not reported:
            result["note"] = ((result.get("note") or "") + " " + INTERRUPTED).strip()
        return result

    def cut_line(self, entry, said):
        """A line the user cut off: its entry in the conversation keeps what was said ("…" after it), or goes when nothing was."""
        if said:
            entry["text"] = said.rstrip("…") + "…"
            entry.setdefault("heard", said.rstrip("…"))
            fields = {"text": entry["text"], "heard": entry["heard"]}
            if entry.pop("story_change", None):
                fields["story_change"] = ""
            self.store.update_entry(self.conversation_id, "transcript.jsonl", entry["id"], fields)
            self.service.publish({"type": "transcript", **entry})
        else:
            self.transcript = collections.deque((item for item in self.transcript if item.get("id") != entry["id"]), maxlen=self.transcript.maxlen)
            self.store.update_entry(self.conversation_id, "transcript.jsonl", entry["id"], None)
            self.service.publish({"type": "transcript_removed", "id": entry["id"]})
        self.checkpoints.cut(entry, bool(said), self.transcript)

    def _play_written(self, lines):
        """Lines Deepy's turn ended with outside a say call: played, then the next input starts a new request (user_input)."""
        for line in lines:
            line["speaker"] = line.get("speaker") or self._addressed()["name"]
        try:
            if self._speak_lines(lines) is None and not self.stopping.is_set():
                self.status("listening", "")
        except Exception as error:
            tqdm.write("[Soulmancer] Deepy's written reply could not be spoken:\n" + traceback.format_exc())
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
        said = re.split(r"soulmancer_?say", text, flags=re.IGNORECASE)
        quoted = re.findall(r'["\u201c]([^"\u201d]{2,})["\u201d]', said[-1]) if len(said) > 1 else []
        if quoted:  # the words written after an soulmancer_say label, in quotes
            text = " ".join(quoted)
        else:  # code blocks, JSON and tool labels are not spoken
            text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
            text = re.sub(r"^\W*soulmancer_?\w+\W*$", " ", text, flags=re.IGNORECASE | re.MULTILINE)
            text = re.sub(r"\{[^{}]*\}", " ", text)
        speech = spoken_fallback(text)
        return [{"speaker": self._addressed()["name"], "speech": speech, "action": ""}] if speech else []

    def _instruct(self, run, text, refs=None):
        run.instruct(text, self.refs.get(run.avatar["id"], ()) if refs is None else refs)

    def _claim_message(self, message):
        # The producer may only extend a voice message until a consumer takes it.
        with self._job_lock:
            if self._queued_voice is message:
                self._queued_voice = None
        return message

    def _take_message(self):
        try:
            return self._claim_message(self.inbox.get_nowait())
        except queue.Empty:
            return None

    def show(self, speaker, images, action):
        """The "show" action: the speaker's avatar takes these images ([(path, description, use)]) as references from its next chunk."""
        avatar = self.by_name.get(str(speaker or "").strip().lower()) or self._addressed()
        with self._warming:  # (the cast warming up at launch)
            pass
        if avatar.get("framing") == "auto":
            # The next say call decides the shot. Attaching an image must not
            # interrupt a wide performance or open an unnecessary close-up.
            active = self.runs.get(avatar["id"])
            if active is not None:
                avatar = active.avatar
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
            saved = dict(self.looks.get(avatar["id"], {}))
            saved.pop("images", None)
            if saved:
                self.looks[avatar["id"]] = saved
            else:
                self.looks.pop(avatar["id"], None)
            self.store.save_looks(self.conversation_id, self.looks)
            return {"status": "done", "references": 0, "note": "The scene direction is ready without image references. Continue with soulmancer_say."}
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
