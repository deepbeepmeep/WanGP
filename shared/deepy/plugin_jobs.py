# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Deepy requests started by plugins.

A job borrows Deepy's conversation while recording in its own workspace.
The user can browse any gallery throughout the job.
"""
from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Iterator
from zoneinfo import ZoneInfo

from shared.api import ProgressUpdate, SessionEvent, WanGPSession, extract_status_phase_label
from shared.deepy import chat, context_checkpoints, media_registry, session_store
from shared.deepy.config import LocalEngine, engine_config, engine_key, engine_scope
from shared.deepy.filesystem import build_file_access_policy
from shared.deepy.gallery import Gallery
from shared.remote_llm.config import is_remote_engine
from shared.utils.gallery_media import gallery_media_ids
from shared.utils.gallery_sources import GALLERY_SOURCES, MESH_IMPORT_EXTENSIONS, source_for_kind
from shared.utils.media_imports import persist_gallery_import
from shared.utils.media_settings import peek_settings
from shared.utils.mesh_outputs import import_mesh_file
from shared.utils.workspace_storage import STORAGE_KEY, background_gallery, background_workspace, recording_gallery
from shared.utils.workspaces import load_gallery
from shared.utils.plugins import get_workspace_providers

WORKSPACE_MODES = ("isolated", "temporary", "current")
MEDIA_MODES = ("copy", "link")
TERMINAL_EVENTS = ("done", "cancelled", "error")
LIVE_INTERVAL = 1 / 3  # seconds between the updates of a thought being written or of the speed
_MEDIA_ID_RE = re.compile(r"^(?:" + "|".join(re.escape(source.media_ids) for source in GALLERY_SOURCES) + r"):[0-9a-f]{12}$")
_service = None
_open_scratch: set[Path] = set()


def _request_yield(active):
    event = getattr(active, "yield_requested", None)
    if event is not None:
        event.set()


def attach_service(service) -> None:
    """The web UI's Deepy service, which plugin jobs drive."""
    global _service
    _service = service


def detach_service(service) -> None:
    global _service
    if _service is service:
        _service = None


@contextlib.contextmanager
def deleting_workspace(folder):
    """Wrap an app's own last-session deletion. Remove only its gallery entry, and only on success."""
    service = _service
    if service is None or service.workspaces is None:
        yield
        return
    folder = Path(folder).expanduser().resolve()
    with service._mutation_lock:
        store = service.workspaces
        key = next((key for key, record in store.records.items() if record.get('workspace_provider') and store.media_dir(key) == folder), None)
        if key is not None:
            service._workspace_provider(store.records[key])
            service.require_workspace_deletable(key)
            if service.workspace_id == key:
                service.save_workspace()
        yield
        if key is not None:
            service._remove_linked_workspace(key)


def read_chat_updates(directory: str | os.PathLike, after: int = 0, *, download_roots=()) -> dict[str, Any]:
    """Open a plugin window on the current turn even when its journal has not caught up."""
    service = _service
    directory = Path(directory).expanduser().resolve()
    if service is not None:
        with service._mutation_lock:
            job = service._plugin_job
            if job is not None and job.session_dir == directory and service._session.plugin_agent_id:
                # Only a read from disk can advance the journal cursor. The next read after
                # the job ends will pick up every card saved since the last disk read.
                snapshot = json.loads(chat.build_sync_event(service._session, snapshot=True))
                return {"next": after, "restart": False, "events": [snapshot["event"]]}
    updates = session_store.read_ui_updates(directory, after)
    if download_roots and updates["events"]:
        from shared.utils.downloads import restore_file_downloads
        restore_file_downloads(json.dumps(updates["events"]), download_roots)
    return updates


class JobCancelled(Exception):
    pass


@dataclass(frozen=True)
class DeepyResult:
    status: str                                 # "done", "cancelled" or "error"
    text: str = ""                              # Deepy's reply to the request
    outputs: tuple[dict[str, Any], ...] = ()    # media Deepy wrote: id, path, kind, name
    session_dir: str | None = None
    error: str | None = None
    reply: str = ""                             # its last message alone: text holds all it said during the job

    @property
    def cancelled(self) -> bool:
        return self.status == "cancelled"


def _progress_update(event) -> ProgressUpdate:
    current_step = total_steps = unit = None
    status = event["description"]
    if event["type"] == "progress":
        head, data = event["data"][0], event["data"]
        if isinstance(head, tuple):
            current_step, total_steps = int(head[0]), int(head[1])
        status = str(data[1]) if len(data) > 1 else status
        unit = str(data[3]) if len(data) > 3 else None
    phase = WanGPSession._normalize_phase(status)
    return ProgressUpdate(phase=phase, status=status, progress=WanGPSession._estimate_progress(phase, current_step, total_steps), current_step=current_step, total_steps=total_steps, raw_phase=extract_status_phase_label(status) or None, unit=unit)


def _generation_task(arguments):
    """Report the template family without forwarding prompts or file paths to activity listeners."""
    settings = arguments or {}
    for key in ("arguments", "source", "settings"):
        if isinstance(settings, dict):
            settings = settings.get(key, settings)
        if isinstance(settings, list):
            settings = settings[0] if settings else {}
    if isinstance(settings, dict):
        return str(settings.get("template") or "").partition("/")[0]
    return ""


def _required_models(models: Iterable[str]) -> frozenset[str]:
    if isinstance(models, str):
        raise TypeError("Pass required_models as a collection of model IDs.")
    ids = set()
    for model in models:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Each required_models entry must be a non-empty model ID.")
        ids.add(model.strip())
    return frozenset(ids)


class DeepyJob:
    """A plugin's Deepy request. Iterate events(), read result(), then close() it (or use it as a context manager)."""

    def __init__(self, service, owner, prompt, paths, *, media_mode, session_dir, workspace, title, instructions="", assistant=None, thinking=True, beside_generation=False, shared_memory=False, hold=False,
                 engine=None, yield_on_request=False, reference_titles=None, text_only=False, deferred_tools=None, turn_state=None, workspace_icon=None, chat_events=False, on_activity=None, chat_name=None,
                 checkpoint=False, checkpoint_interval=context_checkpoints.DEFAULT_INTERVAL, rewind=None, on_prompt_checkpoint=None, tool_overrides=None,
                 local_time=False, at_once=False, publisher=None, permissions=None, documents=None, plugin_id="", generation_skill=False, plugin_toolboxes=True, required_models=()):
        self.owner, self.prompt, self.media_mode, self.workspace, self.title, self.hold = owner, prompt, media_mode, workspace, title, hold
        self.plugin_id = plugin_id
        self.required_models = _required_models(required_models)
        self.generation_skill, self.plugin_toolboxes = generation_skill, plugin_toolboxes
        self.workspace_icon = workspace_icon
        self.chat_name = str(chat_name or "").strip() or owner
        self.instructions = instructions
        self.text_only = text_only
        self.deferred_tools, self.tool_overrides = deferred_tools, tool_overrides
        self.turn_state = turn_state
        self.at_once, self.acquired = at_once, False
        self.local_time, self.publisher, self.permissions, self.documents = local_time, publisher, permissions, documents
        self.holds_queue = False
        self.failure = ""  # why the last turn crashed; its reply then only tells the user so
        self.engine = engine
        self._checkpoint_on_finish, self._checkpoint_interval = checkpoint, checkpoint_interval
        self._initial_rewind, self.final_checkpoint = rewind, None
        self._on_prompt_checkpoint = on_prompt_checkpoint
        self._scan_lock = threading.RLock()
        self._rewound_start = None
        self.yield_requested = threading.Event() if yield_on_request else None
        self.assistant, self.thinking, self.beside_generation, self.shared_memory = assistant, thinking, beside_generation, shared_memory
        self.session_dir = session_dir
        self._service, self._paths = service, paths
        self._reference_titles = reference_titles or {}
        root = session_store.sessions_root() / ".plugin-jobs"
        _sweep_scratch(root)
        # Private folder for an ephemeral session (and its temporary workspace) and for a parked unsaved conversation.
        self._scratch = root / uuid.uuid4().hex
        _open_scratch.add(self._scratch)
        self._session_folder = session_dir or self._scratch / "session"
        self._submission_id = "plugin-" + uuid.uuid4().hex
        self._events = queue.Queue()
        self._timings = deque(maxlen=128)
        self._stages = deque(maxlen=256)
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._result = None
        self._phase = "waiting"
        self._text, self._reply, self._tools, self._status, self._outputs = "", "", {}, None, {}
        self._thoughts, self._thought_due, self._stats, self._stats_due = {}, 0.0, None, 0.0
        self._known, self._steers = set(), 0
        self._turn_steers, self._replies, self._turn_replies = -1, 0, 0  # (hold) the steering messages a reported turn end covered; replies seen in all, at that end
        self.on_activity = on_activity
        self.chat_events = chat_events  # subscribe before the first turn can start
        self._thread = threading.Thread(target=self._run, name=f"Deepy job ({owner})", daemon=True)
        self._thread.start()

    def update_reference(self, path, title):
        """Add or refresh a named file in this job's own gallery without changing the selection.
        Late playback updates must never attach to another job or to the user's restored gallery."""
        service = self._service
        with service._mutation_lock:
            if service._plugin_job is not self or self._cancel.is_set():
                return None
            title = str(title or "").strip()
            if not title:
                raise ValueError("A reference needs a title.")
            folder = service.workspaces.media_dir(service.deepy_workspace_id())
            if folder is not None and not Path(path).resolve().is_relative_to(Path(folder).resolve()):
                raise ValueError("A reference must already be in the job's dedicated workspace.")
            entry = service._plugin_media_entry(path, title)
            service._save_plugin_gallery()
            return entry

    def current_reply(self, *, before_tool: str = "") -> str:
        """Finalized public reply at the end of this job's current assistant message.
        A tool can read the reply immediately preceding its own call synchronously.
        Do not reach back across another action, thought or user message."""
        service = self._service
        session = service._session
        with session.turn_lock:
            if service._plugin_job is not self or self._cancel.is_set() or not session.chat_transcript:
                return ""
            message = session.chat_transcript[-1]
            if message.get("role") != "assistant":
                return ""
            blocks = message.get("blocks") or ()
            if before_tool:
                tool = blocks[-1] if blocks else {}
                if (tool.get("type") != "tool" or tool.get("name") != before_tool or
                        tool.get("status") != "running" or tool.get("request_pending")):
                    return ""
            index = 2 if before_tool else 1
            reply = blocks[-index] if len(blocks) >= index else {}
            if reply.get("type") == "markdown" and not reply.get("streaming"):
                return str(reply.get("text") or "")
            return ""

    def inference_timings(self):
        """Recent completed local calls as (phase, start, end, tokens), using the process performance clock."""
        return tuple(self._timings)

    def stage_timings(self):
        """Bounded (label, start, end) spans in the inference clock. Stages can enclose other stages and inference."""
        return tuple(self._stages)

    def events(self, timeout: float | None = None) -> Iterator[SessionEvent]:
        """Events until the job ends: queued, started, status, text, thought, stats, tool, progress, output, chat when `chat_events` is set,
        turn (a held job: Deepy ended a turn, {"reply": its last plain-text message or ""}), then done, cancelled or error."""
        while True:
            event = self._events.get(timeout=timeout)
            yield event
            if event.kind in TERMINAL_EVENTS:
                return

    def result(self, timeout: float | None = None) -> DeepyResult:
        if not self._done.wait(timeout):
            raise TimeoutError("The Deepy job is still running.")
        return self._result

    def done(self) -> bool:
        return self._done.is_set()

    def _checkpoint_identity(self, session):
        with engine_scope(self.engine):
            key = engine_key(engine_config(self._service._deps.get_server_config()))
        return self.owner, self._session_folder, session.storage_session_id, key

    @contextlib.contextmanager
    def _turn_boundary(self):
        service = self._service
        with self._scan_lock, service._mutation_lock, service._session.turn_lock:
            session = service._session
            if (not self.hold or service._plugin_job is not self or self._phase != "started" or self._cancel.is_set()
                    or self._turn_steers != self._steers or session.current_turn is not None
                    or session.worker_active or session.queued_job_count or service._threads):
                raise RuntimeError("Wait for a held Deepy job's turn event before checkpointing or rewinding.")
            yield session

    def checkpoint(self) -> context_checkpoints.ContextCheckpoint:
        """Mark this completed turn. Only requested marks can retain recurrent state."""
        with self._turn_boundary() as session:
            return self._capture_checkpoint(session)

    def _capture_checkpoint(self, session, *, open_reply=False):
        identity = self._checkpoint_identity(session)
        remote = is_remote_engine(identity[-1][0])
        if open_reply and not remote and (not session.rendered_token_ids or session.rendered_messages_len != len(session.messages)):
            return None
        return context_checkpoints.capture(session, identity, self._checkpoint_interval, open_reply=open_reply, remote=remote)

    def _mark_prompt(self, session):
        # The inference worker just committed a complete input, including
        # every result from the preceding tool batch. Reuse its usual snapshot.
        if (self._cancel.is_set() or session.pending_action_replay is not None or not session.messages
                or session.messages[-1].get("role") not in ("user", "tool")):
            return
        mark = self._capture_checkpoint(session, open_reply=True)
        if mark is None:
            return
        if not self.hold:
            session.plugin_prompt_checkpoint = None
        try:
            self._on_prompt_checkpoint(mark)
        except Exception:
            traceback.print_exc()

    def rewind(self, handle: context_checkpoints.ContextCheckpoint) -> None:
        """Return to a completed turn. The next steer() resumes at this exact boundary."""
        with self._turn_boundary() as session:
            context_checkpoints.rewind(session, self._checkpoint_identity(session), handle)
            self._rewound_start = len(session.chat_transcript)
            self._text = self._reply = ""
            self._thoughts.clear()
            self._tools.clear()
            self._turn_replies = self._replies
            session_store.schedule_autosave(session)
            self._service.publish("chat", chat.build_sync_event(session))

    def steer(self, text: str) -> None:
        """Send Deepy a message while it works on this job; it applies it at its next step, as a message typed in the Deepy chat does. In a
        held job whose turn ended, the message starts Deepy's next turn."""
        if self._phase != "started" or self._done.is_set():
            raise RuntimeError("This Deepy job is not running: send the message with a new run() on the same session_dir.")
        number = self._steers + 1
        self._service.submit(str(text), f"{self._submission_id}-steer-{number}", steering=True, author=self.owner, plugin_job=self)
        self._steers = number  # (once its request runs: a held job never reports the end of a turn not started yet)

    def steer_thinking(self, text: str, *, grace_seconds: float = 0) -> bool:
        """Replace a held job's in-progress response. False leaves the message with the caller, e.g. for
        a listening tool. The current thought gets at most grace_seconds before the interruption."""
        service = self._service
        with service._mutation_lock:
            if (not self.hold or service._plugin_job is not self or self._phase != "started" or self._cancel.is_set()
                    or (self.yield_requested is not None and self.yield_requested.is_set()) or not text.strip()):
                return False
            number = self._steers + 1
            if not service._deps.controller.steer_thinking(service._state, service._session, text, f"{self._submission_id}-steer-{number}", self.owner, grace_seconds):
                return False
            self._steers = number
            return True

    def cancel(self) -> None:
        """Stop waiting for Deepy, or interrupt the request once it runs."""
        self._cancel.set()
        with self._service._condition:
            self._service._condition.notify_all()

    def close(self) -> None:
        """End the job (cancelling it if needed) and delete its private files, temporary workspace included."""
        if not self._done.is_set():
            self.cancel()
            self._done.wait()
        shutil.rmtree(self._scratch, ignore_errors=True)
        _open_scratch.discard(self._scratch)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _emit(self, kind, data=None):
        event = SessionEvent(kind, data)
        if kind == "chat" and callable(self.chat_events):
            try:
                self.chat_events(data)
            except Exception:
                traceback.print_exc()
            return
        if self.on_activity and kind in ("queued", "started", "status", "stats", "progress", "tool", "turn", *TERMINAL_EVENTS):
            try:
                self.on_activity(event)
            except Exception:
                traceback.print_exc()
        self._events.put(event)

    def _finish(self, status, error=None):
        self._initial_rewind = None
        self._result = DeepyResult(status, self._text, tuple(self._outputs.values()), None if self.session_dir is None else str(self.session_dir), error, self._reply)
        self._done.set()
        self._emit(status, self._result)

    def _run(self):
        try:
            interrupted = self._service._plugin_run(self)
        except JobCancelled:
            self._finish("cancelled")
        except Exception as error:
            traceback.print_exc()
            self._finish("error", str(error))
        else:
            self._finish("cancelled" if interrupted else "done")

    def _follow(self, media):
        """Submit the request, translate what Deepy does into events, and return whether it was interrupted."""
        service = self._service
        session = service._session
        with service._condition:
            cursor, instance = service._revision, service._instance_id
            service._request_states[self._submission_id] = {"phase": "submitted"}
        with session.turn_lock:
            known = self._known = {record["path_key"] for record in session.media_registry if record.get("path_key")}
        service.submit(self.prompt, self._submission_id, media=media, author=self.owner, plugin_job=self)
        stopping = False
        try:
            while True:
                if service._closing:
                    raise RuntimeError("WanGP is shutting down.")
                for event in service.events_after(cursor, timeout=1, instance=instance):
                    cursor = event["id"]
                    if event["type"] == "snapshot":
                        instance = event["data"]["instance"]
                        if self.chat_events:
                            self._emit("chat", event["data"]["chat"])
                    elif event["type"] == "progress" and event["data"] is not None and self._phase == "started":
                        self._emit("progress", _progress_update(event["data"]))
                    elif event["type"] == "chat" and self.chat_events and event["data"] is not None:
                        # The cursor already belongs to this job. Its opening messages can
                        # arrive before the engine reports that the first turn started.
                        self._emit("chat", event["data"])
                with service._condition:
                    state = service._request_states[self._submission_id]
                    # Deepy answers some requests without running them (unavailable, resetting): nothing will start.
                    if state["phase"] == "submitted" and service._plugin_idle(self):
                        raise RuntimeError("Deepy did not run the request; its reply is in the Deepy chat.")
                if state["phase"] == "started":
                    self._phase = "started"
                self._scan(session, known)
                if state["phase"] == "cancelled":
                    return True
                if state["phase"] == "finished" and (not (self._steers or self.hold) or service._plugin_idle(self)):
                    if self.hold and not self._cancel.is_set():  # a held job reports the turn's end and waits for steer() or cancel()
                        # A short turn can finish between polls. Its first turn event must already accept steer().
                        self._phase = "started"
                        if self._turn_steers != self._steers:
                            self._scan(session, known, final=True)
                            self._turn_steers, reply = self._steers, self._reply if self._replies != self._turn_replies else ""
                            self._turn_replies = self._replies
                            self._emit("turn", {"reply": reply})
                        if self.yield_requested is not None and self.yield_requested.is_set():
                            return False
                        continue
                    # Steering interrupts the turn to continue with the new message: that is not a stop, and the job follows that work until Deepy is done.
                    return self._cancel.is_set() or stopping if self._steers else bool(state["interrupted"])
                giving_way = not self.hold and self._phase == "started" and self.yield_requested is not None and self.yield_requested.is_set()
                if (self._cancel.is_set() or giving_way) and not stopping:
                    stopping = True
                    service.control("stop", {})
        finally:
            with service._condition:
                del service._request_states[self._submission_id]

    def _scan(self, session, known, final=False):
        with self._scan_lock:
            self._scan_turn(session, known, final)

    def _scan_turn(self, session, known, final):
        with session.turn_lock:
            transcript = session.chat_transcript
            start = self._rewound_start
            if start is None:
                start = next((index for index in range(len(transcript) - 1, -1, -1) if transcript[index].get("client_submission_id") == self._submission_id), None)
            blocks = []
            if start is not None:
                # The session is the job's: messages steering it (from the plugin or the Deepy chat) join the job, and so does the work after them.
                for record in transcript[start + 1:]:
                    if record.get("role") != "user":
                        for block in record.get("blocks", []):
                            if not isinstance(block, dict):
                                continue
                            if block.get("type") == "tool" and session.plugin_tool_starts:
                                started = session.plugin_tool_starts.pop(block["id"], None)
                                if started is not None and block["status"] != "running":
                                    blocks.append(started)
                            blocks.append(dict(block))
            status, stats = session.chat_status, session.chat_stats or session.remote_usage_stats
            written = [(record["path_key"], record["path"], record["media_type"], record.get("label", "")) for record in session.media_registry if "write" in record.get("access", []) and record.get("path_key") not in known and record.get("path")]
        said = [block["text"] for block in blocks if block.get("type") == "markdown" and block.get("text")]
        text = "\n\n".join(said)
        if said and text != self._text:  # a compaction can take the turn's earlier messages out of the transcript: what was said stays said
            self._reply, self._replies = said[-1], self._replies + 1
            self._emit("text", {"text": text, "delta": text[len(self._text):] if text.startswith(self._text) else text, "last": self._reply})
            self._text = text
        now = float("inf") if final else time.monotonic()  # the last pass holds nothing back
        for block in blocks:
            if block.get("type") == "reasoning":
                thought, streaming, before = block["text"], bool(block.get("streaming")), self._thoughts.get(block["id"], ("", True))
                if (thought, streaming) != before and (not streaming or now >= self._thought_due):  # a finished thought is never held back
                    self._thoughts[block["id"]], self._thought_due = (thought, streaming), now + LIVE_INTERVAL
                    self._emit("thought", {"id": block["id"], "text": thought, "delta": thought[len(before[0]):] if thought.startswith(before[0]) else thought, "streaming": streaming})
            if block.get("type") != "tool":
                continue
            signature = (block["status"], block["status_text"], block["name"], block["label"], block.get("request_pending"))
            if self._tools.get(block["id"]) != signature:
                self._tools[block["id"]] = signature
                failure = str((block.get("result") or {}).get("error") or "")[:400] if block["status"] == "error" else ""  # what went wrong, for the plugin's page
                tool = {key: block[key] for key in ("id", "name", "label", "status", "status_text")}
                if block["name"] == "wangp_generate":
                    tool["task"] = _generation_task(block.get("arguments"))
                elif block["name"] == "wangp_toolbox":
                    # A plugin can identify the take being inspected by its public gallery id alone.
                    call = block.get("arguments") or {}
                    inputs = call.get("arguments")
                    if call.get("action") == "inspect_video" and isinstance(inputs, dict):
                        media_id = inputs.get("media_id")
                        if isinstance(media_id, str) and re.fullmatch(r"visual:[0-9a-f]{12}", media_id):
                            tool["media_id"] = media_id
                if failure:
                    tool["error"] = failure
                self._emit("tool", tool)
        if status is not None and status != self._status:
            self._emit("status", {"kind": status["kind"], "text": status["text"], **({"progress": status["progress"]} if "progress" in status else {})})
        self._status = status
        if stats and stats != self._stats and now >= self._stats_due:
            self._stats, self._stats_due = stats, now + LIVE_INTERVAL
            self._emit("stats", {key: value for key, value in stats.items() if key != "visible"})
        for path_key, path, kind, label in written:
            if path_key not in self._outputs:
                self._outputs[path_key] = {"id": gallery_media_ids(path, source_for_kind(kind).media_ids)[0], "path": path, "kind": kind, "name": Path(path).name, "label": label}
                self._emit("output", self._outputs[path_key])


def _sweep_scratch(root: Path) -> None:
    """Remove private job folders left by an earlier run that ended without closing its jobs."""
    if not root.is_dir():
        return
    for child in root.iterdir():
        if child not in _open_scratch and not any(session_store.session_folder_in_use(child / name) for name in ("session", "parked")):
            shutil.rmtree(child, ignore_errors=True)


@dataclass(frozen=True)
class _PluginChat:
    key: tuple[str, Path]
    session_id: str
    title: str
    workspace_id: str
    chat: str


class PluginJobSupport:
    """Service side of plugin jobs (mixed into DeepyService)."""

    @property
    def _idle_plugin_chat(self):
        # A running request always takes precedence over a play between writing jobs.
        return None if self._session.plugin_agent_id else self._last_plugin_chat

    def _return_to_user_chat(self):
        preview = self._idle_plugin_chat
        self._last_plugin_chat = None
        if preview is not None:
            self.publish("chat", chat.build_sync_event(self._session, snapshot=True))
            self.publish("gallery", self.gallery_snapshot())
            self.publish_sessions()
            self.publish_workspaces()

    def _remember_plugin_chat(self, key):
        # Keep only the rendered transcript. Release the workspace lease, model
        # and conversation normally, even during a long review or playback.
        session = self._session
        if key in self._followed_plugin_sessions and session.chat_transcript:
            self._last_plugin_chat = _PluginChat(key, session.storage_session_id, session.storage_title,
                                                 self.deepy_workspace_id(), chat.build_sync_event(session, status=None, snapshot=True))

    def plugin_add_to_user_gallery(self, path):
        path = os.path.abspath(os.fspath(path))
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        with self._mutation_lock:
            workspace_id = self.workspace_id
            if self.workspaces.media_dir(workspace_id) is not None:
                copy = self.workspaces.adopt(workspace_id, [path])[0]
            else:
                save_path = self.workspace_output_config(workspace_id)["save_path"]
                Path(save_path).mkdir(parents=True, exist_ok=True)
                copy, _reused = persist_gallery_import(path, save_path)
            register = not self._session.plugin_agent_id or workspace_id == self.deepy_workspace_id()
            result = self.gallery.add_path(str(copy), register=register)
            if register:
                media_registry.mark_media_access(result["record"], "read")
            self.publish("gallery", self.gallery_snapshot())
        return {"path": str(copy), "workspace": workspace_id}

    def plugin_workspaces(self) -> list[dict[str, Any]]:
        with self._mutation_lock:
            return [{"storage_mode": "shared", **item, "shown": item["id"] == self.workspace_id} for item in self.workspaces.catalog()]

    def _plugin_media_item(self, gen, source, index, workspace_id):
        path = os.path.abspath(gen[source.files_key][index])
        settings = gen[source.settings_key]
        cached = peek_settings(settings, index) if index < len(settings) else None
        item = {"id": gallery_media_ids(path, source.media_ids)[0], "path": path, "kind": self.gallery._detect_media_type(path),
                "name": Path(path).name, "selected": index == gen[source.selected_key], "workspace": workspace_id}
        if isinstance(cached, dict) and cached.get("gallery_title"):
            item["title"] = cached["gallery_title"]
        return item

    def _plugin_gallery_state(self, workspace_id):
        if workspace_id == self.workspace_id:
            return self._state["gen"]
        return background_gallery(self, workspace_id) or load_gallery(self.workspaces.get(workspace_id), self._workspace_settings)

    def plugin_gallery(self, workspace_id=None, kind=None) -> list[dict[str, Any]]:
        with self._mutation_lock:
            workspace_id = workspace_id or self.workspace_id
            gen = self._plugin_gallery_state(workspace_id)
            items = [self._plugin_media_item(gen, source, index, workspace_id) for source in GALLERY_SOURCES for index in range(len(gen[source.files_key]))]
        return [item for item in items if kind is None or item["kind"] == kind]

    def plugin_selected(self) -> dict[str, Any] | None:
        with self._mutation_lock:
            gen = self._state["gen"]
            source = next(source for source in GALLERY_SOURCES if source.id == gen["current_gallery_source"])
            index = gen[source.selected_key]
            return self._plugin_media_item(gen, source, index, self.workspace_id) if 0 <= index < len(gen[source.files_key]) else None

    def plugin_resolve_media(self, media) -> list[str]:
        """Gallery ids (shown workspace first, then the others), gallery items or file paths, as existing file paths."""
        paths = []
        for item in media:
            if isinstance(item, dict):
                item = item["path"]
            text = os.fspath(item)
            path = self._plugin_find_media_id(text) if _MEDIA_ID_RE.fullmatch(text) else os.path.abspath(text)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Media file not found: {path}")
            paths.append(path)
        return paths

    def _plugin_find_media_id(self, media_id):
        with self._mutation_lock:
            gen = self._state["gen"]
            for source in GALLERY_SOURCES:
                for index, path in enumerate(gen[source.files_key]):
                    if media_id in gallery_media_ids(path, source.media_ids, peek_settings(gen[source.settings_key], index)):
                        return os.path.abspath(path)
            for workspace_id in self.workspaces.records:
                gallery = self.workspaces.get(workspace_id)["gallery"]
                for source in GALLERY_SOURCES:
                    for path in gallery.get(source.files_key, []):
                        if media_id in gallery_media_ids(path, source.media_ids):
                            return os.path.abspath(path)
        raise ValueError(f"No gallery media has the id {media_id}.")

    def plugin_job_storage(self, workspace, session_dir) -> str:
        """Storage of the workspace a job would use: 'dedicated' (own folder) or 'shared' (files kept where they are)."""
        with self._mutation_lock:
            if workspace == "current":
                return self.workspaces.get(self.workspace_id).get("storage_mode", "shared")
            return "dedicated" if workspace == "temporary" or session_dir is not None else self._deps.get_server_config().get(STORAGE_KEY, "shared")

    def _plugin_request_event(self, submission_id, phase, info):
        with self._condition:
            if submission_id in self._request_states:
                self._request_states[submission_id] = {"phase": phase, **info}
                self._condition.notify_all()

    def _plugin_idle(self, job=None):
        """Nothing for a job to wait for: no Deepy request or worker, no restoration, and no generation unless the job runs beside the
        generation queue (run(beside_generation=True): Deepy then suspends a running generation when it needs the GPU, as for the user)."""
        session = self._session
        generating = self.generation_running and not (job is not None and job.beside_generation)
        return not (self._threads or session.worker_active or session.queued_job_count or generating or (self._restoration and self._restoration["pending"]))

    def _plugin_run(self, job):
        started = time.perf_counter()
        parked = self._plugin_acquire(job)
        job.acquired = True
        job._stages.append(("Acquire session", started, time.perf_counter()))
        interrupted = True
        try:
            job._emit("started", {"session_dir": None if job.session_dir is None else str(job.session_dir), "workspace_id": self.deepy_workspace_id()})
            if job._cancel.is_set():
                raise JobCancelled()
            with self._mutation_lock:
                media = self._plugin_attach(job)
            interrupted = job._follow(media)
            job.failure = self._session.turn_failure
            return interrupted
        finally:
            with self._condition:
                while not self._plugin_idle(job):
                    self._condition.wait(timeout=1)
            try:
                if job._phase == "started":  # a late steering message can start one more turn: its reply and media belong to the job
                    job._scan(self._session, job._known, final=True)
                if job._checkpoint_on_finish and not job._cancel.is_set() and not interrupted:
                    with self._session.turn_lock:
                        job.final_checkpoint = job._capture_checkpoint(self._session)
            finally:
                started = time.perf_counter()
                self._plugin_restore(job, parked)
                job._stages.append(("Return session", started, time.perf_counter()))

    def _plugin_acquire(self, job):
        if job.at_once:  # never in line: a job waiting here would ask the one before it to give way
            with self._mutation_lock:
                if self._plugin_waiters or self._plugin_job is not None or not self._plugin_idle(job):
                    raise JobCancelled()
                return self._plugin_begin(job)
        with self._condition:
            self._plugin_waiters.append(job)
        try:
            queued = False
            while True:
                with self._condition:
                    while not (self._plugin_waiters[0] is job and self._plugin_job is None and self._plugin_idle(job)):
                        if job._cancel.is_set():
                            raise JobCancelled()
                        if not (self.generation_running and not job.beside_generation and getattr(self._plugin_job, "holds_queue", False)):  # else it would stop for a job that has to wait for the queue anyway
                            _request_yield(self._plugin_job)
                        if not queued:
                            queued = True
                            job._emit("queued")
                        self._condition.wait(timeout=1)
                # Requests and generations start under the mutation lock: idle checked here stays idle.
                with self._mutation_lock:
                    if self._plugin_job is None and self._plugin_idle(job):
                        return self._plugin_begin(job)
        finally:
            with self._condition:
                self._plugin_waiters.remove(job)
                self._condition.notify_all()

    def _plugin_begin(self, job):
        # This conversation must remain available when the plugin gives Deepy back.
        job.parked_session_id = self._session.storage_session_id
        self._plugin_job = job
        try:
            parked = self._plugin_takeover(job)
        except BaseException:
            self._plugin_job = None
            raise
        if job.at_once:  # generations queued by others from now on do not hold the user's conversation back
            job.beside_generation = True
        return parked

    def _plugin_takeover(self, job):
        controller = self._deps.controller
        parked = controller.park_conversation(self._state, job._scratch / "parked")
        parked["plugin_owner_id"] = job.plugin_id
        parked["keep_plugin_context"] = job.session_dir is not None
        parked["workspace_id"] = self.workspace_id
        parked["background"] = contextlib.ExitStack()
        try:
            with engine_scope(job.engine):
                options = {"spare": True} if job.publisher is not None else {}
                if job.plugin_id:
                    options["plugin_id"] = job.plugin_id
                opened = controller.open_external_session(self._state, job._session_folder, job.title, job.title or session_store.automatic_title(job.prompt), **options)
            session = self._session
            session.plugin_engine = job.engine
            if chat.set_plugin_chat_name(session, job.chat_name):
                # The saved replay still contains the previous card labels.
                opened["event"] = chat.build_sync_event(session)
            session.plugin_timings = job._timings
            session.stage_timings = job._stages
            session.plugin_instructions = job.instructions  # Prime's system prompt carries them for this job only
            session.plugin_owner_id = job.plugin_id
            session.plugin_required_models = job.required_models
            session.plugin_generation_skill = job.generation_skill
            session.plugin_toolboxes = job.plugin_toolboxes
            session.plugin_text_only = job.text_only
            session.plugin_deferred_tools = job.deferred_tools
            session.plugin_tool_overrides = job.tool_overrides
            session.plugin_turn_state = job.turn_state
            session.plugin_local_time, session.plugin_publisher = job.local_time, job.publisher
            session.plugin_permissions, session.plugin_documents = job.permissions, job.documents
            session.plugin_prompt_checkpoint = job._mark_prompt if job._on_prompt_checkpoint is not None else None
            session.plugin_tool_starts = {}
            session.plugin_thinking = job.thinking
            session.shared_memory = job.shared_memory
            if job.assistant is not None:  # the session's own name and personality, saved with it (a resumed session keeps its own otherwise)
                session.assistant_name, session.assistant_persona = str(job.assistant.get("name", "") or "").strip(), str(job.assistant.get("persona", "") or "").strip()
            parked["lease"] = session.storage_session_id
            workspace_id, created = self._plugin_workspace(job, session, opened["resumed"])
            if created:
                parked["created_workspace"] = workspace_id
            self.workspaces.lease(workspace_id, session.storage_session_id)
            self.note_workspace_session(workspace_id)
            session.gallery_workspace_id = workspace_id
            session.plugin_agent_id = f"plugin:{session.storage_session_id}"
            if job._initial_rewind is not None:
                with session.turn_lock:
                    context_checkpoints.rewind(session, job._checkpoint_identity(session), job._initial_rewind)
                    job._initial_rewind = None
                    opened["event"] = chat.build_sync_event(session)
            self._allow_workspace_media(self.workspaces.get(workspace_id))  # Gradio chat can show files before the user opens the gallery
            # Keep one live set of lists across tools, queued generations and held turns.
            # Opening this workspace in the UI shares those lists until the user moves on.
            parked["background"].enter_context(background_workspace(self, workspace_id))
            gen = recording_gallery(self._state["gen"])
            self._plugin_gallery = Gallery(self._deps, {**self._state, "gen": gen})
            media_registry.sync_tool_call_gallery_media(session, gen)
            if opened["resumed"]:
                media_registry.sync_context_media_paths(session, build_file_access_policy(self.workspace_output_config(workspace_id)))
                if created:
                    session_store.inject_session_media(session, gen)
            session_store.schedule_autosave(session)
            self.publish("chat", opened["event"])
            self._plugin_publish_views()
            key = (job.owner, job.session_dir)
            if key in self._followed_plugin_sessions:
                parked["background"].callback(self._remember_plugin_chat, key)
        except BaseException:
            self._plugin_restore(job, parked)
            raise
        return parked

    def plugin_folder_workspace(self, name, folder, icon=None, *, rename=False, default_icon=None, create=True):
        with self._mutation_lock:
            existing = next((key for key in self.workspaces.records if self.workspaces.media_dir(key) == folder), None)
            if existing is None and not create:
                return None
            unique = self.workspaces.unique_plugin_name(name, existing)
            if icon is None and (existing is None or not self.workspaces.records[existing].get('icon')):
                icon = default_icon
            if existing is None:
                workspace_id = self.workspaces.create(unique, folder=folder, icon=icon)
                self.workspaces.protect(workspace_id, True)  # a plugin's own folder is not archived for inactivity
                self.workspaces.identify_provider(workspace_id, get_workspace_providers())
            else:
                workspace_id = existing
                record = self.workspaces.records[existing]
                changed = rename and not record.get('workspace_custom_name') and record['name'] != unique
                if changed:
                    self.workspaces.rename(existing, unique)
                if icon is not None and self.workspaces.set_icon(existing, icon):
                    changed = True
                if self.workspaces.identify_provider(existing, get_workspace_providers()):
                    changed = True
                if not changed:
                    return existing
        self.publish_workspaces()
        return workspace_id

    def _plugin_workspace(self, job, session, resumed):
        if job.workspace == "current":
            return self.workspace_id, False
        if job.workspace not in WORKSPACE_MODES:  # an existing workspace named by its id
            return job.workspace, False
        folder = job.session_dir / "gallery" if job.session_dir is not None else job._scratch / "session" / "gallery" if job.workspace == "temporary" else None
        # A resumed session finds its isolated workspace again, unless the user deleted it.
        if resumed and session.gallery_workspace_id in self.workspaces.records and self.workspaces.media_dir(session.gallery_workspace_id) == folder:
            if job.workspace_icon is not None:
                self.workspaces.set_icon(session.gallery_workspace_id, job.workspace_icon)
            return session.gallery_workspace_id, False
        self.workspaces.default_mode = self._deps.get_server_config().get(STORAGE_KEY, "shared")
        workspace_id = self.workspaces.create(session.storage_title, folder=folder, icon=job.workspace_icon)
        if job.session_dir is not None:
            self.workspaces.identify_provider(workspace_id, get_workspace_providers())
        return workspace_id, True

    def _save_plugin_gallery(self):
        self.save_background(self.deepy_workspace_id(), self._plugin_gallery._gen())

    def _plugin_media_entry(self, path, reference_title=""):
        options = {"reference_title": reference_title} if reference_title else {}
        gallery = self.gallery if self.workspace_id == self.deepy_workspace_id() else self._plugin_gallery
        record = media_registry.mark_media_access(gallery.add_path(str(path), **options)["record"], "read")
        return {"media_id": record["settings"]["gallery_media_ids"][0], "title": record["label"], "media_type": record["media_type"]}

    def _plugin_attach(self, job):
        """Bring the job's media into its gallery; they go with its message only."""
        workspace_id = self.deepy_workspace_id()
        dedicated = self.workspaces.media_dir(workspace_id) is not None
        if job.media_mode == "link" and dedicated:
            raise ValueError("Linked media need a workspace with shared storage: this workspace keeps its media in its own folder.")
        output = self.workspace_output_config(workspace_id)
        gen = self._plugin_gallery._gen()
        in_gallery = {os.path.normcase(os.path.abspath(path)) for source in GALLERY_SOURCES for path in gen[source.files_key]}
        entries = []
        for path in job._paths:
            title = job._reference_titles.get(path, "")
            # Media already in the job's gallery are used as they are.
            if job.media_mode == "copy" and os.path.normcase(path) not in in_gallery:
                if Path(path).suffix.lower() in MESH_IMPORT_EXTENSIONS:
                    Path(output["mesh_save_path"]).mkdir(parents=True, exist_ok=True)
                    path, _reused = import_mesh_file(path, output["mesh_save_path"])
                elif dedicated:
                    path = self.workspaces.adopt(workspace_id, [path])[0]
                else:
                    Path(output["save_path"]).mkdir(parents=True, exist_ok=True)
                    path, _reused = persist_gallery_import(path, output["save_path"])
            entries.append(self._plugin_media_entry(path, title))
        self._save_plugin_gallery()
        return entries

    def _plugin_unpark(self, parked):
        self._plugin_gallery = None
        self._session.plugin_agent_id = ""
        self._session.plugin_owner_id = ""
        self._session.plugin_required_models = frozenset()
        self._session.plugin_generation_skill = False
        self._session.plugin_toolboxes = True
        self._session.plugin_chat_name = ""
        self._session.plugin_instructions = ""  # never into the user's conversation
        self._session.plugin_text_only = False
        self._session.plugin_deferred_tools = self._session.plugin_tool_overrides = None
        self._session.plugin_turn_state = None
        self._session.plugin_local_time, self._session.plugin_publisher = False, None
        self._session.plugin_permissions = self._session.plugin_documents = None
        self._session.plugin_prompt_checkpoint = None
        self._session.plugin_tool_starts = None
        self._session.plugin_thinking = True
        self._session.shared_memory = True
        if "lease" in parked and parked["lease"] in self.workspaces.session_workspaces:
            self.workspaces.end_lease(parked["lease"])
        if parked["gallery_workspace_id"] and parked["gallery_workspace_id"] not in self.workspaces.records:
            parked["gallery_workspace_id"] = ""
        return self._deps.controller.unpark_conversation(self._state, parked)

    def _plugin_restore(self, job, parked):
        if job.publisher is not None:  # its next run may be days away: only an interrupted one goes on soon
            parked["keep_plugin_context"] = "scheduled" if job.yield_requested.is_set() else False
        with self._mutation_lock:
            try:
                try:
                    parked["background"].close()
                finally:
                    restored = self._plugin_unpark(parked)
                if job.workspace == "temporary" and "created_workspace" in parked:
                    self.workspaces.delete(parked["created_workspace"])
                    if self.workspace_id == parked["created_workspace"]:
                        previous = parked["workspace_id"]
                        self._apply_workspace(previous if previous in self.workspaces.records else self.workspaces.catalog()[0]["id"], associate=False)
                        self._deps.callbacks.emit("save_workspace_choice", self.workspace_id)
            finally:
                self._session.plugin_engine = None
                self._session.plugin_timings = None
                self._session.stage_timings = None
                self._plugin_job = None
            preview = self._idle_plugin_chat
            self.publish("chat", preview.chat if preview else restored["event"])
            self._plugin_publish_views()
            if restored["prefill"]:
                self._restoration = {"id": self._revision + 1, "text": "Restoring Your Deepy Conversation", "pending": True}
                self.publish("restoration", self._restoration)
                self._start_worker(self._resume_session)

    def _plugin_publish_views(self):
        self.publish("gallery", self.gallery_snapshot())
        self.publish("settings", self.settings())
        self.publish_sessions()
        self.publish_workspaces()


class DeepyClient:
    """Deepy for one plugin: list gallery media and run requests (WAN2GPPlugin.deepy)."""

    def __init__(self, owner: str, *, workspace_icon: str | None = None, chat_name: str | None = None, plugin_id: str = "", instructions: str = ""):
        if _service is None:
            raise RuntimeError("Deepy is available to plugins in the WanGP web UI, once it has started.")
        self._service, self.owner = _service, owner
        self._plugin_id, self._instructions = plugin_id, instructions
        self.workspace_icon = workspace_icon
        self.chat_name = chat_name

    @property
    def unavailable_reason(self) -> str:
        """Why Deepy cannot run requests (disabled, or its model is not set up), or "" when it can."""
        controller = self._service._deps.controller
        return "" if controller.is_available() else controller.requirement_error_text()

    @property
    def deepy_type(self) -> str:
        """The Deepy version jobs run with: "zero" or "prime"."""
        return self._service._deps.controller.get_deepy_type()

    @contextlib.contextmanager
    def keep_chat_open(self, session_dir: str | os.PathLike):
        """Show this session between jobs without reserving Deepy. A direct user request returns to the user's chat."""
        service = self._service
        key = (self.owner, Path(session_dir).expanduser().resolve())
        with service._mutation_lock:
            service._followed_plugin_sessions[key] = service._followed_plugin_sessions.get(key, 0) + 1
        try:
            yield
        finally:
            with service._mutation_lock:
                service._followed_plugin_sessions[key] -= 1
                if not service._followed_plugin_sessions[key]:
                    del service._followed_plugin_sessions[key]
                    if service._last_plugin_chat and service._last_plugin_chat.key == key:
                        service._return_to_user_chat()

    def forget_session(self, session_dir: str | os.PathLike, keep_in: str | os.PathLike | None = None) -> Path | None:
        """Forget the conversation kept in session_dir: the next run() there starts a new one. keep_in: a new folder the old conversation moves to (it is deleted
        otherwise). Refused while a job runs or waits in that session. Returns where it moved, None when there was nothing to forget."""
        service, directory = self._service, Path(session_dir).expanduser().resolve()
        with service._mutation_lock:
            if any(getattr(job, "session_dir", None) == directory for job in (service._plugin_job, *service._plugin_waiters)):
                raise RuntimeError("Deepy is working in this conversation: stop its job first.")
            if session_store.session_folder_in_use(directory):
                raise session_store.SessionLockedError("Another WanGP is using this Deepy conversation.")
            if not directory.is_dir():
                return None
            if (directory / "gallery").is_dir():
                raise ValueError("This conversation keeps its workspace's media in its folder: they would leave with it. Run conversations meant to start again in a workspace of your own (ensure_workspace).")
            manifest = directory / "session.json"
            storage_id = str(json.loads(manifest.read_text(encoding="utf-8")).get("id", "")) if manifest.is_file() else ""
            if storage_id:  # its KV cache or its remote agent's conversation, kept for its next job
                service._deps.controller._discard_context(storage_id)
                session_store.close_external_session(storage_id)
            session_store._forget_ui_journal(directory)
            if service._last_plugin_chat is not None and service._last_plugin_chat.key == (self.owner, directory):
                service._return_to_user_chat()
            target = directory.with_name(f".{directory.name}-forgotten-{uuid.uuid4().hex[:8]}") if keep_in is None else Path(keep_in).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            for attempt in range(40):  # one rename: a file held open fails it whole, where a copy and delete could leave half a session; Windows refuses it while an antivirus or a search index reads a file
                try:
                    directory.rename(target)
                    break
                except PermissionError:
                    if attempt == 39:
                        raise
                    time.sleep(0.05)
            if keep_in is None:
                shutil.rmtree(target)
                return None
            return target

    def workspaces(self) -> list[dict[str, Any]]:
        """Workspaces: id, name, optional icon, storage_mode and whether the UI shows it."""
        return self._service.plugin_workspaces()

    def gallery(self, workspace: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
        """Media of a workspace (the shown one by default): id, path, kind (image, video, audio, 3d), name, optional reference title, selected, workspace."""
        return self._service.plugin_gallery(workspace, kind)

    def selected(self) -> dict[str, Any] | None:
        """The media selected in the shown gallery."""
        return self._service.plugin_selected()

    def run(self, prompt: str, media=(), *, media_mode: str = "copy", session_dir: str | os.PathLike | None = None, workspace: str | None = None, title: str | None = None,
            instructions: str | None = None, assistant: dict | None = None, thinking: bool = True, beside_generation: bool = False, shared_memory: bool | str | os.PathLike = False,
            hold: bool = False, engine: LocalEngine | None = None, yield_on_request: bool = False, text_only: bool = False,
            deferred_tools: tuple[str, ...] | None = None, tool_overrides: dict[str, dict | None] | None = None, turn_state: dict | None = None,
            generation_skill: bool = False, plugin_toolboxes: bool = True, required_models: Iterable[str] = (),
            chat_events: bool | Callable[[dict], None] = False, on_activity: Callable[[SessionEvent], None] | None = None, chat_name: str | None = None,
            checkpoint: bool = False, checkpoint_interval: int = context_checkpoints.DEFAULT_INTERVAL,
            rewind: context_checkpoints.ContextCheckpoint | None = None,
            on_prompt_checkpoint: Callable[[context_checkpoints.ContextCheckpoint], None] | None = None,
            local_time: bool | str = False, at_once: bool = False, publisher: Any = None, permissions: frozenset[str] | None = None, documents: str | os.PathLike | None = None) -> DeepyJob:
        """Send a request to Deepy in its own session and return the running job (see docs/PLUGINS.md). instructions: rules added to Deepy Prime's
        system prompt for this job's session only (they survive context compaction, unlike the request); Deepy Zero ignores them. assistant:
        {"name", "persona"}, the session's own name and personality, saved with it. thinking: False answers without thinking first.
        beside_generation: the job starts and ends while a generation runs (Deepy suspends it when it needs the GPU). shared_memory: the notes
        Prime keeps across sessions: True for the user's, when Shared Memory is enabled in Deepy's settings, or a folder of the plugin's own
        (created if missing); the session's own notes are always on. hold: the job stays open when Deepy ends its turn (a "turn" event):
        steer() starts its next turn in the same session, with no return to the user's own conversation in between, until cancel() or close().
        engine applies only to this job. With yield_on_request, a held job gives Deepy back between turns when another caller needs it, and a job
        that is not held stops as if it was cancelled (job.yield_requested is then set).
        A tool waiting indefinitely for user input should also observe job.yield_requested and finish its wait.
        A media item {"path": ..., "reference_title": ...} attaches a named reference without changing the gallery selection.
        chat_name labels assistant replies in the chat window without changing the model's identity. It defaults to the plugin name.
        text_only disables tool access for a Prime writing job. chat_events=True queues chat updates. A callable receives them directly.
        deferred_tools limits Prime to the named tools and this job's own system instructions.
        generation_skill moves Prime's media instructions and local generation schemas to an on-demand skill.
        plugin_toolboxes=False omits wangp_plugins and its routing guidance. Standalone tools remain available.
        required_models allows this job to download the given generation model IDs on demand while online, including under No Downloads.
        tool_overrides adapts the plugin's own Prime tools to this job: {name: {"description", "parameters": names to keep, "pause_reason"}}, or None to hide one.
        A pause_reason override may be a function of no arguments, evaluated on the worker just before each call.
        For a waiting local tool, reply_preview can be a shared.deepy.reply_preview.ReplyPreview. Only the last
        call in a batch can draft. The real result must still arrive and match the confirmed prompt exactly.
        turn_state is JSON data for the current request, separate from the standing instructions and visible chat.
        on_activity receives status, stats, tool, progress and lifecycle events without consuming job.events(). Keep callbacks nonblocking.
        For saved jobs, checkpoint=True returns a final_checkpoint on success. rewind resumes at a prior handle.
        on_prompt_checkpoint(mark) runs before the first reply and, for held jobs, after completed tool batches.
        Held jobs also accept checkpoint() and rewind() between turns. checkpoint_interval counts tokens between recurrent snapshots.
        local_time tells Prime the date and time as the user's chat does: True for this PC's, or a time zone ("Europe/Paris"). Leave it off when the prompt says it.
        The scheduler's options (shared.deepy.scheduler): at_once ends the job cancelled, job.acquired False, unless Deepy is free right now.
        publisher serves the publish action. permissions limits Prime's tools to these kinds of
        work (shared.deepy.prime_tools.PERMISSION_TOOLS, folders and mcp). documents is a folder Prime reads as @job_documents."""
        prompt = str(prompt or "").strip()
        if not prompt:
            raise ValueError("The Deepy request is empty.")
        if isinstance(shared_memory, (str, os.PathLike)):
            shared_memory = Path(shared_memory).expanduser().resolve()
            if shared_memory.exists() and not shared_memory.is_dir():
                raise ValueError(f"shared_memory must be a folder: {shared_memory} is a file.")
            shared_memory = str(shared_memory)
        else:
            shared_memory = bool(shared_memory)
        if isinstance(local_time, str):
            ZoneInfo(local_time)  # an unknown time zone is refused here
        if media_mode not in MEDIA_MODES:
            raise ValueError(f"media_mode must be one of {', '.join(MEDIA_MODES)}.")
        session_dir = None if session_dir is None else Path(session_dir).expanduser().resolve()
        if (checkpoint or rewind is not None or on_prompt_checkpoint is not None) and session_dir is None:
            raise ValueError("A checkpoint shared between jobs requires session_dir.")
        if rewind is not None:
            if not isinstance(rewind, context_checkpoints.ContextCheckpoint):
                raise TypeError("Expected a Deepy ContextCheckpoint.")
            rewind = rewind._for_job(self.owner, session_dir)
        if type(checkpoint_interval) is not int or checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be a positive token count.")
        workspace = workspace or ("isolated" if session_dir is not None else "temporary")
        if workspace not in WORKSPACE_MODES and workspace not in self._service.workspaces.records:
            raise ValueError(f"workspace must be one of {', '.join(WORKSPACE_MODES)} or the id of an existing workspace.")
        if workspace == "temporary" and session_dir is not None:
            raise ValueError("A session kept in session_dir needs a lasting workspace: use 'isolated' or 'current'.")
        if media_mode == "link" and self._service.plugin_job_storage(workspace, session_dir) == "dedicated":
            raise ValueError("Linked media need a workspace with shared storage; this job's workspace keeps its media in its own folder.")
        with engine_scope(engine):
            reason = self.unavailable_reason
            if reason:
                raise RuntimeError(reason)
        media = list(media)
        paths = self._service.plugin_resolve_media(media)
        titles = {path: str(item["reference_title"]).strip() for item, path in zip(media, paths)
                  if isinstance(item, dict) and item.get("reference_title")}
        instructions = "\n\n".join(filter(None, (self._instructions, str(instructions or "").strip())))
        return DeepyJob(self._service, self.owner, prompt, paths, media_mode=media_mode, session_dir=session_dir, workspace=workspace, title=title,
                        plugin_id=self._plugin_id, instructions=instructions, generation_skill=bool(generation_skill), plugin_toolboxes=bool(plugin_toolboxes), required_models=required_models,
                        assistant=assistant, thinking=bool(thinking), beside_generation=bool(beside_generation), shared_memory=shared_memory,
                        hold=bool(hold), engine=engine, yield_on_request=yield_on_request, reference_titles=titles, text_only=text_only,
                        deferred_tools=tuple(deferred_tools) if deferred_tools is not None else None,
                        turn_state=json.dumps(turn_state, ensure_ascii=False, separators=(",", ":")) if turn_state else None,
                        workspace_icon=self.workspace_icon, chat_events=chat_events, on_activity=on_activity, chat_name=chat_name or self.chat_name,
                        checkpoint=checkpoint, checkpoint_interval=checkpoint_interval, rewind=rewind, on_prompt_checkpoint=on_prompt_checkpoint, tool_overrides=tool_overrides,
                        local_time=local_time, at_once=at_once, publisher=publisher, permissions=permissions, documents=documents)

    def import_media(self, path) -> dict[str, Any]:
        """Adds a file to Deepy's gallery (a running job's workspace while it runs) and returns its entry: id (the Gallery media id a
        request or a tool result names), path, kind and name. For media a user hands a running job, e.g. through a plugin tool's result."""
        service = self._service
        with service._mutation_lock:
            if service._session.plugin_agent_id:
                path = service.workspaces.adopt(service.deepy_workspace_id(), [str(path)])[0]
                record = media_registry.mark_media_access(service._plugin_gallery.add_path(str(path))["record"], "read")
                service._save_plugin_gallery()
            else:
                record = media_registry.mark_media_access(service.gallery.add_path(str(path))["record"], "read")
                service.publish("gallery", service.gallery_snapshot())
        return {"id": record["settings"]["gallery_media_ids"][0], "path": str(path), "kind": record["media_type"], "name": record["label"]}

    def add_to_user_gallery(self, path) -> dict[str, Any]:
        """Copies a file into the workspace currently shown in WanGP. Returns {"path": the copy, "workspace": its workspace id}."""
        return self._service.plugin_add_to_user_gallery(path)

    def clear_cached_checkpoints(self) -> None:
        """For an explicit Unload action. Discard local Deepy caches for all plugins and ordinary chat."""
        self._service._deps.controller.clear_cached_checkpoints(self._service._session)

    def release_vram(self, timeout: float = 120.0, beside_generation: bool = False, job=None) -> bool:
        """Take Deepy's model out of VRAM (its conversation stays, and comes back at its next request) once Deepy is idle: no job, request
        or generation running (beside_generation: a running generation does not count, as for run(beside_generation=True): one release frees
        the VRAM a paused generation takes back; job: the caller's own held job does not count, between its turns). Waits up to timeout
        seconds for that; returns whether it released."""
        service, holder = self._service, SimpleNamespace(beside_generation=beside_generation)
        deadline = time.monotonic() + timeout
        with service._condition:
            while not (service._plugin_job in (None, job) and service._plugin_idle(holder)):
                if time.monotonic() > deadline:
                    return False
                service._condition.wait(timeout=1)
        with service._mutation_lock:
            if service._plugin_job not in (None, job) or not service._plugin_idle(holder):
                return False
            service._deps.controller.release_vram(service._state)
        return True

    def acquire_gpu(self, process_id: str, name: str) -> None:
        """WanGP's GPU for models a plugin runs itself, outside the queue: waits while another process (Deepy) holds it; a generation running
        pauses at its next step, its models parked. A process that kept its models loaded (release_gpu(on_take)) gives way first."""
        from shared.utils.process_locks import acquire_GPU_ressources
        acquire_GPU_ressources(self._service._state, process_id, name, parks=True)

    def release_gpu(self, process_id: str, name: str, on_take=None) -> None:
        """Gives back WanGP's GPU that acquire_gpu() took. on_take(): called once by the next process taking it (to park the plugin's models,
        which stay loaded)."""
        from shared.utils.process_locks import release_GPU_ressources
        release_GPU_ressources(self._service._state, process_id, keep_resident=on_take is not None, process_name=name, release_vram_callback=on_take)

    def forget_gpu(self, process_id: str) -> None:
        """Drops the on_take() of the process' last release_gpu() (its models released meanwhile)."""
        from shared.utils.process_locks import unregister_GPU_resident
        unregister_GPU_resident(self._service._state, process_id)

    @contextlib.contextmanager
    def turn(self, cancelled=lambda: False):
        """Deepy's turn, for a plugin's work on the GPU without Deepy (its own renders): it waits for the jobs and generations before it, in
        order with the jobs waiting, takes Deepy's model out of VRAM, and jobs started meanwhile wait until it ends. When cancelled() turns
        true while it waits, the body runs at once without the turn: check the cancel there."""
        service, holder = self._service, SimpleNamespace(owner=self.owner)
        with service._condition:
            service._plugin_waiters.append(holder)
        held = False
        try:
            while not held and not cancelled():
                with service._condition:
                    if not (service._plugin_waiters[0] is holder and service._plugin_job is None and service._plugin_idle()):
                        _request_yield(service._plugin_job)
                        service._condition.wait(timeout=1)
                        continue
                with service._mutation_lock:  # as a job starts: idle checked here stays idle
                    if service._plugin_job is None and service._plugin_idle():
                        service._plugin_job, held = holder, True
                        service._deps.controller.release_vram(service._state)
        finally:
            with service._condition:
                service._plugin_waiters.remove(holder)
                service._condition.notify_all()
        try:
            yield
        finally:
            if held:
                with service._condition:
                    service._plugin_job = None
                    service._condition.notify_all()

    def ensure_workspace(self, name: str, folder: str | os.PathLike, *, icon: str | None = None, rename: bool = False, create: bool = True) -> str | None:
        """Find or create a folder workspace. Set rename when the production gets its title.
        With create=False, update only an existing workspace and return None if absent.
        A single emoji overrides the plugin icon, an empty string resets it."""
        return self._service.plugin_folder_workspace(name, Path(folder).expanduser().resolve(), icon,
                                                     rename=rename, default_icon=self.workspace_icon, create=create)

    def web_session(self, workspace: str | None = None, *, required_models: Iterable[str] | None = None):
        """A WanGPSession whose tasks join the web UI's queue from any thread. With a workspace id, its generations record in that
        workspace without changing the gallery the user is viewing, as external agents' do. Passing required_models applies Deepy's
        download policy plus those online exceptions to this session. Omit it for an ordinary web queue session."""
        from shared.api import WanGPSession
        service = self._service
        session = WanGPSession(webui_state=service._state, console_output=False, console_isatty=False, webui_append=True)
        session._gradio_webui_context = {"load_queue": service.load_inline_queue}
        if required_models is not None:
            from shared.deepy.ui_settings import get_persisted_assistant_tool_ui_settings
            required = _required_models(required_models)
            session._deepy_download_settings = lambda: get_persisted_assistant_tool_ui_settings(service._deps.get_server_config())
            session._deepy_required_models = lambda: required
        if workspace is not None:
            service.workspaces.get(workspace)
            session._workspace_id, session._agent_context = workspace, f"plugin:{self.owner}"
        return session
