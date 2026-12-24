# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Opt-in, process-local rewind points for Deepy.

The session owns the one live KV cache and its usual parking snapshot. A
handle owns a position in a shared prompt and, at intervals, the non-KV
state needed to resume there. Remote points keep only message and transcript
boundaries. Session mutations run under the turn lock
or on its single inference worker. Releasing a handle never needs the GPU.
"""
from __future__ import annotations

import copy
import threading
import weakref
from array import array
from dataclasses import dataclass


DEFAULT_INTERVAL = 2048


@dataclass(frozen=True)
class PromptHeader:
    """Only the local system/tools snapshot in host RAM. Never retain a job, conversation or runtime here."""
    engine: tuple
    tokens: list[int]
    snapshot: dict
    signature: str
    window: int

    @classmethod
    def capture(cls, session, engine):
        if session.reset_base_snapshot is None or not session.reset_base_token_ids or not session.reset_base_signature:
            return None
        return cls(engine, list(session.reset_base_token_ids), session.reset_base_snapshot,
                   session.reset_base_signature, session.reset_base_context_window_tokens)

    def offer(self, session, engine):
        # The engine checks the rendered signature, token prefix and window before using this candidate.
        if self.engine == engine:
            session.reset_base_token_ids = list(self.tokens)
            session.reset_base_snapshot = self.snapshot
            session.reset_base_signature = self.signature
            session.reset_base_context_window_tokens = self.window


class PluginHeaders:
    """At most one idle system prompt per installed plugin. A running job takes its entry out."""
    def __init__(self, idle_seconds=600):
        self._idle_seconds = idle_seconds
        self._idle = {}
        self._lock = threading.Lock()

    def park(self, plugin_id, header):
        if not plugin_id or header is None:
            return
        timer = threading.Timer(self._idle_seconds, self._expire, args=(plugin_id,))
        timer.daemon = True
        with self._lock:
            if old := self._idle.get(plugin_id):
                old[1].cancel()
            self._idle[plugin_id] = (header, timer)
            timer.start()

    def _expire(self, plugin_id):
        with self._lock:
            entry = self._idle.get(plugin_id)
            if entry and entry[1] is threading.current_thread():
                del self._idle[plugin_id]

    def take(self, plugin_id):
        with self._lock:
            if entry := self._idle.pop(plugin_id, None):
                entry[1].cancel()
                return entry[0]
        return None

    def clear(self):
        with self._lock:
            for _, timer in self._idle.values():
                timer.cancel()
            self._idle.clear()


@dataclass
class _Anchor:
    offset: int
    state: dict | None


class _Prompt:
    def __init__(self, identity, session, remote):
        self.identity = identity
        self.remote = remote
        self.signature = "" if remote else session.rendered_system_prompt_signature
        self.window = 0 if remote else session.rendered_context_window_tokens
        self.tokens = []
        self.messages = []
        self.transcript = []
        self.anchors = weakref.WeakValueDictionary()

    def extends(self, identity, session, remote):
        return (identity == self.identity and remote == self.remote
                and (remote or (self.signature == session.rendered_system_prompt_signature
                                and self.window == session.rendered_context_window_tokens
                                and session.rendered_token_ids[:len(self.tokens)] == self.tokens))
                and session.messages[:len(self.messages)] == self.messages)

    def append(self, session):
        # Deepy replaces this list as the context grows. Borrow only the newest
        # list. Earlier handles address the same prefix by token count.
        if not self.remote:
            self.tokens = session.rendered_token_ids
        self.messages.extend(copy.deepcopy(session.messages[len(self.messages):]))
        # A held turn appends many blocks to a single assistant card. Its
        # changing display must not invalidate an identical KV prefix. Share
        # finished cards and blocks, copying only new or changed content.
        self.transcript = [_save_card(card, self.transcript[i] if i < len(self.transcript) else None)
                           for i, card in enumerate(session.chat_transcript)]

    def nearest(self, context_id, offset):
        return max((a for a in self.anchors.values() if a.offset <= offset and a.state and a.state["context_id"] == context_id),
                   key=lambda a: a.offset, default=None)

    def retain(self, snapshot):
        from shared.prompt_enhancer.qwen35_assistant_runtime import rewind_state_from_snapshot
        state = rewind_state_from_snapshot(snapshot)
        anchor = _Anchor(state["offset"], state)
        self.anchors[anchor.offset] = anchor
        return anchor

    def archive(self, *, keep_through=0):
        if not isinstance(self.tokens, array):
            self.tokens = array("I", self.tokens)
        for anchor in list(self.anchors.values()):
            if anchor.offset > keep_through:
                anchor.state = None


def _save_card(card, previous):
    if card == previous:
        return previous
    if not previous or not isinstance(card.get("blocks"), list):
        return copy.deepcopy(card)
    old = previous.get("blocks") or []
    saved = copy.deepcopy({k: v for k, v in card.items() if k != "blocks"})
    saved["blocks"] = [old[i] if i < len(old) and block == old[i] else copy.deepcopy(block)
                       for i, block in enumerate(card["blocks"])]
    return saved


def archive(session, *, keep_through=0):
    """Detach once, before a compaction, a trim or a change of branch."""
    ref = getattr(session, "checkpoint_prompt", None)
    if ref is not None:
        session.checkpoint_prompt = None
        source = ref()
        if source is not None:
            source.archive(keep_through=keep_through)


def discard_cached_states(session):
    """Keep rewind positions usable by replay, without retaining local model state through plugin handles."""
    for source in list(session.checkpoint_sources):
        source.archive()
    session.checkpoint_prompt = None
    if session.pending_context_rewind is not None:
        session.pending_context_rewind.state = session.pending_context_rewind.parked = None


@dataclass
class _Point:
    source: _Prompt
    anchor: _Anchor | None
    offset: int
    messages: int
    transcript: list
    rendered_messages: int
    interruption_notice: str
    interruption_history: list
    open_reply: bool


@dataclass
class PendingRewind:
    state: dict | None
    parked: dict | None
    point: weakref.ReferenceType


class ContextCheckpoint:
    """A reusable handle. release() drops this handle's claims on RAM immediately."""

    def __init__(self, point):
        self._point = point
        self.token_count = point.offset

    @property
    def released(self):
        return self._point is None

    def release(self):
        self._point = None

    def _for_job(self, owner, directory):
        # A queued job has its own claim. Releasing the caller's handle after
        # run() returns can't invalidate an already accepted request.
        point = self._point
        if point is None:
            raise RuntimeError("The Deepy checkpoint was released.")
        if point.source.identity[:2] != (owner, directory):
            raise ValueError("The Deepy checkpoint belongs to a different plugin or session folder.")
        return ContextCheckpoint(point)

    def __enter__(self):
        if self.released:
            raise RuntimeError("The Deepy checkpoint was released.")
        return self

    def __exit__(self, *exc):
        self.release()


def capture(session, identity, interval=DEFAULT_INTERVAL, *, open_reply=False, remote=False):
    if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
        raise ValueError("checkpoint_interval must be a positive token count.")
    if not (session.messages if remote else session.rendered_token_ids) or session.pending_action_replay is not None:
        raise RuntimeError("A Deepy checkpoint requires a completed context.")
    ref = session.checkpoint_prompt
    source = ref() if ref is not None else None
    if source is None or not source.extends(identity, session, remote):
        archive(session)
        source = _Prompt(identity, session, remote)
        if not remote:
            session.checkpoint_sources.add(source)
        session.checkpoint_prompt = weakref.ref(source)
    source.append(session)
    offset = len(source.tokens)
    snapshot = None if remote else session.runtime_snapshot
    anchor = None
    if snapshot and snapshot.get("sequence", {}).get("token_ids") == source.tokens:
        anchor = source.nearest(snapshot["context_id"], offset)
        if anchor is None or offset - anchor.offset >= interval:
            anchor = source.retain(snapshot)
    return ContextCheckpoint(_Point(source, anchor, offset, len(source.messages), source.transcript,
                                    0 if remote else session.rendered_messages_len, session.interruption_notice,
                                    copy.deepcopy(session.interruption_history), open_reply and not remote))


def rewind(session, identity, handle):
    """Restore the logical conversation now. Apply the KV operation at next GPU acquisition."""
    if not isinstance(handle, ContextCheckpoint):
        raise TypeError("Expected a Deepy ContextCheckpoint.")
    point = handle._point
    if point is None:
        raise RuntimeError("The Deepy checkpoint was released.")
    source = point.source
    if source.identity != identity:
        raise ValueError("The Deepy checkpoint belongs to a different plugin, conversation or engine.")
    tokens = list(source.tokens[:point.offset])
    # Never retain KV pages on the handle. Transfer the session's current
    # snapshot to the pending operation only if its prefix is still usable.
    current = session.runtime_snapshot
    if session.pending_context_rewind is not None:
        current = session.pending_context_rewind.parked
    anchor = source.nearest(current["context_id"], point.offset) if current else point.anchor
    state = anchor.state if anchor else None
    if not state or not current or current.get("context_id") != state["context_id"]:
        current = None
    if session.checkpoint_prompt is not None:
        same = session.checkpoint_prompt() is source
        if not same or len(source.tokens) > point.offset or len(source.messages) > point.messages:
            archive(session, keep_through=point.offset if same else 0)
    session.messages = copy.deepcopy(source.messages[:point.messages])
    session.chat_transcript = copy.deepcopy(point.transcript)
    session.chat_revision += 1
    session.chat_html = ""
    session.chat_stats = None
    session.chat_stats_signature = ""
    session.chat_status = None
    session.rendered_token_ids = tokens
    session.rendered_messages_len = point.rendered_messages
    session.rendered_context_window_tokens = source.window
    session.rendered_system_prompt_signature = source.signature
    session.interruption_notice = point.interruption_notice
    session.interruption_history = copy.deepcopy(point.interruption_history)
    if point.open_reply:
        # A prompt checkpoint includes the assistant generation header. Close
        # it with the normal steering suffix on resume, never a partial tool call.
        from .engine import build_interruption_notice
        session.interruption_notice = build_interruption_notice("", "steered")
        session.messages.append({"role": "assistant", "content": session.interruption_notice})
    session.runtime_status_note = session.runtime_status_signature = session.pending_replay_reason = ""
    session.clock_note_at = None
    session.pending_action_replay = None
    session.pending_action_replay_messages = []
    session.pending_action_replay_transcript = []
    session.runtime_snapshot = None
    # Provider threads may already contain the discarded future. The next request
    # restores the retained prefix once through the normal history mechanism.
    if source.remote:
        session.remote.close()
        session.pending_context_rewind = None
    else:
        session.pending_context_rewind = PendingRewind(state, current, weakref.ref(point))


def restore(engine):
    """Run on the inference worker, using the normal GPU lease and prefill accounting."""
    session, runtime = engine.session, engine.runtime
    pending = session.pending_context_rewind
    state, parked = pending.state, pending.parked
    target = session.rendered_token_ids
    offset = state["offset"] if state else 0
    mode = "prompt"
    if state and runtime.restore_checkpoint_prefix(state, parked, target[:offset]):
        mode = "prefix"
        if offset < len(target):
            engine._run_prefill_call(len(target) - offset, lambda: runtime.extend_context(target))
            mode = "suffix"
    else:
        engine._run_prefill_call(len(target), lambda: runtime.prime_context(target), rebuilds_conversation=True)
    if runtime._get_active_sequence().token_ids != target:
        raise RuntimeError("Deepy could not restore the exact checkpoint prompt.")
    # Keep the ordinary turn-start rollback contract, including cancellation
    # immediately after a rewind. Unchanged KV pages are shared on the CPU.
    session.runtime_snapshot = runtime.snapshot_context(previous=parked if mode != "prompt" else None)
    point = pending.point()
    if point is not None and mode == "prompt" and session.runtime_snapshot is not None:
        # Reconstitute a live anchor once. A repeated rewind to this handle
        # (or a later offset in this archive) can use the new KV generation.
        point.anchor = point.source.retain(session.runtime_snapshot)
        session.checkpoint_prompt = weakref.ref(point.source)
    if session.current_turn is not None:
        session.current_turn["runtime_snapshot"] = session.runtime_snapshot
    session.pending_context_rewind = None
    engine._log(f"Deepy checkpoint restored via {mode} ({len(target):,} tokens).")
    return mode
