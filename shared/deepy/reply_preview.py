# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One provisional result of a waiting plugin tool. Only the inference worker touches the live sequence."""
import contextvars
import threading
import time
from collections import deque

from tqdm import tqdm

worker = contextvars.ContextVar("deepy_reply_preview", default=None)
TOKEN_LIMIT = 256  # leave room for the last batch of MTP tokens as well


class Candidate:
    def __init__(self, value, wake, prepare_audio=None):
        self.value = value
        self.wake = wake
        self.cancelled = threading.Event()
        self.cancelled_at = None
        self.confirmed = False
        self.prepare_audio = prepare_audio
        self.audio = None
        self.timing = {}  # numbers only, safe to retain until the plugin reports this reply's timings
        self.expires = time.monotonic() + 1.25

    def cancel(self):
        if self.cancelled_at is None:
            self.cancelled_at = time.perf_counter()
        self.cancelled.set()
        self.wake.set()

    def expired(self):
        return self.cancelled.is_set() or time.monotonic() >= self.expires


class ReplyPreview:
    """A single slot, scoped to one outstanding tool call. Never queue a belated prediction."""
    def __init__(self):
        self._lock = threading.Lock()
        self._wake = None
        self._candidate = None

    @property
    def waiting(self):
        return self._wake is not None

    def offer(self, value, *, prepare_audio=None):
        with self._lock:
            if self._wake is None:
                return None
            if self._candidate is not None:
                self._candidate.cancel()
            self._candidate = Candidate(value, self._wake, prepare_audio)
            self._wake.set()
            return self._candidate

    def cancel(self):
        with self._lock:
            if self._candidate is not None:
                self._candidate.cancel()

    def wait(self, future):
        prepare = worker.get()
        if prepare is None:
            return
        wake = threading.Event()
        with self._lock:
            self._wake = wake
        future.add_done_callback(lambda _: wake.set())
        try:
            while not future.done():
                wake.wait()
                with self._lock:
                    wake.clear()
                    candidate = self._candidate
                if candidate is not None and not future.done() and not candidate.expired():
                    try:
                        prepare(candidate, future)
                    except Exception as exc:
                        # The actual RPC is still pending. Never convert a missed optimization into a failed tool.
                        tqdm.write(f"[Deepy] Skipping speculative reply: {exc}")
        finally:
            with self._lock:
                self._wake = self._candidate = None


class Draft:
    """Borrow the exact checkpoint immediately before the tool result. No tentative messages,
    stream events, pending action saves or tool dispatches enter the conversation."""

    def __init__(self, engine, tool_name, sampling, runtime_update=None):
        self.engine = engine
        self.tool_name = tool_name
        self.sampling = sampling
        self.runtime_update = runtime_update
        self.actions = deque()
        self._release()

    def _release(self):
        self.prompt = self.base = self.point = self.sampling_state = self.candidate = self.suffix = self.audio = None

    def prepare(self, candidate, future):
        engine = self.engine
        session = engine.session
        base = session.runtime_snapshot
        if (engine.runtime is None or not base or session.pending_context_rewind is not None
                or base["sequence"]["token_ids"] != session.rendered_token_ids):
            return

        def cancelled():
            return (candidate.expired() or session.interrupt_requested or session.pause_requested
                    or session.steering_pending or session.drop_state_requested)

        def finished():
            return future.done() or cancelled()

        if finished():
            return
        started = time.perf_counter()
        try:
            runtime = engine._acquire_runtime()
            seq = runtime._get_active_sequence()
            if (finished() or seq is None or seq._assistant_context_id != base["context_id"]
                    or seq.token_ids != session.rendered_token_ids or seq.block_table != base["sequence"]["block_table"]):
                return
            value = candidate.value if self.runtime_update is None else dict(candidate.value, runtime_update=self.runtime_update)
            suffix = engine._preview_suffix(self.tool_name, value)
            if not suffix or finished():
                return
            self.base = base
            self.point = runtime.snapshot_rewind_state(context_snapshot=base)
            self.sampling_state = runtime.snapshot_action_replay_state()
            self.candidate = candidate
            self.suffix = suffix
            keep = False
            try:
                runtime.append_suffix(suffix)
                self.prompt = runtime.snapshot_context(previous=base)
                if self.prompt is None or self.prompt["context_id"] != base["context_id"]:
                    return
                limit = len(self.prompt["sequence"]["token_ids"]) + TOKEN_LIMIT

                def stop_decoding():
                    return finished() or len(seq.token_ids) >= limit

                phase = "thought" if engine.thinking_enabled else "statement"
                # Stop at the first complete action. The usual loop alone interprets the text.
                while not stop_decoding():
                    result = runtime.generate_action(phase=phase, continuing_response=bool(self.actions),
                                                     pause_requested=stop_decoding, **self.sampling)
                    self.actions.append(result)
                    if result.stop_reason == "thought_complete":
                        phase = "statement"
                    elif result.stop_reason == "tool_start":
                        phase = "tool"
                    else:
                        break
                candidate.timing.update(tokens=sum(a.token_count for a in self.actions), seconds=time.perf_counter() - started)
                if (candidate.prepare_audio is not None and not finished() and self.actions
                        and self.actions[-1].stop_reason == "tool_call"):
                    # The plugin may synthesize privately on this worker. Only the normal turn loop
                    # validates and dispatches calls, and only accept() can make the audio available.
                    try:
                        calls = engine.tool_box.extract_tool_calls(self.actions[-1].raw_text)
                        self.audio = candidate.prepare_audio(calls, finished, candidate.timing)
                    except Exception as exc:
                        engine._log(f"Skipping speculative audio: {exc}")
                if not finished():
                    candidate.wake.wait(max(0., candidate.expires - time.monotonic()))
                keep = (future.done() and not cancelled() and candidate.confirmed
                        and seq is runtime._get_active_sequence() and seq._assistant_context_id == base["context_id"])
            finally:
                if not keep:
                    self.rewind()
        finally:
            candidate.prepare_audio = None
            if self.prompt is None and engine._gpu_acquired:
                engine._pause_runtime(pause_reason="light_job", preserve_session_snapshot=True)

    def rewind(self):
        runtime = self.engine.runtime
        before = time.perf_counter()
        if self.candidate.cancelled_at is not None:
            self.candidate.timing["cancel_wait"] = before - self.candidate.cancelled_at
        try:
            try:
                restored = runtime.restore_checkpoint_prefix(self.point, self.base, self.point["token_ids"])
            except (RuntimeError, ValueError, KeyError):
                restored = False
            if not restored:
                runtime.restore_snapshot(self.base)
            runtime.restore_action_replay_state(self.sampling_state)
            elapsed = time.perf_counter() - before
            self.candidate.timing["rewind"] = elapsed
            self.engine._log(f"Deepy discarded draft ({sum(a.token_count for a in self.actions)} tokens), rewind {elapsed*1000:.1f} ms.")
        finally:
            self.actions.clear()
            self._release()

    def accept(self):
        if self.prompt is None:
            return False
        engine, session = self.engine, self.engine.session
        # Compare the inputs to append_suffix. It joins duplicate end-of-turn tokens at the seam.
        if (self.candidate.cancelled.is_set() or session.interrupt_requested or session.steering_pending
                or session.drop_state_requested or session.pending_context_rewind is not None
                or session.pause_requested or not engine._can_append_pending_tool_suffix()
                or session.rendered_token_ids != self.base["sequence"]["token_ids"]
                or engine._tool_suffix() != self.suffix):
            self.rewind()
            return False
        engine._log(f"Deepy accepted draft ({sum(a.token_count for a in self.actions)} tokens).")
        engine._record_live_context("Confirmed tool prompt.", snapshot=self.prompt)
        self.candidate.timing["accepted"] = True
        self.candidate.audio = self.audio
        self._release()
        return True
