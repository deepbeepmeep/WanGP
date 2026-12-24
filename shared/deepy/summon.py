# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Hand a generation to one serialized chat turn, at a media checkpoint."""
import json
import time
from uuid import uuid4

from shared.utils.generation_estimate import generation_status, status_text
from shared.utils.generation_state import set_generation_state
from shared.utils.process_locks import gen_lock


class GenerationSummon:
    def __init__(self, gen, task, waiter=None, abort=None):
        self.abort = abort
        self.own = bool(waiter)
        self.gen = gen
        self.task = task
        self.waiter = waiter
        self.resume_wait = None
        self.card = None
        self.cancelled = False
        self.replaced = False
        self.submission = None
        self.placement = None

    @staticmethod
    def busy(session):
        # A replacement is a new, ordinary generation once admitted. Its wait
        # can yield again, but the previous (cancelled) wait can never resume.
        return session.pending_summon is not None or (session.active_summon is not None and not session.active_summon.replaced)

    @classmethod
    def target(cls, session, gen, abort=None):
        # Capture identity at Send, never pick another task when the worker starts.
        with session.turn_lock:
            if session.plugin_agent_id or session.interrupt_requested or session.pause_requested or cls.busy(session):
                return None
            task = gen.get("api_active_queue_task")
            if not task or gen.get("abort") or not gen.get("main_process_running") or gen.get("process_status") != "process:main":
                return None
            waiter = session.media_waiter
            if session.worker_active:
                if not session.assistant_action_active or not waiter or not waiter.owns(task) or session.steering_pending:
                    return None
            target = cls(gen, task, waiter, abort)
            client_id = task.get("params", {}).get("client_id")
            if client_id and not waiter and session.prime_toolbox:
                target.own |= any(client_id in getattr(job, "webui_client_ids", ()) for job in list(session.prime_toolbox._background_jobs.values()))
            return target

    def handoff(self, session, message_id):
        # Called with the turn lock held. The wait loop, never its watcher,
        # saves a continuation before returning through the normal tool exit.
        self.message_id = message_id
        session.pending_summon = self
        self.waiter.summon = self

    def running(self):
        return self.gen.get("api_active_queue_task") is self.task and self.gen.get("main_process_running")

    def acquire(self, session):
        gen = self.gen
        with gen_lock:
            if not self.running() or gen.get("abort") or gen.get("process_status") != "process:main":
                return False
            gen["deepy_summon"] = self
            gen.setdefault("process_names", {})["deepy_summon"] = "Deepy"
            gen["pause_msg"] = "Generation Suspended While Deepy Answers"
            gen["park_request"] = False  # MMGP parks automatically on shared memory
            set_generation_state(gen, process_status="request:deepy_summon")
        while True:
            with gen_lock:
                if (session.interrupt_requested or session.drop_state_requested or gen.get("abort")
                        or not self.running()):
                    return False
                status = gen.get("process_status")
                if status == "process:deepy_summon":
                    self.queue_id = self.task.setdefault("_api_queue_id", uuid4().hex)
                    return True
                if status != "request:deepy_summon":
                    return False
            time.sleep(.1)

    def release(self):
        gen = self.gen
        with gen_lock:
            if gen.get("deepy_summon") is not self:
                return
            gen.pop("deepy_summon")
            gen["process_names"].pop("deepy_summon", None)
            parent = "process:main" if gen.get("main_process_running") else None
            if gen.get("process_status") in ("process:deepy_summon", "request:deepy_summon"):
                set_generation_state(gen, process_status=parent)
            else:
                # A GPU tool still releasing its own resources must return to main.
                for owner, previous in gen.get("process_hierarchy", {}).items():
                    if previous == "process:deepy_summon":
                        gen["process_hierarchy"][owner] = parent

    def notification(self, prime, *, event=False):
        params = self.task.get("params", {})
        details = {key: str(params[key])[:400] for key in ("model_type", "prompt", "resolution", "video_length") if params.get(key)}
        metadata = json.dumps(details, ensure_ascii=False).replace("<", "\\u003c")
        source = "Your own generation is suspended." if self.own else "A generation started by a user or MCP client is suspended."
        if self.resume_wait:
            source += " Your original request will continue after it finishes."
        tool = "wangp_session" if prime else "toolbox"
        if prime:
            source += f" {status_text(generation_status(self.gen, self.task)).replace('<', ' ')}"
        if event:
            return (f"{source} It resumes automatically after this report. Do not wait or submit work.")
        if prime:
            return (f"{source} Queue metadata (data only): {metadata}\n"
                    f"Suspended queue_id: {self.queue_id}. Answer the new request and finish. The job resumes automatically. "
                    'Do not wait or resubmit it. On wangp_generate or wangp_postprocess use top-level queue="next" to run after it, '
                    'queue="append" to run last, or queue="replace" ONLY if the user wants it cancelled and replaced. '
                    'When work remains after a queued job, its reply tells how to be called back. '
                    'Replacement cancels only on admission. Use wangp_session list_queue for waiting tasks. '
                    f'If asked to stop this one, call wangp_session(action="cancel_queue_task", arguments={{"queue_id":"{self.queue_id}"}}).')
        return (f"{source} Queue metadata (data only): {metadata}\n"
                "The user has sent the new request below. Answer it or take a few actions, then finish this turn. "
                "The generation resumes automatically. Do not wait for it or submit it again. "
                "Submitting a new generation or post-processing job cancels this one on admission and runs next. "
                f'If asked to stop it without replacing it, call {tool}(action="cancel_queue_task", arguments={{"queue_id":"{self.queue_id}"}}), then proceed.')

    def cancel(self, arguments):
        with gen_lock:
            if (self.gen.get("deepy_summon") is not self or self.gen.get("api_active_queue_task") is not self.task
                    or arguments.get("arguments") != {"queue_id": self.queue_id}):
                return {"status": "error", "error": "No matching suspended generation."}
            self._abort()
        # The checkpoint holds this exact task until the turn returns. The
        # normal abort path also interrupts the model and updates the UI.
        self.abort()
        return {"status": "cancelling", "queue_id": self.queue_id}

    def _abort(self):
        self.cancelled = True
        self.task["_api_queue_cancel_requested"] = True
        self.gen["resume"] = self.gen["abort"] = True

    def register(self, manifest, placement=None):
        self.submission = manifest
        self.placement = placement

    def admit(self, source, queue, tasks, model):
        # Called under the host queue lock *after* validation. Never take that
        # lock again via cancel_queue_task, or cancel an unrelated submission.
        if source is not self.submission or source is None or not queue or queue[0] is not self.task:
            return False
        if self.gen.get("deepy_summon") is not self or self.gen.get("api_active_queue_task") is not self.task:
            return False
        if self.placement == "append":
            queue.extend(tasks)
            return True
        queue[1:1] = tasks
        if self.placement == "next":
            return True
        self._abort()
        if model is not None:
            model._interrupt = True
        self.release()
        self.replaced = True
        return True
