# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Prime's view of the media queue. A queue ID always names one live task."""
import time
from contextvars import ContextVar
from functools import partial
from uuid import uuid4


class PrimeQueue:
    def __init__(self, api, session, service, finished_job=None):
        self.api = api
        self.session = session
        self.service = service
        self.finished_job = finished_job  # a job's result for its callback, None while it runs
        self.placement = ContextVar("prime_queue_placement", default=None)
        self.events = self.continuations = None
        if service is not None:
            from shared.deepy.continuations import Continuations
            from shared.deepy.prime_events import PrimeEvents
            self.events = PrimeEvents(self, service)
            self.continuations = Continuations(self, service)

    @property
    def suspended(self):
        summon = self.session.active_summon
        if summon and summon.gen.get("deepy_summon") is summon:
            return summon

    @property
    def reporting(self):
        return bool((self.session.current_turn or {}).get("event_report"))

    @property
    def report_actions(self):
        names = ("list_queue", "list_subscriptions", "get_job", "notify")
        if self.report_cancel_id:
            return (*names, "cancel_queue_task")
        return names

    @property
    def report_cancel_id(self):
        # A late event must never authorize the new occupant of the queue.
        key = (self.session.current_turn or {}).get("event_cancel_id")
        summon = self.suspended
        if key and summon and not summon.cancelled and key == summon.queue_id and self.visible(summon.task):
            return key

    def submit(self, queue, execute):
        summon = self.suspended
        if self.reporting:
            raise ValueError("An automatic report cannot submit media.")
        if queue == "replace" and (not summon or summon.cancelled or not self.visible(summon.task)):
            raise ValueError("No matching suspended generation to replace. Nothing was submitted.")
        if queue is None and summon:
            queue = "next"
        token = self.placement.set(queue)
        try:
            return execute()
        finally:
            self.placement.reset(token)

    def continue_after(self, records, then):
        """False when these jobs are all finished: nothing to wait for."""
        if records:
            self.continuations.check()
            self.continuations.add({record.job_id: partial(self.finished_job, record) for record in records}, then)
        return bool(records)

    def visible(self, task):
        return task.get("workspace_id") == getattr(self.api, "_workspace_id", None)

    @staticmethod
    def completed(record):
        # The media worker can finish before the MCP thread publishes its result.
        from shared.mcp.server import _compact_job_snapshot
        try:
            record.wait(timeout=5)
        except TimeoutError:
            return {"status": "finishing", "job_id": record.job_id, "info": "Check get_job for the result. Do not resubmit."}
        return _compact_job_snapshot(record.snapshot(event_limit=0))

    def admission(self, record, interrupted):
        job = record.job
        gen = self.api._state["gen"]
        clients = set(job.webui_client_ids)
        deadline = time.monotonic() + 30
        while not job.queue_admission.wait(.2):
            if interrupted() or time.monotonic() >= deadline:
                return {"status": "submitted", "job_id": record.job_id, "info": "Admission pending. Check get_job. Do not resubmit."}
        if job.done:
            return self.completed(record)
        reposition = job.queue_placement == "next" and not self.suspended and not getattr(job, "_prime_positioned", False)
        with self.api._queue_lock():
            queue = gen["queue"]
            rows = [t for t in queue if self.visible(t) and t.get("params", {}).get("client_id") in clients]
            ids = [t.setdefault("_api_queue_id", uuid4().hex) for t in rows]
            # Outside a summon regular priority admission is FIFO. Put the new
            # batch first among the waiting tasks, preserving its internal order.
            if reposition:
                slots = [i for i, t in enumerate(queue) if self.visible(t) and t is not gen.get("api_active_queue_task")]
                tasks = sorted((queue[i] for i in slots), key=lambda t: t.get("_api_queue_id") not in ids)
                for i, task in zip(slots, tasks):
                    queue[i] = task
        if reposition:
            self.api._ensure_runtime().module.update_global_queue_ref(queue)
            self.changed()
        job._prime_positioned = True
        return {"status": "queued", "queue": job.queue_placement, "job_id": record.job_id, "queue_ids": ids,
                "info": "Accepted without cancelling any task. Do not wait or submit again." + (f' If this request needs more work once it finishes, call wangp_session(action="continue_after", '
                        f'arguments={{"job_ids":["{record.job_id}"],"then":"what remains"}}): WanGP calls you back with the result.' if self.continuations else "")}

    def snapshot(self):
        snapshot = self.api.list_queue(current_workspace=True)
        summon = self.suspended
        for task in snapshot["tasks"]:
            for key in ("workspace_id", "client_id", "task_id", "mcp_agent_id"):
                task.pop(key, None)
            if summon and task["queue_id"] == summon.queue_id:
                task["status"] = "suspended" if not summon.cancelled else "cancelling"
        return snapshot

    def cancel(self, queue_id):
        summon = self.suspended
        if self.reporting and (not summon or queue_id != self.report_cancel_id):
            raise ValueError("Only the specific suspended job authorized for this event can be cancelled.")
        if summon and queue_id == summon.queue_id and self.visible(summon.task):
            return summon.cancel({"arguments": {"queue_id": queue_id}})
        result = self.api.cancel_queue_task(queue_id, waiting_only=True)
        self.changed()
        return result

    def move(self, queue_id, destination, before_queue_id=None):
        if (destination == "before") != bool(before_queue_id) or queue_id == before_queue_id:
            raise ValueError("Only 'before' requires before_queue_id, a different waiting task in this workspace.")
        gen = self.api._state["gen"]
        with self.api._queue_lock():
            queue = gen["queue"]
            waiting = [i for i, task in enumerate(queue) if task is not gen.get("api_active_queue_task") and self.visible(task)]
            tasks = [queue[i] for i in waiting]
            def index(key):
                for i, task in enumerate(tasks):
                    if task.get("_api_queue_id") == key:
                        return i
                raise ValueError("Task is no longer waiting in this workspace. Refresh list_queue.")
            task = tasks.pop(index(queue_id))
            target = index(before_queue_id) if destination == "before" else 0 if destination == "next" else len(tasks)
            tasks.insert(target, task)
            # Keep the running task and every other workspace's slots untouched.
            for i, item in zip(waiting, tasks):
                queue[i] = item
        self.api._ensure_runtime().module.update_global_queue_ref(queue)
        self.changed()
        return {"status": "moved", "queue_id": queue_id, "waiting_position": target + 1}

    def changed(self):
        if hasattr(self.service, "host_changed"):
            self.service.host_changed()
