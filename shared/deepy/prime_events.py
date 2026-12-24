# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Session-local Prime reports. Producers never run a chat turn or wait for one."""
import textwrap
import threading
import time
import traceback
from uuid import uuid4

from shared.utils.generation_estimate import generation_status, reset_progress, status_text
from shared.utils.generation_state import generation_clock


def signal_task(gen, task, status):
    """Called under the media queue lock. Keep the start even for subscriptions made mid-task."""
    now = generation_clock(gen)
    if status == "started":
        task["_api_started_at"] = now
        gen["progress_phase"] = ("", -1)
        gen.pop("phase_progress_units", None)
        reset_progress(gen)
    listener = gen.get("prime_task_listener")
    if listener is not None:
        listener.task_event(task, status, now)


class PrimeEvents:
    EVENTS = ("timer", "job_started", "job_overdue", "job_completed", "job_failed", "job_cancelled", "job_finished", "queue_empty")
    SHOWN = {"timer": "Timer", "job_started": "When a task starts", "job_overdue": "When a task has run for {seconds} s", "job_completed": "When a task is completed", "job_failed": "When a task fails",
             "job_cancelled": "When a task is cancelled", "job_finished": "When a task ends", "queue_empty": "When the queue is empty"}

    def __init__(self, queue, service):
        self.queue = queue
        self.service = service
        self.gen = queue.api._state["gen"]
        self.epoch = queue.session.chat_epoch
        self.condition = threading.Condition()
        self.subscriptions = {}
        self.pending = {}
        self.running = False
        self.closed = False

    @classmethod
    def actions(cls, action_def):
        identifier = {"type": "string", "minLength": 1}
        subscribe = action_def(
            "Schedule a callback on a timer or job event in this chat. "
            'To watch a new generation, submit with top-level queue="next", then subscribe with its queue_id from queue_ids. '
            "Use timer for wall time from now or job_overdue for active time from task start, excluding pauses. Only these two require seconds. "
            "For an explicit request to stop a task after N active seconds, use job_overdue with seconds=N and allow_cancel=true. "
            "Job events can watch a queue_id from list_queue, a Prime job_id (one event per batch task) or any task in this workspace. "
            "job_finished includes all outcomes. One shot by default. Busy turns defer and combine reports.",
            {"event": {"type": "string", "enum": list(cls.EVENTS)}, "seconds": {"type": "integer", "minimum": 1, "maximum": 86400 * 30},
             "queue_id": identifier, "job_id": identifier, "repeat": {"type": "boolean", "default": False},
             "allow_cancel": {"type": "boolean", "default": False,
                              "description": "Only for an explicit request to stop one watched job if overdue. Lets Prime call cancel_queue_task on that task when woken. Leave false for warnings."},
             "instruction": {"type": "string", "minLength": 1, "maxLength": 600,
                             "description": "What to report or do on this event. Mention cancellation or sending a notification only if requested."}},
            ["event", "instruction"])
        subscribe["example"] = {"action": "subscribe", "arguments": {"event": "timer", "seconds": 300, "repeat": True, "instruction": "Report queue progress."}}
        return {"subscribe": subscribe, "list_subscriptions": action_def("List live reports and pending occurrences in this chat."),
                "unsubscribe": action_def("Stop a report and discard its pending occurrences by subscription_id or 'all'.", {"subscription_id": identifier}, ["subscription_id"])}

    def call(self, action, args, jobs):
        if action != "subscribe":
            with self.condition:
                if action == "list_subscriptions":
                    return {"subscriptions": [dict(item["args"], subscription_id=key, pending=self.pending.get(key, {}).get("count", 0))
                                              for key, item in self.subscriptions.items()]}
                key = args["subscription_id"]
                if key != "all" and key not in self.subscriptions:
                    raise ValueError("No such subscription in this chat.")
                keys = list(self.subscriptions) if key == "all" else [key]
                for key in keys:
                    self._remove(key)
                self.condition.notify()
                return {"status": "unsubscribed", "count": len(keys)}

        event = args["event"]
        if not args["instruction"].strip():
            raise ValueError("Provide a short reporting instruction.")
        if ("seconds" in args) != (event in ("timer", "job_overdue")):
            raise ValueError("Provide seconds only for timer or job_overdue. Both require it.")
        if ("queue_id" in args and "job_id" in args) or (not event.startswith("job_") and ("queue_id" in args or "job_id" in args)):
            raise ValueError("Only job events accept a queue_id or a job_id. Use at most one.")
        clients = None
        if "job_id" in args:
            record = jobs.get(args["job_id"])
            clients = set(getattr(getattr(record, "job", None), "webui_client_ids", ()))
            if not clients or record.done:
                raise ValueError("Expected a live Prime media job_id. Use get_job for a finished job.")
        if args.get("allow_cancel") and (event != "job_overdue" or not ("queue_id" in args or clients and len(clients) == 1)):
            raise ValueError("allow_cancel requires job_overdue for one specific queue_id or single-task job_id.")
        key = uuid4().hex[:12]
        with self.queue.api._queue_lock(), self.condition:
            if self.closed:
                raise ValueError("This conversation has ended.")
            if len(self.subscriptions) >= 32:
                raise ValueError("Stop an existing report first (32 active subscriptions).")
            active = self.gen.get("api_active_queue_task")
            if "queue_id" in args and not any(task.get("_api_queue_id") == args["queue_id"] and self.queue.visible(task) for task in self.gen["queue"]):
                raise ValueError("Unknown or finished queue_id in this workspace. Refresh list_queue.")
            self.subscriptions[key] = item = {"args": dict(args), "clients": clients, "due": None}
            if event == "timer":
                item["due"] = time.monotonic() + args["seconds"]
            elif active and self.queue.visible(active) and self._matches(item, active):
                self._start(key, item, active, generation_clock(self.gen))
            self.gen["prime_task_listener"] = self
            if not self.running:
                self.running = True
                threading.Thread(target=self._run, name="Deepy event reports", daemon=True).start()
            self.condition.notify()
        return {"status": "subscribed", "subscription_id": key, **args,
                "info": "Finish the turn once scheduled. The event calls you back. Do not sleep or poll."}

    @staticmethod
    def _matches(item, task):
        args = item["args"]
        return (("queue_id" not in args or task.get("_api_queue_id") == args["queue_id"])
                and (item["clients"] is None or task.get("params", {}).get("client_id") in item["clients"]))

    @staticmethod
    def _details(task, now):
        return {"queue_id": task.setdefault("_api_queue_id", uuid4().hex),
                "model": str(task.get("params", {}).get("model_type", ""))[:100],
                "elapsed_s": round(now - task.get("_api_started_at", now), 1)}

    def _start(self, key, item, task, now):
        args = item["args"]
        if args["event"] == "job_started":
            self._fire(key, self._details(task, now))
        elif args["event"] == "job_overdue":
            item["due"] = task.get("_api_started_at", now) + args["seconds"]
            item["watch"] = task.setdefault("_api_queue_id", uuid4().hex)

    def removed(self, tasks):
        """A waiting task left the queue without a worker start or finish."""
        now = generation_clock(self.gen)
        pending = [task for task in tasks if self.queue.visible(task) and task is not self.gen.get("api_active_queue_task")]
        for task in pending:
            self.task_event(task, "cancelled", now, check_empty=task is pending[-1])

    def task_event(self, task, status, now, *, check_empty=True):
        if not self.queue.visible(task):
            return
        # Never take a host, assistant or queue lock inside this condition.
        with self.condition:
            for key, item in list(self.subscriptions.items()):
                args = item["args"]
                event = args["event"]
                if event == "queue_empty" and check_empty and status != "started" and not any(self.queue.visible(t) for t in self.gen["queue"]):
                    self._fire(key, {})
                if not event.startswith("job_") or not self._matches(item, task):
                    continue
                if status == "started":
                    self._start(key, item, task, now)
                    continue
                if event in ("job_finished", "job_" + status):
                    self._fire(key, dict(self._details(task, now), outcome=status))
                if event == "job_overdue" and item.get("watch") == task.get("_api_queue_id"):
                    item["due"] = None
                    if key in self.pending:
                        self.pending[key]["outcome"] = status
                if item["clients"] is not None:
                    item["clients"].discard(task.get("params", {}).get("client_id"))
                if "queue_id" in args or item["clients"] == set():
                    if key in self.pending:
                        item["finished"] = True
                    else:
                        self._remove(key)
            self.condition.notify()

    def _fire(self, key, details, count=1):
        item = self.subscriptions[key]
        if item.get("finished"):
            return
        self.pending[key] = {**details, "count": self.pending.get(key, {}).get("count", 0) + count}
        if not item["args"].get("repeat"):
            item["finished"] = True

    def _remove(self, key):
        self.subscriptions.pop(key, None)
        self.pending.pop(key, None)

    def take(self):
        with self.condition:
            batch = []
            for key, details in self.pending.items():
                item = self.subscriptions[key]
                batch.append({**item["args"], **details})
                if item.get("finished"):
                    del self.subscriptions[key]
            self.pending.clear()
            return batch

    def _tick(self, now):
        active = generation_clock(self.gen)
        delay = None
        for key, item in self.subscriptions.items():
            due = item["due"]
            if due is None:
                continue
            args = item["args"]
            remaining = due - (now if args["event"] == "timer" else active)
            if remaining > 0:
                delay = remaining if delay is None else min(delay, remaining)
                continue
            item["due"] = None
            if args["event"] == "timer":
                ticks = 1
                if args.get("repeat"):
                    ticks += int((now - due) // args["seconds"])
                    item["due"] = due + ticks * args["seconds"]
                self._fire(key, {}, ticks)
            else:
                task = self.gen.get("api_active_queue_task")
                if task and task.get("_api_queue_id") == item["watch"]:
                    self._fire(key, dict(self._details(task, active), progress=status_text(generation_status(self.gen, task))))
        return delay

    def _shown(self, now):
        """The reports to come, for the user."""
        for key, item in self.subscriptions.items():
            args = item["args"]
            timer = args["event"] == "timer" and item["due"] is not None
            waits = "Waits until Deepy is free" if key in self.pending else self.SHOWN[args["event"]].format(**args) + (", each time" if args.get("repeat") else "")
            yield {"title": textwrap.shorten(args["instruction"], 120, placeholder="…"), "due_at": round(time.time() + item["due"] - now) if timer else None, "waits": waits}

    def _run(self):
        while True:
            with self.condition:
                if not self.subscriptions or self.closed:
                    self.service.show_pending(self, [])
                    self.running = False
                    if self.gen.get("prime_task_listener") is self:
                        self.gen.pop("prime_task_listener", None)
                    return
                now = time.monotonic()
                delay = self._tick(now)
                self.service.show_pending(self, list(self._shown(now)))
                if not self.pending:
                    self.condition.wait(None if delay is None else max(.1, delay))
                    continue
            try:
                if self.service.offer_event_report(self):
                    continue
            except Exception:
                traceback.print_exc()
                self.close()
                continue
            with self.condition:
                self.condition.wait(.5)  # only while reports are due and the assistant is busy

    def close(self):
        with self.condition:
            self.closed = True
            self.subscriptions.clear()
            self.pending.clear()
            self.condition.notify()
