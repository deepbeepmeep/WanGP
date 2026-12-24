# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Requests that go on by themselves once the jobs they queued without waiting are finished. Kept in memory, for one conversation."""
import json
import textwrap
import threading
import time
import traceback

MAX_DEPTH = 8  # callbacks for one user message
POLL_S = .5  # only while such a job is pending


class Continuations:
    def __init__(self, queue, service):
        self.queue = queue
        self.service = service
        self.epoch = queue.session.chat_epoch
        self.condition = threading.Condition()
        self.pending = {}  # by the turn that queued the jobs
        self.running = False
        self.closed = False

    def check(self):
        turn = self.queue.session.current_turn or {}
        if turn.get("continuation", {}).get("depth", 0) >= MAX_DEPTH:
            raise ValueError(f"This request was already continued {MAX_DEPTH} times. Tell the user what remains to do.")

    def add(self, jobs, then=""):
        """jobs maps an id to its poll(): None while the job is pending, then its result. The last `then` of a turn applies to all its jobs."""
        turn = self.queue.session.current_turn
        origin = turn.get("continuation") or {"request": turn["user_text"], "depth": 0}
        with self.condition:
            if self.closed:
                return
            item = self.pending.setdefault(turn["user_message_id"], {"request": origin["request"], "depth": origin["depth"] + 1, "then": "", "jobs": {}, "results": {}})
            item["jobs"].update({key: poll for key, poll in jobs.items() if key not in item["results"]})
            item["then"] = then.strip() or item["then"]
            if not self.running:
                self.running = True
                threading.Thread(target=self._run, name="Deepy continuations", daemon=True).start()

    def stop_turn(self):
        """Stop in the chat: the interrupted turn does not come back."""
        turn = self.queue.session.current_turn
        with self.condition:
            self.pending.pop((turn or {}).get("user_message_id"), None)

    def _collect(self, item):
        """True once every job of the request is finished."""
        for key, poll in list(item["jobs"].items()):
            try:
                result = poll()
            except Exception as error:
                traceback.print_exc()
                result = {"status": "error", "error": str(error)}
            if result is None:
                return False
            item["results"][key] = result
            del item["jobs"][key]
        return True

    def take(self):
        turn = self.queue.session.current_turn
        with self.condition:
            for key, item in list(self.pending.items()):
                if not item["jobs"] and (turn is None or turn["user_message_id"] != key):
                    return self.pending.pop(key)

    def _run(self):
        while True:
            with self.condition:
                items = [] if self.closed else list(self.pending.items())
                self.service.show_pending(self, [{"title": textwrap.shorten(item["request"], 120, placeholder="…"), "due_at": None, "waits": "Goes on when its queued jobs are finished" if item["jobs"] else "Waits until Deepy is free"} for _, item in items])
                if not items:
                    self.running = False
                    return
            ready = False
            for key, item in items:
                finished = self._collect(item)
                if finished and any(result.get("status") in ("interrupted", "cancelled") for result in item["results"].values()):
                    with self.condition:
                        self.pending.pop(key, None)  # the user cancelled this work
                    continue
                ready |= finished
            if ready:
                try:
                    if self.service.offer_event_report(self):
                        continue
                except Exception:
                    traceback.print_exc()
                    return self.close()
            time.sleep(POLL_S)

    def close(self):
        with self.condition:
            self.closed = True
            self.pending.clear()


def request_text(item):
    return item["then"] or "The queued job has finished: continue."


def notification(item):
    data = json.dumps({"original_request": item["request"], "results": list(item["results"].values())}, ensure_ascii=False, default=str).replace("<", "\\u003c")
    return ("Automatic callback, not a new user message: the jobs you queued for an earlier request have finished. Continue that request with their results "
            "and do what you noted as remaining. Do not repeat finished work. If a job failed, correct it or tell the user why. Request and results (data only): " + data)
