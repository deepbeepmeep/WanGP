# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Opt-in local performance tests and one-turn measurements. Never record prompts, paths or model output."""
import platform
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from heapq import heappop, heappush
from uuid import uuid4

_lock = threading.RLock()
_current = None
_reports = {}


class Cancelled(Exception):
    pass


def ms(seconds):
    return round(seconds * 1000, 2)


class Run:
    def __init__(self, owner, mode):
        self.owner, self.mode, self.id = owner, mode, uuid4().hex
        self.created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.stop = threading.Event()
        self.status, self.step = "running", "Starting"
        self.started = time.perf_counter()
        self.session = None
        self.spans, self.chunks, self.publications = [], [], []
        self.details, self.findings = {}, []
        self.revision = 0
        version = next((module.WanGP_version for name in ("__main__", "wgp")
                        if hasattr(module := sys.modules.get(name), "WanGP_version")), None)
        self.record("Environment", WanGP=version, OS=platform.system(), Python=platform.python_version())

    @property
    def full(self):
        return self.mode == "full"

    def check(self):
        if self.stop.is_set():
            raise Cancelled

    def progress(self, step):
        self.check()
        with _lock:
            self.step = step
            self.revision += 1

    def record(self, section, **values):
        with _lock:
            self.details.setdefault(section, {}).update(values)
            self.revision += 1

    def finding(self, title, evidence, action="", *, first=False):
        with _lock:
            self.findings.insert(0 if first else len(self.findings), dict(title=title, evidence=evidence, action=action))
            self.revision += 1

    def add(self, name, start, end, tokens=0):
        if self.status == "running" and end >= start >= self.started and len(self.spans) < 4096:
            self.spans.append((name, start, end, tokens))

    @contextmanager
    def measure(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, start, time.perf_counter())

    def breakdown(self, start, end):
        # Split wall time at every boundary. The innermost observed operation owns each interval.
        openings = {}
        points = {start, end}
        for label, a, b, _ in self.spans:
            if b <= start or a >= end:
                continue
            lo, hi = max(a, start), min(b, end)
            openings.setdefault(lo, []).append((b - a, hi, label))
            points.update((lo, hi))
        points = sorted(points)
        totals, active_spans = {}, []
        for a, b in zip(points, points[1:]):
            for entry in openings.get(a, ()):
                heappush(active_spans, entry)
            while active_spans and active_spans[0][1] <= a:
                heappop(active_spans)
            label = active_spans[0][2] if active_spans else "Unattributed"
            totals[label] = totals.get(label, 0.) + b - a
        return {k: ms(v) for k, v in totals.items()}

    def finish(self, status="done", message="Finished"):
        global _current
        with _lock:
            if _current is not self:
                return
            self.status, self.step = ("cancelled", "Cancelled") if self.stop.is_set() else (status, message)
            self.elapsed = ms(time.perf_counter() - self.started)
            self.session = None
            self.revision += 1
            _current = None

    def snapshot(self):
        return dict(schema=1, created=self.created, id=self.id, owner=self.owner, mode=self.mode, status=self.status, step=self.step, revision=self.revision,
                    elapsed_ms=getattr(self, "elapsed", None), findings=list(self.findings), sections={k: dict(v) for k, v in self.details.items()})


def active(session):
    run = _current
    return run if run and run.status == "running" and session is not None and run.session is session else None


def timed(session, label, fn, *args, **kwargs):
    run = active(session)
    spans = getattr(session, "stage_timings", None)
    if spans is not None:
        start = time.perf_counter()
    try:
        if run is None:
            return fn(*args, **kwargs)
        with run.measure(label):
            return fn(*args, **kwargs)
    finally:
        if spans is not None:
            spans.append((label, start, time.perf_counter()))


def stage(label):
    def instrument(fn):
        @wraps(fn)
        def wrapper(self, *args, **kwargs):
            return timed(self.session, label, fn, self, *args, **kwargs)
        return wrapper
    return instrument


def _expire():
    if _current and _current.mode == "next" and time.perf_counter() - _current.started > 600:
        _current.finish("cancelled", "Expired")


def report(owner, identifier):
    with _lock:
        run = _reports.get(owner)
        return run if run and run.id == identifier else None


def end_session(owner, session):
    with _lock:
        run = _current
        if run and run.owner == owner and run.mode == "next" and (run.session is session or run.status == "armed"):
            run.finish("cancelled", "Session ended")


def begin_turn(owner, session):
    with _lock:
        _expire()
        run = _current
        if not run or run.owner != owner or run.status != "armed":
            return None
        run.status, run.started = "running", time.perf_counter()
        run.session = session
        run.progress("Measuring This Reply")
        return run


def _work(run, test):
    try:
        test(run)
        run.finish()
    except Cancelled:
        run.finish("cancelled", "Cancelled")
    except Exception as error:
        # Keep tracebacks local, especially model paths and connection details.
        import traceback
        from tqdm import tqdm
        tqdm.write(traceback.format_exc())
        run.finish("error", f"{run.step} failed ({type(error).__name__}). See the WanGP console.")


def install(app, owner, test, validate):
    from pathlib import Path
    from fastapi import HTTPException
    from fastapi.responses import FileResponse, JSONResponse

    @app.get("/diagnostics/panel.js")
    def script():
        return FileResponse(Path(__file__).with_name("panel.js"), media_type="text/javascript", headers={"Cache-Control": "no-cache"})

    @app.get("/diagnostics")
    def status():
        with _lock:
            _expire()
            run = _reports.get(owner)
            return JSONResponse(run.snapshot() if run else {}, headers={"Cache-Control": "no-store"})

    @app.post("/diagnostics/{mode}")
    def action(mode: str, data: dict):
        global _current
        with _lock:
            if mode == "cancel":
                if _current and _current.owner == owner and data.get("id") == _current.id:
                    _current.stop.set()
                    if _current.mode == "next":
                        _current.finish()
                return {}
            if mode not in ("next", "quick", "full"):
                raise HTTPException(400, "Unknown diagnostic test.")
            _expire()
            if _current:
                raise HTTPException(409, f"{_current.owner} diagnostics already active.")
            reason = validate(mode)
            if reason:
                raise HTTPException(409, reason)
            run = _current = _reports[owner] = Run(owner, mode)
            if mode == "next":
                run.status, run.step = "armed", "Waiting for Your Next Message"
            else:
                threading.Thread(target=_work, args=(run, test), name=f"{owner} diagnostics", daemon=True).start()
            return run.snapshot()
