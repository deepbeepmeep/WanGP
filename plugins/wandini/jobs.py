# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Queue integration. A completed task is a proposal for a specific document revision."""
from __future__ import annotations

import asyncio
import functools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal

from pydantic import Field

from .store import Asset, Conflict, Contract, Document, Key, read_json, uid, write_json

Unit = Annotated[float, Field(ge=0, le=1)]


class Request(Contract):
    project: Key
    revision: int
    action: Literal["plan", "execute", "subject", "matte", "select", "split", "edit", "inpaint", "erase", "lift", "pin", "expand", "generate", "upscale", "vector", "mesh", "object3d", "video"]
    target: Key | None = None
    source: Asset | None = None
    mask: Asset | None = None
    protect: Asset | None = None
    reference: Asset | None = None
    points: list[tuple[Unit, Unit, Literal[0, 1]]] = Field(default_factory=list, max_length=64)
    individual: bool = False
    max_objects: int | None = Field(default=None, ge=1, le=32)
    multiplier: float | None = Field(default=None, gt=1)
    prompt: str = Field(default="", max_length=3000)
    model: str = Field(default="auto", max_length=32)  # split and background repair methods
    template: str = Field(default="", max_length=1024)
    count: int = Field(default=4, ge=2, le=12)
    choices: int = Field(default=1, ge=1, le=4)
    smart_edges: bool = False
    draft: bool = False
    inspect: bool = False
    layer_info: bool = True
    suggestion: tuple[Key, Annotated[int, Field(ge=0, lt=16)]] | None = None
    templates: dict[Literal["edit", "generate", "upscale", "object3d", "video"], Annotated[str, Field(max_length=1024)]] = Field(default_factory=dict)
    seed: int = Field(default=-1, ge=-1, le=2147483647)
    margins: tuple[int, int, int, int] = (0, 0, 0, 0)


class Render(Contract):
    token: Key
    doc: Document | None = None
    selected: Key | None = None
    source: Asset | None = None
    error: str = Field(default="", max_length=500)


class Stopped(Exception):
    pass


class Event(asyncio.Event):
    """Keep the most recent progress update. A document change always wins."""
    progress = None

    def signal(self, progress):
        if not self.is_set() or self.progress is not None:
            self.progress = progress
        self.set()


class Job:
    def __init__(self, owner, req, document):
        self.owner, self.req = owner, req
        self.document = document
        self.id = uid()
        self.stop = threading.Event()
        self.running = None
        self.last = 0
        self.choice = 0
        self.execution = self.render_timer = None
        self.preview = req.source
        self.question = ""
        self.edit_context = None
        self.phase = ""
        self.status = {"id": self.id, "request": req.model_dump(), "state": "running", "message": "Queued", "progress": None}

    def check(self):
        if self.stop.is_set():
            raise Stopped()

    def cancel(self):
        self.stop.set()
        run = self.running
        if run:
            run.cancel()

    def update(self, message, progress=None):
        if self.stop.is_set():
            message, progress = "Stopping", None
        elif self.choice and self.req.choices > 1:
            message = f"Choice {self.choice}/{self.req.choices} · {message}"
        elif self.phase:
            message = self.phase + " · " + message
        self.status = dict(self.status, message=message, progress=progress)
        self.owner.notify(self.req.project, {k: self.status[k] for k in ("id", "message", "progress")})

    def on_progress(self, update):
        if time.monotonic() - self.last >= 1 / 3:
            self.last = time.monotonic()
            self.update(update.status or "Processing", update.progress)

    def wait(self, run):
        self.running = run
        try:
            if self.stop.is_set():
                run.cancel()
            result = run.result()
            self.check()
            if result.cancelled:
                raise Stopped()
            return result
        finally:
            self.running = None

    def wait_deepy(self, run):
        result = self.wait(run)
        if result.status != "done":
            raise ValueError(result.error or "Deepy could not complete the request.")
        return result.reply.strip() or result.text.strip()

    def finish(self, state, message, result=None):
        with self.owner.lock:
            if self.stop.is_set():
                state, message, result = "cancelled", "Cancelled", None
            self.status = dict(self.status, state=state, message=message, result=result, progress=None)
            self.owner.finish(self)

    def execute(self, record, render=None):
        try:
            self.check()
            plugin = self.owner.plugin
            from .operations import process
            from shared.utils.cancellation import cancellation_context
            from shared.utils.download_progress import download_operation
            with cancellation_context(self.check), download_operation({"abort_callback": self.stop.is_set}):
                if self.req.action == "execute":
                    from .agent import execute
                    if self.execution is None:
                        self.execution = execute(plugin, record, self)
                    try:
                        frame = self.execution.send(render)
                    except StopIteration as done:
                        result = done.value
                    else:
                        # The browser renders with the actual canvas, fonts and WebGL.
                        # Release our single worker and the GPU while it does so.
                        with self.owner.lock:
                            self.check()
                            self.status = dict(self.status, frame=dict(frame, token=uid()), message="Rendering Draft", progress=None)
                            self.render_timer = threading.Timer(180, self.expire_render, (self.status["frame"]["token"],))
                            self.render_timer.daemon = True
                            self.render_timer.start()
                        self.owner.notify(self.req.project)
                        return
                else:
                    result = process(plugin, record, self)
        except Exception as error:
            if self.stop.is_set() or isinstance(error, Stopped):
                self.finish("cancelled", "Cancelled")
            else:
                self.finish("error", str(error) or type(error).__name__)
        else:
            self.finish("ready", "Ready to Review", result)

    def expire_render(self, token):
        with self.owner.lock:
            if self.status.get("frame", {}).get("token") == token:
                self.status.pop("frame")
                self.execution.close()
                self.finish("error", "Draft rendering timed out. Keep the WanDini image open during Execute.")


class Jobs:
    def __init__(self, plugin):
        self.plugin = plugin
        self.store = plugin.store
        self.workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wandini")
        # Only the single job worker accesses this index of immutable mask assets.
        self.detections = {}
        self.active = {}
        self.resizes = {}
        self.inspecting = None
        self.listeners = set()
        self.lock = threading.RLock()

    async def resize(self, project, source, method, cached):
        from .operations import double_asset
        path = self.store.resize_key(source, method)
        if path.is_file():
            return read_json(path)
        if cached:
            return None
        with self.lock:
            if path not in self.resizes or self.resizes[path][1].stop.is_set():
                req = Request(project=project, revision=0, action="upscale", source=source, template=method)
                job = Job(self, req, None)
                future = self.workers.submit(double_asset, self.plugin, job, path)
                projects = {project}
                self.resizes[path] = future, job, projects
                future.add_done_callback(functools.partial(self._resize_done, path))
            else:
                future, job, projects = self.resizes[path]
                projects.add(project)
        # One browser disconnect must not cancel another view's request.
        try:
            result = await asyncio.shield(asyncio.wrap_future(future))
        except Exception:
            if job.stop.is_set():
                return None
            raise
        return result if project in projects else None

    def cancel_resizes(self, project):
        # A shared upscale must keep running if a different project still needs it.
        with self.lock:
            for _, job, projects in list(self.resizes.values()):
                if project in projects:
                    projects.remove(project)
                    if not projects:
                        job.cancel()

    def _resize_done(self, path, future):
        with self.lock:
            if path in self.resizes and self.resizes[path][0] is future:
                del self.resizes[path]

    def listen(self, project):
        event, loop = Event(), asyncio.get_running_loop()
        listener = (project, loop, event)
        with self.lock:
            self.listeners.add(listener)
        return listener

    def unsubscribe(self, listener):
        with self.lock:
            self.listeners.discard(listener)

    def notify(self, project, progress=None):
        with self.lock:
            for key, loop, event in self.listeners:
                if (project is None or key == project) and not loop.is_closed():
                    loop.call_soon_threadsafe(event.signal, progress)

    def submit(self, req):
        with self.lock:
            record = self.store.get(req.project)
            if record["revision"] != req.revision:
                raise Conflict("The canvas changed. Check the latest version before submitting.")
            if req.project in self.active:
                raise Conflict("An operation is already running on this project.")
            job = Job(self, req, record["doc"])
            self.active[req.project] = job
            job.future = self.workers.submit(job.execute, record)
        self.notify(req.project)
        return job.status

    def delete_project(self, project, revision):
        with self.lock:
            if project in self.active:
                raise Conflict("Cancel the running task before deleting this image.")
            self.store.delete(project, revision)
            self.cancel_resizes(project)
        self.notify(project)

    def propose(self, record, changes):
        job = Job(self, Request(project=record["id"], revision=record["revision"], action="plan"), record["doc"])
        job.finish("ready", "Deepy Edit Plan", {"changes": changes})

    def fork(self, project, key):
        """Recover a proposal without overwriting newer edits in the original project."""
        folder = self.store.folder(project) / "takes"
        take = read_json(folder / (key + ".json"))
        doc = Document.model_validate(read_json(folder / (key + ".base")))
        doc.title = (doc.title[:85] + " · v" + str(take["request"]["revision"]))[:100]
        record = self.store.save(None, 0, doc)
        req = Request.model_validate(dict(take["request"], project=record["id"], revision=record["revision"]))
        copy = Job(self, req, record["doc"])
        copy.finish("ready", take["message"], take["result"])
        return record

    def finish(self, job):
        project = job.req.project
        with self.lock:
            folder = self.store.folder(project) / "takes"
            folder.mkdir(exist_ok=True)
            result = job.status.get("result") or {}
            if any(k in result for k in ("changes", "items", "mask", "mesh", "draft")):
                write_json(folder / (job.id + ".base"), job.document)
                job.status = dict(job.status, canFork=True)
            if result.get("changes"):
                # Keep unfinished lists accessible even if no step has been
                # applied yet, without opening every old task on each refresh.
                index = folder / "suggestions.index"
                plans = read_json(index) if index.is_file() else {}
                plans[job.id] = len(result["changes"])
                write_json(index, plans)
            write_json(folder / (job.id + ".json"), job.status)
            if self.active.get(project) is job:
                del self.active[project]
        self.notify(project)

    def list(self, project, pictures=False):
        if pictures:
            # Only scan older takes when the user opens Images. A sequence of
            # point selections can otherwise push a picture out of recent jobs.
            files = (self.store.folder(project) / "takes").glob("*.json")
            takes = (read_json(f) for f in sorted(files, key=lambda f: f.stat().st_mtime_ns, reverse=True))
            return [take for take in takes if take["request"]["action"] in ("generate", "edit", "pin")
                    and take["state"] == "ready" and take["result"].get("items")]
        # A generated layer can still be copied back after many more selections.
        doc = self.store.get(project)["doc"]
        recipes = {layer.get("recipe") for layer in doc["layers"]}
        progress = doc.get("suggestions", {})
        with self.lock:
            folder = self.store.folder(project) / "takes"
            index = folder / "suggestions.index"
            plans = read_json(index) if index.is_file() else {}
            recipes.update(key for key, count in plans.items() if len(progress.get(key, {}).get("applied", [])) < count)
            recipes.update(progress.keys() - plans.keys())
            files = sorted(folder.glob("*.json"), key=lambda f: f.stat().st_mtime_ns, reverse=True)
            recent = [read_json(f) for i, f in enumerate(files) if i < 30 or f.stem in recipes]
            return ([self.active[project].status] if project in self.active else []) + recent

    def rendered(self, project, key, render):
        with self.lock:
            job = self.active.get(project)
            if not job or job.id != key or job.status.get("frame", {}).get("token") != render.token:
                return False  # Another browser already returned this frame, or the job stopped.
            job.render_timer.cancel()
            job.status = {k: v for k, v in job.status.items() if k != "frame"}
            job.future = self.workers.submit(job.execute, None, render)
            return True

    def cancel(self, project, key):
        with self.lock:
            job = self.active.get(project)
            if not job or job.id != key:
                return
            job.cancel()
            if job.status.pop("frame", None):
                job.render_timer.cancel()
            elif not job.future.cancel():
                job.update("Stopping")
                return
            if job.execution:
                job.execution.close()
            job.finish("cancelled", "Cancelled")
