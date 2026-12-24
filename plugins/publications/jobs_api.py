# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The routes of the page's Scheduler tab: Deepy Prime's jobs, created, tried and followed in place."""
import shutil
import tempfile
import time
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Json

from shared import notifications
from shared.deepy import publications, schedule, scheduler
from shared.deepy.config import DEEPY_ENABLED_KEY, DEEPY_TYPE_DEFAULT, DEEPY_TYPE_KEY, DEEPY_TYPE_PRIME, deepy_mode_from_config
from shared.utils.readable_paths import safe_name

MAX_SHOWN = 100_000  # characters of a conversation, the last ones
NEXT_DATES = 5


class Plan(BaseModel):
    unit: str
    every: int | None = None
    weekdays: list[int] = []
    day: int | None = None
    start: str = ""
    end: str | None = None
    time_zone: str = ""
    between: tuple[str, str] | None = None


class Definition(BaseModel):
    prompt: str = ""
    schedule: Plan
    conversation: str = "fresh"
    start: str = "idle"
    missed: str = "skip"
    allow: list[str] = []
    minutes: int | None = None
    keep: int | None = None
    notify: dict[str, bool] = {}


class SavedJob(BaseModel):
    """id: the job to change, None for a new one. source: the job that holds the documents named in keep (the same one, or the one copied)."""
    id: str | None = None
    source: str | None = None
    name: str = ""
    definition: Definition
    keep: list[str] = []


def _run(run):
    detail = run["detail"]
    return {"id": run["id"], "status": run["status"], "label": scheduler.STATES[run["status"]], **{key: run[key] for key in ("due_at", "started_at", "finished_at")}, **{key: detail.get(key) for key in ("reason", "publication", "title")}}


def _job(job):
    plan, last = job["definition"]["schedule"], job["last_run"]
    return {**{key: job[key] for key in ("id", "name", "waiting")}, "enabled": bool(job["enabled"]), "failed": job["failures"] >= scheduler.MAX_FAILURES, "schedule": schedule.text(plan), "time_zone": plan["time_zone"], "on_demand": plan["unit"] == "never",
            "next_due": job["next_due"] if job["enabled"] else None, "last_run": last and _run(last)}


def _notifications_ready(config):
    try:
        return bool(notifications.configured_urls(config))
    except notifications.SecureStorageError:
        return False


def _notice(config):
    """Why no job runs here, "" when they do."""
    if deepy_mode_from_config(config.get(DEEPY_ENABLED_KEY, 0), config.get(DEEPY_TYPE_KEY, DEEPY_TYPE_DEFAULT)) != DEEPY_TYPE_PRIME:
        return "Jobs run with Deepy Prime: choose it in Configuration > Deepy / Prompt Enhancer."
    if (current := scheduler.current()) is None:
        return "Jobs do not run in this WanGP: it was started with --no-deepy-scheduler."
    return "Another running WanGP handles the schedule." if current.led_elsewhere() else ""


def add_routes(app: FastAPI, *, server_config: dict, locked: bool) -> None:
    def store():
        return scheduler.Jobs(publications.library())

    def unlocked():
        if locked:
            raise HTTPException(403, "The settings of this WanGP are locked: jobs can only be read.")

    @app.get("/api/jobs")
    def jobs():
        current = scheduler.current()
        active = current.active if current is not None else None
        return {"jobs": [_job(job) for job in store().all()], "running": active and active.job["id"], "activity": active and active.activity, "notice": _notice(server_config), "locked": locked, "notifications": _notifications_ready(server_config)}

    @app.get("/api/jobs/{identity}")
    def job(identity: str):
        jobs = store()
        row = next((row for row in jobs.all() if row["id"] == identity), None)
        if row is None:
            raise HTTPException(404, "This job no longer exists.")
        return {**_job(row), "definition": row["definition"], "documents": [{"name": path.name, "size": path.stat().st_size} for path in jobs.documents(identity)], "runs": [{**_run(run), "waits": scheduler.waits(row["definition"], run["status"], run["detail"]) if run["status"] in ("waiting", "interrupted") else ""} for run in jobs.runs(identity)]}

    @app.get("/api/jobs/{identity}/talk")
    def talk(identity: str):
        jobs = store()
        jobs.get(identity)
        return {"conversation": jobs.conversation(identity)[-MAX_SHOWN:], "notes": jobs.notes(identity)}

    @app.post("/api/jobs/preview")
    def preview(plan: Plan):
        """The schedule in words and its next dates, or what is missing."""
        try:
            checked, after, dates = schedule.checked(plan.model_dump()), time.time(), []
        except ValueError as error:
            return {"error": str(error)}
        while len(dates) < NEXT_DATES and (after := schedule.next_due(checked, after)) is not None:
            dates.append(after)
        return {"text": schedule.text(checked), "dates": dates} if dates or checked["unit"] == "never" else {"error": "This schedule has no date left."}

    @app.post("/api/jobs/stop")
    def stop():
        current = scheduler.current()
        if current is None or not current.stop_run():
            raise scheduler.JobError("No run is in progress.")
        return {}

    @app.post("/api/jobs", dependencies=[Depends(unlocked)])
    def save(data: Annotated[Json[SavedJob], Form()], files: list[UploadFile] = File(default=[])):
        jobs = store()
        kept = [path for path in jobs.documents(data.source) if path.name in data.keep] if data.source else []
        with tempfile.TemporaryDirectory(prefix="wangp-job-") as folder:
            for index, file in enumerate(files):
                name = Path(file.filename or "Document")
                path = Path(folder, str(index), safe_name(name.stem) + safe_name("x" + name.suffix)[1:])
                path.parent.mkdir()
                with path.open("wb") as target:
                    shutil.copyfileobj(file.file, target)
                kept.append(path)
            return {"id": jobs.save(data.name, data.definition.model_dump(), kept, data.id)}

    @app.post("/api/jobs/{identity}/{action}", dependencies=[Depends(unlocked)])
    def act(identity: str, action: Literal["run", "enable", "disable", "clear_conversation", "clear_notes", "delete", "delete_all"]):
        jobs = store()
        jobs.get(identity)
        if action == "run":
            return {"run": jobs.run_now(identity)}
        elif action in ("enable", "disable"):
            jobs.set_enabled(identity, action == "enable")
        elif action in ("delete", "delete_all"):
            jobs.delete(identity, with_publications=action == "delete_all")
        else:
            getattr(jobs, action)(identity)
        return {}
