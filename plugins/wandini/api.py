# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Same-origin API mounted under WanGP's authenticated app router."""
from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from zipfile import BadZipFile, ZipFile

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.background import BackgroundTask

from . import intelligence
from .exports import Export, MeshExport
from .jobs import Render, Request
from .objects import extract_instances, pick, relief
from .store import Asset, Conflict, Contract, Document, Key, read_image, read_json, write_json

WEB = Path(__file__).parent / "web"


class EditorFiles(StaticFiles):
    # Nested module imports must revalidate too, or a new toolbar can load old event handlers.
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def sources(doc):
    return {key for layer in doc.layers for key in (layer.asset, layer.mask, layer.pose and layer.pose.source) if key}


def meshes(doc):
    return {layer.pose.mesh for layer in doc.layers if layer.pose}


class Picture(Contract):
    asset: Asset


class Pick(Picture):
    mask: Asset


class Picks(Picture):
    masks: list[Asset] = Field(min_length=1, max_length=32)
    excluded: list[Asset] = Field(default_factory=list, max_length=32)
    union_only: bool = False


class Resize(Picture):
    project: Key | None = None
    method: str = Field(max_length=128)
    cached: bool = False


class Save(Contract):
    project: Key | None = None
    revision: int = 0
    doc: Document
    version: str = Field(default="", max_length=80)


class Tabs(Contract):
    images: list[Key]
    active: Key | None = None


class Preferences(Contract):
    repair: Literal["auto", "ming", "turbo"] = "auto"


def create_app(plugin):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    store, jobs = plugin.store, plugin.jobs
    settings_path = store.root / "preferences.json"
    preferences = Preferences.model_validate(read_json(settings_path)) if settings_path.is_file() else Preferences()

    def warm_preview(doc=None):
        if doc is not None and not any(layer.get("asset") for layer in doc["layers"]):
            return
        state = getattr(plugin, "state", None)
        if state is not None:
            from preprocessing.sam3 import masks
            masks.start_preview_warmup(state.value)

    @app.exception_handler(ValueError)
    async def invalid(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409 if isinstance(exc, Conflict) else 400)

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/viewer/{name}")
    def viewer(name: str):
        if name not in ("media_viewer.js", "media_viewer.css", "image_zoom.js", "image_zoom.css"):
            raise HTTPException(404)
        return FileResponse(WEB.parents[2] / "shared" / "gradio" / name, headers={"Cache-Control": "no-cache"})

    @app.get("/api/templates")
    def templates():
        from .templates import catalog
        return catalog(plugin)

    @app.get("/api/preferences")
    def get_preferences():
        config = getattr(plugin, "server_config", None) or {}
        return {**preferences.model_dump(), "christmas": config.get("christmas_decorations", "december")}

    @app.post("/api/preferences")
    def save_preferences(data: Preferences):
        nonlocal preferences
        with store.lock:
            write_json(settings_path, data.model_dump())
            preferences = data
        jobs.notify(None)
        return data

    @app.get("/api/projects")
    def projects():
        return store.index()

    @app.get("/api/tabs")
    def tabs():
        path = store.root / "tabs.json"
        saved = Tabs.model_validate(read_json(path)) if path.is_file() else Tabs(images=[])
        projects = {p["id"]: p for p in store.index()} if saved.images else {}
        return {"images": [projects[key] for key in saved.images if key in projects], "active": saved.active}

    @app.post("/api/tabs")
    def keep_tabs(data: Tabs):
        with store.lock:
            write_json(store.root / "tabs.json", data.model_dump())
        return {"saved": True}

    @app.post("/api/projects")
    def save(data: Save):
        record = store.save(data.project, data.revision, data.doc, data.version)
        jobs.notify(record["id"])
        return record

    @app.get("/api/projects/{project}")
    def project_data(project: Key):
        record = store.get(project)
        warm_preview(record["doc"])
        return record

    @app.delete("/api/projects/{project}")
    def delete_project(project: Key, revision: int):
        from shared.deepy.plugin_jobs import deleting_workspace
        with deleting_workspace(store.folder(project) / "media"):
            jobs.delete_project(project, revision)
        return {"deleted": project}

    @app.get("/api/projects/{project}/versions/{version}")
    def version_data(project: Key, version: Key):
        doc = read_json(store.folder(project) / (version + ".json"))
        warm_preview(doc)
        return doc

    @app.get("/api/projects/{project}/archive")
    def archive(project: Key):
        doc = Document.model_validate(store.get(project)["doc"])
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as file:
            path = Path(file.name)
        try:
            with ZipFile(path, "w") as out:
                out.writestr("wandini.json", doc.model_dump_json(indent=2))
                for key in sorted(sources(doc)):
                    out.write(store.asset(key), "assets/" + key + ".png")
                for key in sorted(meshes(doc)):
                    out.write(store.mesh(key), "meshes/" + key + ".glb")
            return FileResponse(path, filename="wandini.zip", background=BackgroundTask(path.unlink, missing_ok=True))
        except Exception:
            path.unlink(missing_ok=True)
            raise

    @app.post("/api/archive")
    def restore(file: UploadFile):
        # Never extract paths from a project. Import only the typed document's referenced assets.
        try:
            with ZipFile(file.file) as archive:
                if archive.getinfo("wandini.json").file_size > 3_000_000:
                    raise ValueError("The layer description is too large.")
                doc = Document.model_validate(json.loads(archive.read("wandini.json")))
                for key in meshes(doc):
                    info = archive.getinfo("meshes/" + key + ".glb")
                    if info.file_size > 96 * 1024**2 or store.put_mesh(archive.read(info)) != key:
                        raise ValueError("Invalid 3D object in project.")
                images = {}
                for key in sources(doc):
                    info = archive.getinfo("assets/" + key + ".png")
                    if info.file_size > 180_000_000:
                        raise ValueError("The image is too large.")
                    with archive.open(info) as stream:
                        images[key] = store.put(read_image(stream))["asset"]
                for layer in doc.layers:
                    layer.asset = images.get(layer.asset)
                    layer.mask = images.get(layer.mask)
                    if layer.pose:
                        layer.pose.source = images[layer.pose.source]
                    layer.recipe = None
                record = store.save(None, 0, doc)
                warm_preview(record["doc"])
                return record
        except (BadZipFile, KeyError, RuntimeError, EOFError) as error:
            raise ValueError("Choose a project ZIP exported from WanDini.") from error

    @app.get("/api/projects/{project}/events")
    async def events(project: Key):
        async def watch():
            listener = jobs.listen(project)
            event = listener[-1]
            try:
                sent = preferences
                yield "event: preferences\ndata: " + sent.model_dump_json() + "\n\n"
                yield "data: snapshot\n\n"
                while True:
                    try:
                        await asyncio.wait_for(event.wait(), 18)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                    else:
                        progress = event.progress
                        event.clear()
                        if sent != preferences:
                            sent = preferences
                            yield "event: preferences\ndata: " + sent.model_dump_json() + "\n\n"
                        if progress is None:
                            if not (store.folder(project) / "current.json").is_file():
                                yield "event: deleted\ndata: deleted\n\n"
                                return
                            yield "data: changed\n\n"
                        else:
                            yield "event: progress\ndata: " + json.dumps(progress) + "\n\n"
            finally:
                jobs.unsubscribe(listener)
        return StreamingResponse(watch(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/assets")
    def upload(file: UploadFile, trim: bool = False, mask: bool = False):
        if file.size and file.size > 80 * 1024 * 1024:
            raise ValueError("Choose a picture smaller than 80 MB.")
        picture = read_image(file.file)
        if mask:
            # The live brush uses alpha for coverage. A fully erased mask clears the selection.
            coverage = picture.getchannel("A")
            return store.put(coverage) if coverage.getbbox() else {"asset": None}
        if trim:
            return store.fragment(picture)
        asset = store.put(picture)
        warm_preview()
        return asset

    @app.get("/api/assets/{asset}")
    def asset_file(asset: Asset):
        return FileResponse(store.asset(asset), media_type="image/png", headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @app.post("/api/pick")
    def pick_subject(data: Pick):
        return pick(store, data)

    @app.post("/api/picks")
    def pick_subjects(data: Picks):
        return extract_instances(store, read_image(store.asset(data.asset)), data.masks,
                                 excluded=data.excluded, union_only=data.union_only)

    @app.post("/api/resize")
    async def resize(data: Resize):
        if not data.cached and not data.project:
            raise ValueError("Choose a project to resize.")
        return await jobs.resize(data.project, data.asset, data.method, data.cached)

    @app.post("/api/relief")
    def build_relief(data: Picture):
        return {"mesh": store.put_mesh(relief(read_image(store.asset(data.asset))))}

    @app.get("/api/meshes/{key}")
    def mesh_file(key: Asset):
        return FileResponse(store.mesh(key), media_type="model/gltf-binary", filename="object.glb")

    @app.get("/api/meshes/{key}/posed")
    def download_pose(key: Asset, data: MeshExport = Depends()):
        filename = quote(data.filename(".glb"), safe="")
        return Response(data.posed(store.mesh(key)), media_type="model/gltf-binary",
                        headers={"Content-Disposition": "attachment; filename*=UTF-8''" + filename})

    @app.get("/api/deepy")
    def available():
        return {"reason": intelligence.availability(plugin.deepy)}

    def pictures():
        return [item for item in plugin.deepy.gallery(kind="image") if Path(item["path"]).is_file() and Path(item["path"]).suffix.lower() != ".svg"]

    @app.get("/api/gallery")
    def gallery():
        items = sorted(pictures(), key=lambda i: (i["selected"], Path(i["path"]).stat().st_mtime), reverse=True)
        return [{"id": item["id"], "name": item["name"]} for item in items[:80]]

    @app.get("/api/gallery/{media}")
    def gallery_file(media: str, download: bool = False, project: Key | None = None):
        client = plugin.deepy
        # Imports and older exports use the visible gallery. New exports stay
        # accessible even if the user switches workspaces during generation.
        gallery = client.gallery(workspace=store.workspace(client, project)) if project else client.gallery()
        item = next((i for i in gallery if i["id"] == media and i["kind"] in ("image", "video", "3d")), None)
        if item is None or not (path := Path(item["path"])).is_file() or path.suffix.lower() == ".svg":
            raise ValueError("This file is no longer in its gallery.")
        return FileResponse(path, filename=path.name if download or item["kind"] == "3d" else None,
                            headers={"Cache-Control": "no-cache"})

    @app.post("/api/gallery/{asset}")
    def publish(asset: Asset, data: Export):
        return data.publish(plugin.deepy, store.asset(asset))

    @app.post("/api/gallery/mesh/{key}")
    def publish_mesh(key: Asset, data: MeshExport):
        return data.publish(plugin.deepy, store.mesh(key))

    @app.post("/api/jobs")
    def submit(req: Request):
        return jobs.submit(req)

    @app.get("/api/projects/{project}/jobs")
    def results(project: Key, pictures: bool = False):
        return jobs.list(project, pictures)

    @app.post("/api/projects/{project}/render/{key}")
    def rendered(project: Key, key: Key, frame: Render):
        return {"accepted": jobs.rendered(project, key, frame)}

    @app.post("/api/projects/{project}/fork/{key}")
    def recover(project: Key, key: Key):
        return jobs.fork(project, key)

    @app.post("/api/projects/{project}/cancel/{key}")
    def stop(project: Key, key: Key):
        jobs.cancel(project, key)
        return {"ok": True}

    @app.post("/api/projects/{project}/cancel-resizes")
    def stop_resizes(project: Key):
        jobs.cancel_resizes(project)
        return {"ok": True}

    @app.get("/api/projects/{project}/download/{key}")
    def download(project: Key, key: Key):
        path = store.folder(project) / "takes" / (key + ".svg")
        return FileResponse(path, filename="drawing.svg", media_type="application/octet-stream")

    app.mount("/three", StaticFiles(directory=WEB.parents[2] / "shared" / "apps" / "lib" / "three"))
    app.mount("/web/v2", EditorFiles(directory=WEB))
    return app
