# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The Deepy Jobs page and its routes, behind WanGP's login like the rest of the server."""
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from shared.deepy import publications, scheduler
from shared.utils.readable_paths import safe_name

from .jobs_api import add_routes

WEB = Path(__file__).parent / "web"
SHARED = Path(__file__).resolve().parents[2] / "shared" / "gradio"
ASSETS = {name: WEB / name for name in ("app.js", "common.js", "scheduler.js", "app.css")} | {name: SHARED / name for name in ("page_gpu.js", "progress.css", "activity_bar.js")}
DOCUMENT_HEADERS = {"Content-Security-Policy": publications.CONTENT_POLICY, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "private, no-cache"}


class Selection(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=publications.PAGE)


class Marks(Selection):
    read: bool | None = None
    pinned: bool | None = None


def _own_pc(request: Request) -> bool:
    """The browser runs on the server's PC, not behind a proxy or a share link."""
    return bool(request.client) and request.client.host in ("127.0.0.1", "::1") and not any(name in request.headers for name in ("forwarded", "x-forwarded-for", "x-real-ip"))


def _own_page(request: Request) -> None:
    """A job works alone with the user's permissions: another site open in the same browser must not create or start one."""
    site, origin = request.headers.get("sec-fetch-site"), request.headers.get("origin")
    if request.method != "GET" and (site not in ("same-origin", "none") if site else origin is not None and urlsplit(origin).netloc != request.headers.get("host")):
        raise HTTPException(403, "This request does not come from WanGP's own page. A proxy in front of WanGP must keep the Host header.")


def create_app(server_config: dict, locked: bool = False) -> FastAPI:
    app = FastAPI(title="Deepy Jobs", docs_url=None, redoc_url=None, openapi_url=None, dependencies=[Depends(_own_page)])
    add_routes(app, server_config=server_config, locked=locked)

    def find(identity: str):
        library = publications.library()
        try:
            return library, library.get(identity)
        except KeyError as error:
            raise HTTPException(404, str(error.args[0]))

    def filters(job: str = "", since: float | None = None, until: float | None = None, unread: bool = False, pinned: bool = False, q: str = Query("", max_length=200),
                sort: str = Query("date", pattern="^(date|title|job)$"), order: str = Query("desc", pattern="^(asc|desc)$")) -> dict:
        return dict(job=job, since=since, until=until, unread=unread, pinned=pinned, q=q, sort=sort, order=order)

    @app.exception_handler(scheduler.JobError)
    @app.exception_handler(OSError)  # a document of a job open in another program
    @app.exception_handler(RuntimeError)
    async def unavailable(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/", response_class=HTMLResponse)
    def index():
        page = WEB.joinpath("index.html").read_text(encoding="utf-8")
        for name, path in ASSETS.items():
            page = page.replace(f"assets/{name}", f"assets/{name}?v={path.stat().st_mtime_ns}")
        return HTMLResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{name}")
    def asset(name: str):
        if name not in ASSETS:
            raise HTTPException(404)
        return FileResponse(ASSETS[name], headers={"Cache-Control": "no-cache"})

    @app.get("/api/list")
    def search(request: Request, chosen: dict = Depends(filters), page: int = 1):
        library = publications.library()
        return {**library.search(chosen, page), "jobs": library.sources(), "own_pc": _own_pc(request), "no_pdf": publications.pdf_unavailable()}

    @app.get("/api/item/{identity}")
    def item(identity: str, chosen: dict = Depends(filters)):
        library, row = find(identity)
        around = library.neighbours(identity, chosen)
        return {**{key: value for key, value in row.items() if key not in ("folder", "search_text")}, "files": [{"name": file["name"], "size": file["size"]} for file in library.attachments(row)], **around}

    @app.get("/doc/{identity}/")
    def document(identity: str, theme: str = ""):
        library, row = find(identity)
        return HTMLResponse(library.document(row, theme), headers=DOCUMENT_HEADERS)

    @app.get("/doc/{identity}/files/{name}")
    def attachment(identity: str, name: str, download: bool = False):
        library, row = find(identity)
        if name not in {file["name"] for file in library.attachments(row)}:
            raise HTTPException(404)
        return FileResponse(library.folder(row) / "files" / name, filename=name, content_disposition_type="attachment" if download else "inline", headers=DOCUMENT_HEADERS)

    @app.get("/pdf/{identity}")
    def pdf(identity: str):
        library, row = find(identity)
        return FileResponse(library.pdf(identity), filename=f"{safe_name(row['title'])}.pdf", media_type="application/pdf", headers={"Cache-Control": "private, no-cache"})

    @app.get("/zip/{identity}")
    def bundle(identity: str):
        library, row = find(identity)
        folder = library.folder(row)
        handle, path = tempfile.mkstemp(prefix=".tmp-", suffix=".zip", dir=library.root)
        os.close(handle)
        try:
            with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
                for source in (folder / "document.md", folder / "document.pdf", *sorted((folder / "files").iterdir())):
                    if source.is_file():
                        archive.write(source, source.name if source.parent == folder else f"files/{source.name}")
        except BaseException:
            os.remove(path)
            raise
        return FileResponse(path, filename=f"{safe_name(row['title'])}.zip", media_type="application/zip", background=BackgroundTask(os.remove, path))

    @app.post("/api/mark")
    def mark(selection: Marks):
        publications.library().mark(selection.ids, read=selection.read, pinned=selection.pinned)
        return {"unread": publications.library().unread()}

    @app.post("/api/delete")
    def delete(selection: Selection):
        publications.library().delete(selection.ids)
        return {"unread": publications.library().unread()}

    @app.post("/api/folder/{identity}")
    def open_folder(identity: str, request: Request):
        if not _own_pc(request):
            raise HTTPException(403, "Folders open only from a browser on the PC that runs WanGP.")
        library, row = find(identity)
        folder = library.folder(row)
        if sys.platform == "win32":
            os.startfile(folder)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])
        return {}

    return app
