# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The documents Deepy Prime publishes, from the chat or from a scheduled run: a SQLite index beside one folder per publication (the Markdown,
its PDF and its attachments), all under the Deepy sessions folder. The index also holds the scheduler's jobs and runs (shared.deepy.scheduler)."""
import contextlib
import html
import json
import queue
import re
import shutil
import sqlite3
import threading
import time
import traceback
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import markdown
from markdown.treeprocessors import Treeprocessor

from shared.deepy import session_store
from shared.utils.readable_paths import safe_name

PAGE = 50
MAX_TITLE, MAX_SUMMARY, MAX_TEXT = 120, 300, 2_000_000
MAX_ATTACHMENTS, MAX_ATTACHMENT_BYTES = 20, 2 * 1024 ** 3
WEB_PATH = "/publications"
VIDEO, AUDIO = {".mp4", ".webm", ".mov", ".mkv", ".m4v"}, {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus"}
IMAGE = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".bmp", ".svg"}
CONTENT_POLICY = "default-src 'none'; img-src 'self'; media-src 'self'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'; sandbox allow-same-origin allow-popups allow-popups-to-escape-sandbox"
SORTS = {"date": "created_at", "title": "title COLLATE NOCASE", "job": "job_name COLLATE NOCASE"}
SCHEMA = (
    "CREATE TABLE jobs (id TEXT PRIMARY KEY, name TEXT NOT NULL, enabled INTEGER NOT NULL, definition TEXT NOT NULL, next_due REAL, failures INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL)",
    "CREATE TABLE runs (id TEXT PRIMARY KEY, job_id TEXT NOT NULL, due_at REAL NOT NULL, status TEXT NOT NULL, started_at REAL, finished_at REAL, attempts INTEGER NOT NULL DEFAULT 0, detail TEXT, UNIQUE (job_id, due_at))",
    "CREATE TABLE publications (id TEXT PRIMARY KEY, run_id TEXT, job_id TEXT, job_name TEXT, title TEXT NOT NULL, summary TEXT NOT NULL, folder TEXT NOT NULL, attachments INTEGER NOT NULL DEFAULT 0, "
    "has_pdf INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, read_at REAL, pinned INTEGER NOT NULL DEFAULT 0, search_text TEXT NOT NULL)",
    "CREATE TABLE lease (id INTEGER PRIMARY KEY CHECK (id = 1), owner TEXT NOT NULL, heartbeat REAL NOT NULL)",
    "CREATE INDEX publications_by_date ON publications (created_at DESC)",
    "CREATE INDEX publications_by_job ON publications (job_id, created_at DESC)",
)


def plain(text: str) -> str:
    """Lower case without accents, for the search."""
    return "".join(char for char in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(char))


class _Targets(Treeprocessor):
    """Images and links of a document: its attachments by name, the web for links, nothing else."""
    def __init__(self, md, names, printed):
        super().__init__(md)
        self.names, self.printed, self.missing = names, printed, []

    def run(self, root):
        for node in root.iter():
            if node.tag == "a":
                target = node.get("href", "")
                name = self.names.get(unquote(target))
                if name:
                    node.set("href", "files/" + quote(name))
                elif urlsplit(target).scheme.lower() not in ("http", "https", "mailto"):
                    del node.attrib["href"]
                node.set("target", "_blank")
                node.set("rel", "noopener noreferrer")
            elif node.tag == "img":
                name = self.names.get(unquote(node.get("src", "")))
                if name is None:
                    self.missing.append(node.get("src", ""))
                    continue
                kind = Path(name).suffix.lower()
                node.set("src", "files/" + quote(name))
                if kind in VIDEO | AUDIO:
                    label = node.attrib.pop("alt", "") or name
                    if self.printed:
                        node.tag, node.text = "em", f"{label} ({name})"
                        node.attrib.clear()
                    else:
                        node.tag = "video" if kind in VIDEO else "audio"
                        node.text = label
                        node.set("controls", "controls")
                        node.set("preload", "metadata")


def body_html(text: str, names: dict[str, str], *, printed: bool = False) -> tuple[str, list[str]]:
    """The document's HTML and the images it names without an attachment. Raw HTML is shown as text."""
    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "toc"], output_format="html")
    md.preprocessors.deregister("html_block")
    md.inlinePatterns.deregister("html")
    targets = _Targets(md, names, printed)
    md.treeprocessors.register(targets, "publication_targets", 1)
    return md.convert(text), targets.missing


STYLE = """:root{color-scheme:light dark;--text:#1d2028;--muted:#666d7c;--line:#d9dce4;--soft:#f3f4f8;--link:#2457c5;--page:#fff}
:root[data-theme=dark]{--text:#e8eaf0;--muted:#9aa1b1;--line:#343946;--soft:#1f232d;--link:#8ab4ff;--page:#14171f}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
body{margin:0;background:var(--page);color:var(--text);font:16px/1.62 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow-wrap:anywhere}
main{max-width:46rem;margin:0 auto;padding:28px 24px 60px}h1,h2,h3,h4{line-height:1.25;margin:1.6em 0 .5em}h1.title{font-size:1.9rem;margin:0 0 .2em}
.date{color:var(--muted);margin:0 0 2em;font-size:.92rem}a{color:var(--link)}img,video{max-width:100%;height:auto;border-radius:8px}audio{width:100%}
table{border-collapse:collapse;display:block;overflow-x:auto}th,td{border:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}th{background:var(--soft)}
code{background:var(--soft);padding:.1em .35em;border-radius:4px;font-size:.9em}pre{background:var(--soft);padding:14px;border-radius:8px;overflow-x:auto}pre code{padding:0;background:none}
blockquote{margin:1em 0;padding:.1em 1em;border-left:4px solid var(--line);color:var(--muted)}hr{border:0;border-top:1px solid var(--line);margin:2em 0}
@media print{main{max-width:none;padding:0}body{font-size:11pt}h1,h2,h3{break-after:avoid}img,tr,pre{break-inside:avoid}pre{white-space:pre-wrap}table{display:table}}"""


def _names(attachments: list[dict]) -> dict[str, str]:
    """What a text may call each attachment: its file name, or the reference Deepy attached it with."""
    return {key: item["name"] for item in attachments for key in (item.get("reference", ""), item["name"]) if key}


class Library:
    """The publications under one Deepy sessions folder. Every method opens its own connection: threads and processes share the file."""

    def __init__(self, sessions_root: Path):
        self.root = Path(sessions_root) / session_store.PUBLICATIONS_FOLDER
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "library.sqlite3"
        with self.transaction() as db:
            if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                for statement in SCHEMA:
                    db.execute(statement)
                db.execute("PRAGMA user_version = 1")
        for leftover in self.root.glob(".tmp-*"):  # a publication the PC stopped in the middle of
            if time.time() - leftover.stat().st_mtime > 86400:
                shutil.rmtree(leftover, ignore_errors=True)

    @contextlib.contextmanager
    def transaction(self):
        with contextlib.closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db

    def query(self, sql, values=()) -> list[dict]:
        with contextlib.closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(sql, values)]

    # Publishing

    def publish(self, title: str, summary: str, text: str, attachments=(), *, job: dict | None = None, run_id: str | None = None) -> dict:
        """attachments: (reference, path) pairs. A second publication of a run replaces the first."""
        title, summary = " ".join(title.split()), " ".join(summary.split())
        for label, value, limit in (("title", title, MAX_TITLE), ("summary", summary, MAX_SUMMARY), ("text", text.strip(), MAX_TEXT)):
            if not value or len(value) > limit:
                raise ValueError(f"{label} needs 1 to {limit} characters (this one has {len(value)}). Nothing was published.")
        if len(attachments) > MAX_ATTACHMENTS or sum(Path(path).stat().st_size for _reference, path in attachments) > MAX_ATTACHMENT_BYTES:
            raise ValueError(f"A publication holds at most {MAX_ATTACHMENTS} attachments and 2 GB in all. Nothing was published.")
        files, used = [], set()
        for reference, path in attachments:
            source = Path(path)
            stem, name, number = safe_name(source.stem), safe_name(source.stem) + source.suffix, 2
            while name.casefold() in used:
                name, number = f"{stem} ({number}){source.suffix}", number + 1
            used.add(name.casefold())
            files.append({"name": name, "reference": str(reference), "source": source})
        missing = body_html(text, _names(files))[1]
        if missing:
            raise ValueError(f"The text shows {', '.join(missing[:5])}, which is not among the attachments. Add the file to attachments and name it in the text, web images included (download them first). Nothing was published.")
        created, identity = time.time(), uuid.uuid4().hex[:12]
        day = datetime.fromtimestamp(created)
        folder = Path(f"{day:%Y-%m}") / f"{day:%Y-%m-%d %H%M} {safe_name(title)[:60].strip(' .')}-{identity[:8]}"
        temporary = self.root / f".tmp-{identity}"
        try:
            (temporary / "files").mkdir(parents=True)
            for item in files:
                shutil.copy2(item.pop("source"), temporary / "files" / item["name"])
            (temporary / "document.md").write_text(text, encoding="utf-8", newline="\n")
            (temporary / "publication.json").write_text(json.dumps({"title": title, "summary": summary, "created_at": created, "attachments": files}, ensure_ascii=False, indent=1), encoding="utf-8")
            (self.root / folder).parent.mkdir(exist_ok=True)
            temporary.rename(self.root / folder)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        with self.transaction() as db:
            replaced = [dict(row) for row in db.execute("SELECT id, folder FROM publications WHERE run_id = ?", (run_id,))] if run_id else []
            db.execute("DELETE FROM publications WHERE run_id = ?", (run_id,))
            db.execute("INSERT INTO publications (id, run_id, job_id, job_name, title, summary, folder, attachments, created_at, search_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (identity, run_id, job and job["id"], job and job["name"], title, summary, folder.as_posix(), len(files), created, plain(f"{title}\n{summary}\n{text}")))
        self._remove_folders(replaced)
        changed()
        return self.get(identity)

    # Reading

    def get(self, identity: str) -> dict:
        rows = self.query("SELECT * FROM publications WHERE id = ?", (identity,))
        if not rows:
            raise KeyError("This publication no longer exists.")
        return rows[0]

    def folder(self, row: dict) -> Path:
        return self.root / row["folder"]

    def attachments(self, row: dict) -> list[dict]:
        folder = self.folder(row)
        return [{**item, "size": (folder / "files" / item["name"]).stat().st_size} for item in json.loads((folder / "publication.json").read_text(encoding="utf-8"))["attachments"]]

    def document(self, row: dict, theme: str = "", printed: bool = False) -> str:
        """The page the reader frames and the PDF prints."""
        body, _missing = body_html((self.folder(row) / "document.md").read_text(encoding="utf-8"), _names(self.attachments(row)), printed=printed)
        date = datetime.fromtimestamp(row["created_at"]).strftime("%Y-%m-%d %H:%M")
        source = f" - {html.escape(row['job_name'])}" if row["job_name"] else ""
        own_title = re.match(r"\s*<h1[^>]*>(.*?)</h1>", body, re.S)
        if own_title and plain(re.sub(r"<[^>]+>", "", html.unescape(own_title[1]))).strip() == plain(row["title"]):
            heading, body = own_title[0], body[own_title.end():]
        else:
            heading = f'<h1 class="title">{html.escape(row["title"])}</h1>'
        return (f'<!doctype html><html{f""" data-theme="{theme}" """ if theme in ("dark", "light") else ""}><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
                f'<title>{html.escape(row["title"])}</title><style>{STYLE}</style></head><body><main>{heading}<p class="date">{date}{source}</p>{body}</main></body></html>')

    @staticmethod
    def _where(filters: dict) -> tuple[str, list]:
        clauses, values = ["1"], []
        job = filters.get("job")
        if job == "chat":
            clauses.append("job_id IS NULL")
        elif job:
            clauses.append("job_id = ?")
            values.append(job)
        for key, comparison in (("since", ">="), ("until", "<")):
            if filters.get(key) is not None:
                clauses.append(f"created_at {comparison} ?")
                values.append(float(filters[key]))
        if filters.get("unread"):
            clauses.append("read_at IS NULL")
        if filters.get("pinned"):
            clauses.append("pinned = 1")
        for word in plain(filters.get("q") or "").split():
            clauses.append("search_text LIKE ? ESCAPE '\\'")
            values.append("%" + re.sub(r"([\\%_])", r"\\\1", word) + "%")
        return " AND ".join(clauses), values

    @staticmethod
    def _order(filters: dict) -> str:
        direction = "ASC" if filters.get("order") == "asc" else "DESC"
        return f"{SORTS[filters.get('sort') or 'date']} {direction}, created_at DESC, id"

    def search(self, filters: dict, page: int = 1) -> dict:
        where, values = self._where(filters)
        total = self.query(f"SELECT COUNT(*) AS n FROM publications WHERE {where}", values)[0]["n"]
        pages = max(1, -(-total // PAGE))
        page = min(max(1, page), pages)
        rows = self.query(f"SELECT id, job_id, job_name, title, summary, attachments, has_pdf, created_at, read_at, pinned FROM publications WHERE {where} ORDER BY {self._order(filters)} LIMIT ? OFFSET ?", [*values, PAGE, (page - 1) * PAGE])
        return {"items": rows, "total": total, "page": page, "pages": pages, "unread": self.unread()}

    def neighbours(self, identity: str, filters: dict) -> dict:
        """The publications before and after one in the current filter."""
        where, values = self._where(filters)
        ids = [row["id"] for row in self.query(f"SELECT id FROM publications WHERE {where} ORDER BY {self._order(filters)}", values)]
        if identity not in ids:
            return {"previous": None, "next": None}
        index = ids.index(identity)
        return {"previous": ids[index - 1] if index else None, "next": ids[index + 1] if index + 1 < len(ids) else None}

    def job_names(self) -> dict[str, str]:
        return {row["id"]: row["name"] for row in self.query("SELECT id, name FROM jobs")}

    def sources(self) -> list[dict]:
        """The jobs publications can be filtered by, deleted ones under their last name."""
        live = self.job_names()
        published = self.query("SELECT job_id, job_name, MAX(created_at) AS last FROM publications WHERE job_id IS NOT NULL GROUP BY job_id")
        items = [{"id": row["job_id"], "name": live.get(row["job_id"], row["job_name"]), "deleted": row["job_id"] not in live} for row in published]
        return sorted(items, key=lambda item: (item["deleted"], item["name"].casefold()))

    def unread(self) -> int:
        return self.query("SELECT COUNT(*) AS n FROM publications WHERE read_at IS NULL")[0]["n"]

    # Changing

    def mark(self, ids: list[str], *, read: bool | None = None, pinned: bool | None = None) -> None:
        marks = ",".join("?" * len(ids))
        with self.transaction() as db:
            if read is not None:
                db.execute(f"UPDATE publications SET read_at = {'COALESCE(read_at, ?)' if read else 'NULL'} WHERE id IN ({marks})", [*([time.time()] if read else []), *ids])
            if pinned is not None:
                db.execute(f"UPDATE publications SET pinned = ? WHERE id IN ({marks})", [int(pinned), *ids])
        changed()

    def delete(self, ids: list[str]) -> None:
        marks = ",".join("?" * len(ids))
        with self.transaction() as db:
            rows = [dict(row) for row in db.execute(f"SELECT id, folder FROM publications WHERE id IN ({marks})", ids)]
            db.execute(f"DELETE FROM publications WHERE id IN ({marks})", ids)
        self._remove_folders(rows)
        changed()

    def _remove_folders(self, rows):
        for row in rows:
            folder = self.folder(row)
            shutil.rmtree(folder, ignore_errors=True)
            with contextlib.suppress(OSError):  # the month's last one
                folder.parent.rmdir()

    # PDF

    def pdf(self, identity: str) -> Path:
        """The publication's PDF, made on the first request."""
        with _pdf_lock:
            row = self.get(identity)
            target = self.folder(row) / "document.pdf"
            if not row["has_pdf"] or not target.is_file():
                print_pdf(self.document(row, "light", printed=True), self.folder(row) / "files", target)
                with self.transaction() as db:
                    db.execute("UPDATE publications SET has_pdf = 1 WHERE id = ?", (identity,))
            return target


_libraries: dict[Path, Library] = {}
_library_lock, _pdf_lock = threading.Lock(), threading.Lock()
_listeners: list = []
_pdf_queue: queue.Queue = queue.Queue()
_pdf_worker: threading.Thread | None = None


def library() -> Library:
    root = session_store.sessions_root()
    with _library_lock:
        if root not in _libraries:
            _libraries[root] = Library(root)
        return _libraries[root]


def on_change(listener) -> None:
    """listener() runs after any change of the library made by this server."""
    _listeners.append(listener)


def off_change(listener) -> None:
    with contextlib.suppress(ValueError):  # a service can be closed twice
        _listeners.remove(listener)


def changed() -> None:
    for listener in list(_listeners):
        try:
            listener()
        except Exception:
            traceback.print_exc()


def pdf_unavailable() -> str:
    """Why no PDF can be made here, empty when it can."""
    from shared.deepy import web_screenshot

    if not web_screenshot.available():
        return "PDF files need the playwright package, from WanGP's requirements."
    return "" if web_screenshot.system_browser() else "PDF files need Microsoft Edge, Google Chrome or Chromium on the PC that runs WanGP."


def print_pdf(page: str, files: Path, target: Path) -> None:
    """The browser prints the page with its own files only: any other request is refused and no script runs."""
    from shared.deepy import web_screenshot

    reason = pdf_unavailable()
    if reason:
        raise RuntimeError(reason)
    origin = "http://publication.invalid/"

    async def work():
        from playwright.async_api import async_playwright

        async def serve(route, request):
            name = unquote(request.url.removeprefix(origin + "files/"))
            if request.url == origin:
                await route.fulfill(body=page, content_type="text/html; charset=utf-8")
            elif request.url.startswith(origin + "files/") and Path(name).name == name and (files / name).is_file():
                await route.fulfill(path=files / name)
            else:
                await route.abort("blockedbyclient")

        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(executable_path=web_screenshot.system_browser(), headless=True, args=["--host-resolver-rules=MAP * ~NOTFOUND"])
            try:
                context = await browser.new_context(java_script_enabled=False, service_workers="block")
                await context.route("**/*", serve)
                sheet = await context.new_page()
                await sheet.goto(origin, wait_until="load", timeout=60000)
                await sheet.pdf(path=str(temporary), format="A4", print_background=True, margin={"top": "18mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
            finally:
                await browser.close()

    temporary = target.with_suffix(".tmp")
    web_screenshot.run_on_own_loop(work, "publication-pdf")
    temporary.replace(target)


def make_pdf_later(identity: str, then=None) -> None:
    """In the background, one at a time. then(path or None) follows."""
    global _pdf_worker
    _pdf_queue.put((library(), identity, then))
    with _library_lock:
        if _pdf_worker is None or not _pdf_worker.is_alive():
            _pdf_worker = threading.Thread(target=_make_pdfs, name="Deepy publication PDF", daemon=True)
            _pdf_worker.start()


def _make_pdfs():
    while True:
        source, identity, then = _pdf_queue.get()
        path = None
        try:
            if not pdf_unavailable():
                path = source.pdf(identity)
                changed()
        except KeyError:
            pass  # deleted or replaced meanwhile
        except Exception as error:
            print(f"The PDF of a publication could not be made: {error}")
        if then is not None:
            try:
                then(path)
            except Exception:
                traceback.print_exc()


class Publisher:
    """What wangp_session's publish action does for the chat; the scheduler gives its runs their own (shared.deepy.scheduler)."""
    scheduled = False

    def publish(self, title, summary, text, attachments):
        row = library().publish(title, summary, text, attachments)
        make_pdf_later(row["id"])
        return row
