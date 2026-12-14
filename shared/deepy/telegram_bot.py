# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A small Telegram bridge to the Deepy Web app.

The bot uses only the standard library: it long-polls the Telegram Bot API and forwards text and image uploads to the
Deepy HTTP API served by WanGP (``/deepy/deepy_api``). It keeps one Deepy conversation, like the browser's Deepy app, and
sends the final assistant text plus any images generated during the turn back to Telegram.

Run it on a machine that can reach WanGP (the rig itself, or a small always-on host):

    TELEGRAM_BOT_TOKEN=... TELEGRAM_ALLOWED_USER_IDS=123456789 \
        python scripts/telegram_deepy_bot.py --wangp-url http://127.0.0.1:7860

If WanGP uses ``--auth``, pass its web password in ``WANGP_PASSWORD`` (or ``--password``). Deepy's web login is the same
password; the bot signs in once and reuses the session cookie.
"""
from __future__ import annotations

import argparse
import http.client
import http.cookiejar
import json
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

DEFAULT_WANGP_URL = "http://127.0.0.1:7860"
DEFAULT_TELEGRAM_API = "https://api.telegram.org"
MAX_TELEGRAM_TEXT = 4000  # Telegram rejects more than 4096 UTF-16 code units
MAX_CAPTION = 1000
DEFAULT_REQUEST_TIMEOUT = 4 * 60 * 60.0  # long video generations can run for hours
DEFAULT_POLL_INTERVAL = 2.0
MAX_TELEGRAM_DOWNLOAD = 20 * 1024 * 1024  # public Bot API getFile limit
DEFAULT_MAX_UPLOAD_MB = 50  # public Bot API limit; a local Bot API server with --local allows 2000
MAX_TELEGRAM_UPLOAD = 50 * 1024 * 1024
DEFAULT_DOWNLOAD_FORMAT = "bv*[height<=720]+ba/b[height<=720]/b"
WANGP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOWNLOAD_DIR = str(WANGP_ROOT / "outputs" / "telegram")
URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
DOWNLOAD_WORDS = re.compile(r"\b(скачай|скачать|закачай|закачать|загрузи|загрузить|download|yt-dlp|dl)\b", re.IGNORECASE)
VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}


class BotError(RuntimeError):
    """A configuration, Telegram or Deepy failure that the bot can report to the user."""


class DeepyError(BotError):
    pass


class DeepyTimeout(DeepyError):
    pass


class TelegramError(BotError):
    pass


def parse_id_set(value: str | None) -> frozenset[int]:
    """Comma or whitespace separated Telegram ids; empty means no restriction in this field."""
    if not value:
        return frozenset()
    ids = set()
    for part in re.split(r"[\s,;]+", str(value).strip()):
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError as exc:
            raise ValueError(f"Expected a numeric Telegram id, got {part!r}.") from exc
    return frozenset(ids)


def normalise_base_url(value: str) -> str:
    """The WanGP web root, accepting either ``http://host:7860`` or ``http://host:7860/deepy``."""
    text = str(value or "").strip()
    if not text:
        text = DEFAULT_WANGP_URL
    if "://" not in text:
        text = "http://" + text
    parsed = urllib.parse.urlsplit(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Expected an http(s) WanGP URL, got {value!r}.")
    path = parsed.path.rstrip("/")
    if path.endswith("/deepy"):
        path = path[:-len("/deepy")].rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def _origin(root: str) -> str:
    parsed = urllib.parse.urlsplit(root)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


class _MarkdownBlocks(HTMLParser):
    """Collects the text of the answer blocks only, leaving reasoning and tool cards out."""
    _VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    _LINES = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.inside = False
        self.depth = 0

    def _line(self):
        if self.inside and self.parts and not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "div" and attributes.get("data-block-type") == "markdown":
            if self.inside:
                self.depth += 1
            else:
                self.inside, self.depth = True, 1
            return
        if not self.inside:
            return
        if tag in self._VOID:
            if tag in self._LINES or tag == "br":
                self._line()
            return
        self.depth += 1
        if tag in self._LINES or tag == "br" or tag in {"td", "th"}:
            self._line()
            if tag in {"td", "th"}:
                self.parts.append(" ")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if self.inside and tag not in self._VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if not self.inside:
            return
        if tag in self._VOID:
            return
        if tag in self._LINES:
            self._line()
        self.depth -= 1
        if self.depth <= 0:
            self.inside = False
            self.depth = 0
            if self.parts and not self.parts[-1].endswith("\n\n"):
                self.parts.append("\n\n")

    def handle_data(self, data):
        if self.inside:
            self.parts.append(data)


class _AllText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(markup: str) -> str:
    """The visible answer of a Deepy message, without its tool/reasoning cards."""
    text = str(markup or "")
    parser = _MarkdownBlocks()
    parser.feed(text)
    result = "".join(parser.parts)
    if not result.strip():
        fallback = _AllText()
        fallback.feed(text)
        result = "".join(fallback.parts)
    result = re.sub(r"[ \t]+\n", "\n", result)
    result = re.sub(r"\n[ \t]+\n", "\n\n", result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def split_text(text: str, limit: int = MAX_TELEGRAM_TEXT) -> list[str]:
    """Split a reply on line and word boundaries into Telegram-sized parts."""
    text = str(text or "").strip()
    if not text:
        return []
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = text.rfind(" ", 0, limit)
        if cut <= 0:
            cut = limit
        chunk = text[:cut].rstrip()
        if chunk:
            chunks.append(chunk)
        text = text[cut:].lstrip("\n ")
    if text:
        chunks.append(text)
    return chunks


def state_event(state: dict[str, Any]) -> dict[str, Any]:
    """The sync event inside a Deepy snapshot (``state['chat']`` is a JSON string)."""
    chat = state.get("chat")
    if isinstance(chat, str):
        try:
            chat = json.loads(chat)
        except json.JSONDecodeError:
            return {}
    if not isinstance(chat, dict):
        return {}
    event = chat.get("event")
    if isinstance(event, dict):
        return event
    batch = chat.get("batch")
    if isinstance(batch, list):
        for item in reversed(batch):
            candidate = item.get("event") if isinstance(item, dict) else None
            if isinstance(candidate, dict) and candidate.get("type") == "sync":
                return candidate
    return {}


def state_messages(state: dict[str, Any]) -> list[dict[str, Any]]:
    messages = state_event(state).get("messages")
    return [message for message in messages if isinstance(message, dict)] if isinstance(messages, list) else []


def user_message_index(messages: list[dict[str, Any]], submission_id: str) -> int | None:
    for index, message in enumerate(messages):
        if message.get("client_submission_id") == submission_id:
            return index
    return None


def assistant_reply(messages: list[dict[str, Any]], submission_id: str) -> dict[str, Any] | None:
    index = user_message_index(messages, submission_id)
    if index is None:
        return None
    for message in reversed(messages[index + 1:]):
        if message.get("role") == "assistant" and not message.get("queued"):
            return message
    return None


def active_turn(state: dict[str, Any]) -> str:
    presentation = state_event(state).get("presentation")
    return str(presentation.get("active_message_id", "") or "") if isinstance(presentation, dict) else ""


def turn_finished(state: dict[str, Any]) -> bool:
    restoration = state.get("restoration")
    return not state.get("busy") and not (isinstance(restoration, dict) and restoration.get("pending")) and not active_turn(state)


def human_error(error: Exception) -> str:
    text = str(error).strip()
    return text or error.__class__.__name__


def is_transient_telegram_error(error: BaseException) -> bool:
    """A dropped connection, timeout, proxy hiccup or temporary Telegram failure: worth reconnecting."""
    if isinstance(error, TelegramError):
        text = str(error)
        if "Cannot reach Telegram" in text:
            return True
        match = re.search(r"HTTP (\d{3})", text)
        if match:
            code = int(match.group(1))
            return code in (409, 429) or code >= 500
        return False
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException, json.JSONDecodeError))


def reconnect_delay(failures: int) -> float:
    """1, 2, 4, ... seconds, capped at one minute."""
    return min(60.0, 2.0 ** min(max(0, int(failures) - 1), 6))


_LOG_LOCK = threading.Lock()


def _log_text(text: str, limit: int = 2000) -> str:
    body = str(text or "").strip()
    if len(body) > limit:
        body = body[:limit] + f"... ({len(body)} chars)"
    return body.replace("\n", "\n    ") if "\n" in body else body


def log_message(flow: str, chat_id: int, text: str, *, user_id: int | None = None, kind: str = "text") -> None:
    """Print a received, forwarded or sent message to the console (message contents included)."""
    target = f"[{flow}] chat={chat_id}"
    if user_id is not None:
        target += f" user={user_id}"
    body = _log_text(text)
    with _LOG_LOCK:
        print(f"{time.strftime('%H:%M:%S')} {target} {kind}: {body}", flush=True)


def find_download_url(text: str) -> str | None:
    """The first http(s) URL in a message, without trailing punctuation."""
    match = URL_RE.search(str(text or ""))
    return match.group(0).rstrip(".,;:!?)]}>'\"") if match else None


def download_request(text: str) -> str | None:
    """A URL to download: a bare link or a link with a download word such as 'скачай' or 'загрузи'."""
    value = str(text or "").strip()
    url = find_download_url(value)
    if not url:
        return None
    without_url = URL_RE.sub(" ", value).strip(" \t\r\n.,;:!?()[]{}")
    if not without_url or DOWNLOAD_WORDS.search(value) or value == url:
        return url
    return None


def public_file_url(root_url: str, path: str | Path) -> str:
    """The WanGP/Gradio HTTP URL of a file under an allowed output path."""
    root = str(root_url or "").rstrip("/")
    return f"{root}/gradio_api/file=" + urllib.parse.quote(str(Path(path).resolve()), safe="")


def safe_media_filename(title: str, video_id: str | None, suffix: str) -> str:
    """A filename without spaces or path separators, keeping Unicode letters and adding the video id."""
    def slug(value: str | None) -> str:
        text = re.sub(r"[^\w.-]+", "_", str(value or "").strip(), flags=re.UNICODE)
        return re.sub(r"_+", "_", text).strip("._-")[:100]

    base = slug(title) or "video"
    identifier = slug(video_id)
    if identifier and identifier.casefold() not in base.casefold():
        base = f"{base}_{identifier}"[:120]
    return f"{base}{suffix}"


def find_ffmpeg() -> str | None:
    """A usable ffmpeg for yt-dlp merging, preferring the one bundled with imageio."""
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and Path(path).is_file():
            return path
    except Exception:
        pass
    path = shutil.which("ffmpeg")
    if path:
        return path
    bundled = Path(__file__).resolve().parents[2] / "ffmpeg_bins" / "ffmpeg"
    return str(bundled) if bundled.is_file() else None


def download_with_ytdlp(url: str, target_dir: str, format_selector: str, progress=None, proxy: str | None = "") -> tuple[Path, dict[str, Any]]:
    """Download one video with yt-dlp and return its local path and metadata. An empty proxy bypasses the environment proxy."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise BotError("yt-dlp не установлен. Выполни: .venv/bin/pip install yt-dlp") from exc
    target = Path(target_dir).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="yt-", dir=target))
    ffmpeg = find_ffmpeg()
    options = {
        "outtmpl": str(work / "%(title).120B [%(id)s].%(ext)s"),
        "format": format_selector if ffmpeg else "b[height<=720]/b",
        "noplaylist": True,
        "playlist_items": "1",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 5,
        "fragment_retries": 5,
        "socket_timeout": 30,
        "concurrent_fragment_downloads": 4,
        "overwrites": False,
        "proxy": proxy,
    }
    if ffmpeg:
        options["ffmpeg_location"] = ffmpeg
        options["merge_output_format"] = "mp4"
    if progress is not None:
        options["progress_hooks"] = [progress]
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True) or {}
    files = [path for path in work.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES]
    if not files:
        raise BotError("yt-dlp завершился, но видеофайл не найден.")
    path = max(files, key=lambda candidate: candidate.stat().st_size)
    metadata = info if isinstance(info, dict) else {}
    target_name = safe_media_filename(str(metadata.get("title") or path.stem), str(metadata.get("id") or ""), path.suffix)
    if target_name != path.name:
        renamed = path.with_name(target_name)
        index = 2
        while renamed.exists():
            renamed = path.with_name(f"{Path(target_name).stem}_{index}{path.suffix}")
            index += 1
        path.rename(renamed)
        path = renamed
    return path, metadata


def _encode_multipart(fields: dict[str, str], files: list[tuple[str, str, str, bytes]]) -> tuple[bytes, str]:
    boundary = "----WanGPTelegram" + uuid.uuid4().hex
    parts: list[bytes] = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )
    for name, filename, content_type, data in files:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8") + data + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class DeepyClient:
    """Signed-in access to the Deepy Web API on a running WanGP server."""

    def __init__(self, root_url: str, password: str | None = None, timeout: float = 60.0):
        self.root = normalise_base_url(root_url)
        self.origin = _origin(self.root)
        self.api = f"{self.root}/deepy/deepy_api"
        self.password = password or None
        self.timeout = timeout
        self._auth_lock = threading.Lock()
        self._logged_in = False
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    def _open(self, request: urllib.request.Request, timeout: float | None = None):
        try:
            return self.opener.open(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", "replace").strip()
            raise DeepyError(f"WanGP returned HTTP {exc.code}: {body or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise DeepyError(f"Cannot reach WanGP at {self.root}: {exc.reason}") from exc

    def _read_json(self, request: urllib.request.Request, timeout: float | None = None) -> Any:
        with self._open(request, timeout) as response:
            body = response.read()
        if not body:
            return {}
        try:
            return json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DeepyError(f"WanGP returned a non-JSON response: {body[:200]!r}") from exc

    def _request(self, method: str, url: str, payload: dict[str, Any] | None = None, timeout: float | None = None, retry_auth: bool = True) -> Any:
        headers = {"Accept": "application/json", "Origin": self.origin}
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            return self._read_json(request, timeout)
        except DeepyError as exc:
            if "HTTP 401" in str(exc) and not self.password:
                raise DeepyError("WanGP requires a password: set WANGP_PASSWORD or pass --password.") from exc
            if retry_auth and self.password and ("HTTP 401" in str(exc) or "HTTP 403" in str(exc)):
                self.login(force=True)
                request = urllib.request.Request(url, data=data, method=method, headers=headers)
                return self._read_json(request, timeout)
            raise

    def login(self, force: bool = False) -> None:
        if self._logged_in and not force:
            return
        if not self.password:
            return  # WanGP was started without --auth: its API is already open.
        with self._auth_lock:
            if self._logged_in and not force:
                return
            state_path = urllib.parse.urlsplit(f"{self.api}/state").path
            login_url = f"{self.root}/auth/login?" + urllib.parse.urlencode({"next": state_path})
            try:
                with self._open(urllib.request.Request(login_url, headers={"Accept": "text/html"})) as response:
                    page = response.read().decode("utf-8", "replace")
            except DeepyError as exc:
                if "HTTP 404" in str(exc):
                    self._logged_in = True  # the password was configured but the server has no --auth
                    return
                raise
            match = re.search(r'name="csrf"\s+value="([^"]+)"', page)
            if match is None:
                raise DeepyError("WanGP did not return its login form (is the password required?)")
            body = urllib.parse.urlencode({"csrf": match.group(1), "password": self.password}).encode("utf-8")
            request = urllib.request.Request(
                login_url,
                data=body,
                method="POST",
                headers={
                    "Accept": "text/html",
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Origin": self.origin,
                },
            )
            try:
                with self._open(request) as response:
                    response.read()
            except DeepyError as exc:
                raise DeepyError(f"WanGP login failed: {human_error(exc)}") from exc
            self._logged_in = True

    def state(self) -> dict[str, Any]:
        self.login()
        result = self._request("GET", f"{self.api}/state")
        return result if isinstance(result, dict) else {}

    def submit(self, text: str, submission_id: str) -> dict[str, Any]:
        self.login()
        result = self._request("POST", f"{self.api}/messages", {"text": text, "submission_id": submission_id})
        return result if isinstance(result, dict) else {}

    def control(self, action: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        self.login()
        result = self._request("POST", f"{self.api}/control", {"action": action, "payload": payload or {}})
        return result if isinstance(result, dict) else {}

    def upload_media(self, data: bytes, filename: str, content_type: str | None = None) -> str:
        self.login()
        content_type = content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        body, request_type = _encode_multipart({"from_chat": "true"}, [("file", filename, content_type, data)])
        request = urllib.request.Request(
            f"{self.api}/media",
            data=body,
            method="POST",
            headers={"Accept": "application/json", "Content-Type": request_type, "Origin": self.origin},
        )
        result = self._read_json(request)
        media_id = result.get("id") if isinstance(result, dict) else None
        if not media_id:
            raise DeepyError("WanGP did not return a media id for the upload.")
        return str(media_id)

    def gallery_url(self, item: dict[str, Any]) -> str:
        url = str(item.get("url") or "")
        if url.startswith(("http://", "https://")):
            return url
        return f"{self.root}/deepy/{url.lstrip('/')}"

    def download_media(self, item: dict[str, Any]) -> tuple[bytes, str]:
        url = self.gallery_url(item)
        request = urllib.request.Request(url, headers={"Accept": "*/*", "Origin": self.origin})
        with self._open(request, timeout=120) as response:
            data = response.read()
            content_type = response.headers.get_content_type() or "application/octet-stream"
        name = Path(urllib.parse.urlsplit(url).path).name or "media"
        return data, content_type or mimetypes.guess_type(name)[0] or "application/octet-stream"


class TelegramClient:
    def __init__(self, token: str, api_base: str = DEFAULT_TELEGRAM_API, timeout: float = 60.0):
        token = str(token or "").strip()
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN is empty.")
        self.token = token
        self.api = f"{api_base.rstrip('/')}/bot{token}"
        self.file_api = f"{api_base.rstrip('/')}/file/bot{token}"
        self.timeout = timeout

    def _open(self, request: urllib.request.Request, timeout: float | None = None):
        try:
            return urllib.request.urlopen(request, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", "replace").strip()
            raise TelegramError(f"Telegram returned HTTP {exc.code}: {body or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise TelegramError(f"Cannot reach Telegram: {exc.reason}") from exc

    @staticmethod
    def _result(response) -> Any:
        with response:
            payload = json.loads(response.read().decode("utf-8"))
        if not payload.get("ok"):
            raise TelegramError(str(payload.get("description") or "Telegram request failed."))
        return payload.get("result")

    def call(self, method: str, payload: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        data = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.api}/{method}",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        return self._result(self._open(request, timeout))

    def upload_timeout(self, size: int, timeout: float | None = None) -> float:
        """A generous timeout for large uploads, about 0.5 MB/s plus startup."""
        if timeout is not None:
            return float(timeout)
        return max(300.0, 120.0 + max(0, int(size)) / (512 * 1024))

    def call_multipart(self, method: str, fields: dict[str, str], files: list[tuple[str, str, str, bytes]], timeout: float | None = None) -> Any:
        body, content_type = _encode_multipart(fields, files)
        request = urllib.request.Request(
            f"{self.api}/{method}",
            data=body,
            method="POST",
            headers={"Content-Type": content_type, "Accept": "application/json"},
        )
        return self._result(self._open(request, timeout or self.upload_timeout(len(body))))

    def call_multipart_file(self, method: str, fields: dict[str, str], field_name: str, path: str | Path, content_type: str | None = None, timeout: float | None = None) -> Any:
        """Stream one file from disk instead of building the whole multipart body in memory."""
        file_path = Path(path)
        boundary = "----WanGPTelegram" + uuid.uuid4().hex
        head_parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
            for name, value in fields.items()
        ]
        filename = file_path.name.replace('"', "_")
        head = b"".join(head_parts) + (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {content_type or 'application/octet-stream'}\r\n\r\n"
        ).encode("utf-8")
        tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
        size = file_path.stat().st_size
        parsed = urllib.parse.urlsplit(f"{self.api}/{method}")
        connection_class = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        connection = connection_class(parsed.hostname, parsed.port, timeout=self.upload_timeout(size, timeout))
        try:
            connection.putrequest("POST", parsed.path)
            connection.putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
            connection.putheader("Content-Length", str(len(head) + size + len(tail)))
            connection.putheader("Accept", "application/json")
            connection.endheaders()
            connection.send(head)
            with file_path.open("rb") as reader:
                while chunk := reader.read(1024 * 1024):
                    connection.send(chunk)
            connection.send(tail)
            response = connection.getresponse()
            status = response.status
            body = response.read()
        finally:
            connection.close()
        if status >= 400:
            raise TelegramError(f"Telegram returned HTTP {status}: {body[:4096].decode('utf-8', 'replace')}")
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TelegramError("Telegram returned a non-JSON upload response.") from exc
        if not payload.get("ok"):
            raise TelegramError(str(payload.get("description") or "Telegram upload failed."))
        return payload.get("result")

    def get_me(self) -> dict[str, Any]:
        return self.call("getMe") or {}

    def delete_webhook(self) -> None:
        self.call("deleteWebhook", {"drop_pending_updates": False})

    def get_updates(self, offset: int | None, timeout: int = 25) -> list[dict[str, Any]]:
        payload = {"timeout": timeout, "allowed_updates": ["message"]}
        if offset is not None:
            payload["offset"] = offset
        result = self.call("getUpdates", payload, timeout=timeout + 10)
        return result if isinstance(result, list) else []

    def send_message(self, chat_id: int, text: str) -> None:
        for chunk in split_text(text):
            self.call("sendMessage", {"chat_id": chat_id, "text": chunk, "disable_web_page_preview": True})

    def send_chat_action(self, chat_id: int, action: str = "typing") -> None:
        self.call("sendChatAction", {"chat_id": chat_id, "action": action})

    def send_photo(self, chat_id: int, data: bytes, filename: str, content_type: str | None = None, caption: str | None = None) -> None:
        fields = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption[:MAX_CAPTION]
        self.call_multipart("sendPhoto", fields, [("photo", filename, content_type or "image/jpeg", data)])

    def send_document(self, chat_id: int, data: bytes, filename: str, content_type: str | None = None, caption: str | None = None) -> None:
        fields = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption[:MAX_CAPTION]
        self.call_multipart("sendDocument", fields, [("document", filename, content_type or "application/octet-stream", data)])

    def send_video(self, chat_id: int, data: bytes, filename: str, content_type: str | None = None, caption: str | None = None) -> None:
        fields = {"chat_id": str(chat_id), "supports_streaming": "true"}
        if caption:
            fields["caption"] = caption[:MAX_CAPTION]
        self.call_multipart("sendVideo", fields, [("video", filename, content_type or "video/mp4", data)])

    def send_video_file(self, chat_id: int, path: str | Path, content_type: str | None = None, caption: str | None = None) -> None:
        fields = {"chat_id": str(chat_id), "supports_streaming": "true"}
        if caption:
            fields["caption"] = caption[:MAX_CAPTION]
        self.call_multipart_file("sendVideo", fields, "video", path, content_type or "video/mp4")

    def send_document_file(self, chat_id: int, path: str | Path, content_type: str | None = None, caption: str | None = None) -> None:
        fields = {"chat_id": str(chat_id)}
        if caption:
            fields["caption"] = caption[:MAX_CAPTION]
        self.call_multipart_file("sendDocument", fields, "document", path, content_type or "application/octet-stream")

    def get_file_path(self, file_id: str) -> str:
        result = self.call("getFile", {"file_id": file_id}) or {}
        path = result.get("file_path")
        if not path:
            raise TelegramError("Telegram did not return a file path.")
        return str(path)

    def download_file(self, file_path: str) -> bytes:
        request = urllib.request.Request(f"{self.file_api}/{file_path}")
        with self._open(request, timeout=120) as response:
            data = response.read()
        if len(data) > MAX_TELEGRAM_DOWNLOAD:
            raise TelegramError("The Telegram file is larger than the bot download limit.")
        return data


class TypingIndicator:
    def __init__(self, telegram: TelegramClient, chat_id: int, action: str = "typing"):
        self.telegram = telegram
        self.chat_id = chat_id
        self.action = action
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="deepy-telegram-typing", daemon=True)

    def _run(self):
        while not self._stop.wait(4.0):
            try:
                self.telegram.send_chat_action(self.chat_id, self.action)
            except Exception:
                return

    def __enter__(self):
        try:
            self.telegram.send_chat_action(self.chat_id, self.action)
        except Exception:
            pass
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join(timeout=1.0)


@dataclass
class BotConfig:
    token: str
    wangp_url: str = DEFAULT_WANGP_URL
    password: str | None = None
    allowed_users: frozenset[int] = field(default_factory=frozenset)
    allowed_chats: frozenset[int] = field(default_factory=frozenset)
    allow_anyone: bool = False
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    poll_interval: float = DEFAULT_POLL_INTERVAL
    send_media: str = "images"  # images, all, or none
    telegram_api: str = DEFAULT_TELEGRAM_API
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB
    public_url: str = ""  # the browser-facing WanGP URL used in download links
    download_dir: str = DEFAULT_DOWNLOAD_DIR
    download_format: str = DEFAULT_DOWNLOAD_FORMAT
    download_proxy: str | None = ""  # empty = direct, ignoring HTTPS_PROXY; None = inherit the environment

    @property
    def max_upload_bytes(self) -> int:
        return max(1, int(self.max_upload_mb)) * 1024 * 1024

    def authorised(self, user_id: int, chat_id: int) -> bool:
        if self.allow_anyone:
            return True
        return user_id in self.allowed_users or chat_id in self.allowed_chats


class DeepyTelegramBot:
    def __init__(self, config: BotConfig):
        self.config = config
        self.telegram = TelegramClient(config.token, api_base=config.telegram_api)
        self.deepy = DeepyClient(config.wangp_url, password=config.password, timeout=60)
        self._turn_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="deepy-telegram")
        self._closing = False

    def _wait(self, seconds: float) -> None:
        """Sleep in short steps so a service stop is not delayed by a long reconnect backoff."""
        end = time.monotonic() + max(0.0, seconds)
        while not self._closing and time.monotonic() < end:
            time.sleep(min(1.0, max(0.0, end - time.monotonic())))

    def _connect(self) -> dict[str, Any]:
        failures = 0
        while not self._closing:
            try:
                me = self.telegram.get_me()
                self.telegram.delete_webhook()
                if failures:
                    print(f"[telegram] reconnected after {failures} failed attempt(s)", flush=True)
                return me
            except Exception as exc:
                if not is_transient_telegram_error(exc):
                    raise
                failures += 1
                delay = reconnect_delay(failures)
                print(f"[telegram] connect failed: {human_error(exc)}; retrying in {delay:.0f}s", file=sys.stderr, flush=True)
                self._wait(delay)
        raise TelegramError("Stopped while connecting to Telegram.")

    def run(self) -> None:
        me = self._connect()
        username = me.get("username") or me.get("first_name") or "bot"
        print(f"[telegram] @{username} is polling; Deepy at {self.deepy.root}", flush=True)
        if not self.config.allow_anyone and not self.config.allowed_users and not self.config.allowed_chats:
            print("[telegram] WARNING: no allowlist is configured; all messages are rejected. Set TELEGRAM_ALLOWED_USER_IDS.", flush=True)
        offset = None
        failures = 0
        try:
            while not self._closing:
                try:
                    updates = self.telegram.get_updates(offset, timeout=25)
                except Exception as exc:
                    if not is_transient_telegram_error(exc):
                        raise
                    failures += 1
                    delay = reconnect_delay(failures)
                    print(f"[telegram] connection lost: {human_error(exc)}; reconnecting in {delay:.0f}s", file=sys.stderr, flush=True)
                    self._wait(delay)
                    continue
                if failures:
                    print(f"[telegram] reconnected after {failures} failed attempt(s)", flush=True)
                    failures = 0
                for update in updates:
                    offset = int(update.get("update_id", 0)) + 1
                    self._executor.submit(self._handle_update, update)
        finally:
            self._closing = True
            self._executor.shutdown(wait=False, cancel_futures=True)

    def stop(self):
        self._closing = True

    def _reply(self, chat_id: int, text: str):
        log_message("telegram out", chat_id, text)
        for attempt in range(1, 5):
            try:
                self.telegram.send_message(chat_id, text)
                return
            except Exception as exc:
                if not is_transient_telegram_error(exc) or attempt == 4:
                    print(f"[telegram] sendMessage failed: {exc}", file=sys.stderr, flush=True)
                    return
                delay = min(10.0, 2.0 ** (attempt - 1))
                print(f"[telegram] send failed: {human_error(exc)}; retrying in {delay:.0f}s", file=sys.stderr, flush=True)
                time.sleep(delay)

    def _handle_update(self, update: dict[str, Any]) -> None:
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
        sender = message.get("from") if isinstance(message.get("from"), dict) else {}
        chat_id = int(chat.get("id", 0) or 0)
        user_id = int(sender.get("id", 0) or 0)
        if not chat_id:
            return
        if not self.config.authorised(user_id, chat_id):
            log_message("telegram in", chat_id, "access denied", user_id=user_id, kind="denied")
            self._reply(chat_id, f"Доступ запрещён.\nТвой Telegram user id: {user_id}\nChat id: {chat_id}")
            return
        telegram_text = str(message.get("text") or "").strip()
        caption = str(message.get("caption") or "").strip()
        photo = message.get("photo")
        document = message.get("document")
        if telegram_text.startswith("/"):
            log_message("telegram in", chat_id, telegram_text, user_id=user_id, kind="command")
            self._handle_command(chat_id, user_id, telegram_text)
            return
        if isinstance(photo, list) and photo:
            log_message("telegram in", chat_id, caption or "[photo]", user_id=user_id, kind="photo")
        elif isinstance(document, dict):
            log_message("telegram in", chat_id, caption or str(document.get("file_name") or "[document]"), user_id=user_id, kind="document")
        elif telegram_text:
            log_message("telegram in", chat_id, telegram_text, user_id=user_id, kind="text")
        else:
            log_message("telegram in", chat_id, "[unsupported message]", user_id=user_id, kind="message")
        text = telegram_text or caption
        try:
            if isinstance(photo, list) and photo:
                largest = photo[-1]
                data = self.telegram.download_file(self.telegram.get_file_path(str(largest.get("file_id", ""))))
                self.deepy.upload_media(data, "telegram-photo.jpg", "image/jpeg")
                log_message("deepy upload", chat_id, f"telegram-photo.jpg ({len(data)} bytes)", kind="image")
                text = text or "Опиши это изображение."
            elif isinstance(document, dict) and str(document.get("mime_type", "")).startswith("image/"):
                data = self.telegram.download_file(self.telegram.get_file_path(str(document.get("file_id", ""))))
                filename = str(document.get("file_name") or "telegram-image")
                self.deepy.upload_media(data, filename, str(document.get("mime_type") or None))
                log_message("deepy upload", chat_id, f"{filename} ({len(data)} bytes)", kind="image")
                text = text or "Опиши это изображение."
            elif isinstance(document, dict):
                self._reply(chat_id, "Пока поддерживаются только изображения (фото или файл с image/*).")
                return
            if not text:
                self._reply(chat_id, "Отправь текст, фото, изображение файлом или ссылку.")
                return
            if not photo and not document:
                download_url = download_request(text)
                if download_url:
                    self._download_video(chat_id, download_url)
                    return
            self._ask_deepy(chat_id, text)
        except (BotError, ValueError) as exc:
            self._reply(chat_id, f"Ошибка: {human_error(exc)}")
        except Exception as exc:
            print(f"[telegram] update failed: {exc}", file=sys.stderr, flush=True)
            self._reply(chat_id, f"Внутренняя ошибка бота: {human_error(exc)}")

    def _download_video(self, chat_id: int, url: str) -> None:
        log_message("yt-dlp", chat_id, url, kind="download")
        self._reply(chat_id, f"Скачиваю: {url}")
        state = {"time": 0.0, "percent": -10}

        def progress(data):
            if data.get("status") == "downloading":
                downloaded = int(data.get("downloaded_bytes") or 0)
                total = data.get("total_bytes") or data.get("total_bytes_estimate")
                if total:
                    percent = int(downloaded * 100 / int(total))
                    now = time.monotonic()
                    if percent >= state["percent"] + 10 or now - state["time"] >= 15:
                        log_message("yt-dlp", chat_id, f"{percent}% ({downloaded // 1048576} / {int(total) // 1048576} MB)", kind="progress")
                        state["percent"], state["time"] = percent, now
            elif data.get("status") == "finished":
                log_message("yt-dlp", chat_id, "download finished; post-processing", kind="progress")

        try:
            with TypingIndicator(self.telegram, chat_id, action="upload_video"):
                path, info = download_with_ytdlp(url, self.config.download_dir, self.config.download_format, progress, proxy=self.config.download_proxy)
        except Exception as exc:
            log_message("yt-dlp", chat_id, f"failed: {human_error(exc)}", kind="error")
            self._reply(chat_id, f"Не удалось скачать: {human_error(exc)}")
            return
        size = path.stat().st_size
        title = str(info.get("title") or path.stem).strip()
        caption = title
        duration = info.get("duration")
        if isinstance(duration, (int, float)) and duration > 0:
            caption += f"\n{int(duration // 60)}:{int(duration % 60):02d}"
        caption += f"\n{url}"
        link = public_file_url(self.config.public_url, path)
        limit = self.config.max_upload_bytes
        log_message("yt-dlp", chat_id, f"saved {path} ({size} bytes)", kind="done")
        if size > limit:
            self._reply(chat_id, f"Видео скачано, но {size // 1048576} MB больше лимита Telegram {self.config.max_upload_mb} MB.\nФайл: {path}\nСкачать через WanGP: {link}")
            return
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        log_message("telegram out", chat_id, f"{path.name} ({size} bytes)", kind="video")
        try:
            if path.suffix.lower() in {".mp4", ".m4v", ".mov"}:
                self.telegram.send_video_file(chat_id, path, content_type, caption)
            else:
                self.telegram.send_document_file(chat_id, path, content_type, caption)
        except Exception as exc:
            self._reply(chat_id, f"Видео скачано в {path}, но отправить в Telegram не удалось: {human_error(exc)}")
        self._reply(chat_id, f"Скачать через WanGP: {link}")

    def _handle_command(self, chat_id: int, user_id: int, text: str) -> None:
        command = text.split(None, 1)[0].split("@", 1)[0].lower()
        if command in {"/download", "/dl"}:
            url = find_download_url(text.partition(" ")[2])
            if not url:
                self._reply(chat_id, "Использование: /download <url>")
            else:
                self._download_video(chat_id, url)
            return
        if command in {"/start", "/help"}:
            self._reply(
                chat_id,
                "Я пересылаю сообщения в Deepy на WanGP.\n\n"
                "Напиши обычный текст или пришли изображение — Deepy ответит здесь.\n"
                "Пришли ссылку или напиши «скачай <url>» — бот скачает видео через yt-dlp.\n\n"
                "Команды:\n"
                "/download <url> — скачать видео через yt-dlp\n"
                "/new — начать новый диалог Deepy (сбросит общий диалог)\n"
                "/stop — остановить текущий ответ\n"
                "/status — состояние Deepy\n"
                "/id — показать Telegram id\n"
                "/help — эта справка",
            )
        elif command == "/id":
            self._reply(chat_id, f"user_id: {user_id}\nchat_id: {chat_id}")
        elif command == "/status":
            try:
                state = self.deepy.state()
                event = state_event(state)
                sessions = state.get("sessions") if isinstance(state.get("sessions"), list) else []
                title = state.get("active_session_title") or ""
                busy = "да" if state.get("busy") else "нет"
                self._reply(chat_id, f"Deepy: {'занят' if busy == 'да' else 'свободен'}\nСессия: {title or '—'}\nСообщений: {len(event.get('messages') or [])}\nСохранённых сессий: {len(sessions)}")
            except Exception as exc:
                self._reply(chat_id, f"Не удалось получить состояние Deepy: {human_error(exc)}")
        elif command == "/stop":
            try:
                self.deepy.control("stop")
                self._reply(chat_id, "Остановил текущий ответ Deepy.")
            except Exception as exc:
                self._reply(chat_id, f"Не удалось остановить: {human_error(exc)}")
        elif command == "/new":
            try:
                self.deepy.control("reset")
                self._reply(chat_id, "Диалог Deepy сброшен. Это влияет и на веб-интерфейс Deepy.")
            except Exception as exc:
                self._reply(chat_id, f"Не удалось сбросить диалог: {human_error(exc)}")
        else:
            self._reply(chat_id, "Неизвестная команда. Используй /help.")

    def _ask_deepy(self, chat_id: int, text: str) -> None:
        submission_id = uuid.uuid4().hex
        with self._turn_lock, TypingIndicator(self.telegram, chat_id):
            before = self.deepy.state()
            before_ids = {str(item.get("id")) for item in before.get("gallery", []) if isinstance(item, dict)}
            log_message("deepy request", chat_id, text, kind="text")
            self.deepy.submit(text, submission_id)
            state, reply = self._wait_for_reply(submission_id, chat_id)
            answer = html_to_text(str(reply.get("html", ""))) if reply else ""
            if not answer:
                answer = "Deepy завершил запрос без текстового ответа."
            log_message("deepy reply", chat_id, answer, kind="text")
            self._reply(chat_id, answer)
            self._send_new_media(chat_id, state, before_ids)

    def _wait_for_reply(self, submission_id: str, chat_id: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
        started = time.monotonic()
        deadline = None if self.config.request_timeout <= 0 else started + self.config.request_timeout
        last_report = 0.0
        while deadline is None or time.monotonic() < deadline:
            state = self.deepy.state()
            messages = state_messages(state)
            if user_message_index(messages, submission_id) is not None:
                reply = assistant_reply(messages, submission_id)
                if reply is not None and turn_finished(state):
                    return state, reply
            now = time.monotonic()
            if now - last_report >= 60.0:
                status = state_event(state).get("status") or {}
                text = str(status.get("text") or "").strip() if isinstance(status, dict) else ""
                elapsed = now - started
                log_message("deepy wait", chat_id, f"{elapsed / 60:.0f} min; {text or ('busy' if state.get('busy') else 'waiting')}", kind="status")
                last_report = now
            time.sleep(self.config.poll_interval)
        raise DeepyTimeout(f"Deepy не ответил за {self.config.request_timeout:.0f} секунд. Увеличь --timeout или поставь 0, чтобы ждать без ограничения.")

    def _send_new_media(self, chat_id: int, state: dict[str, Any], before_ids: set[str]) -> None:
        if self.config.send_media == "none":
            return
        gallery = state.get("gallery") if isinstance(state.get("gallery"), list) else []
        for item in gallery:
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("id") or "")
            if not item_id or item_id in before_ids:
                continue
            kind = str(item.get("kind") or "").lower()
            if self.config.send_media == "images" and kind != "image":
                continue
            name = str(item.get("name") or "generated")
            try:
                data, content_type = self.deepy.download_media(item)
                if not data:
                    continue
                limit = self.config.max_upload_bytes
                if kind == "image" or content_type.startswith("image/"):
                    filename = name if Path(name).suffix else name + ".jpg"
                    log_message("telegram out", chat_id, f"{filename} ({len(data)} bytes)", kind="photo")
                    self.telegram.send_photo(chat_id, data, filename, content_type)
                elif len(data) <= limit and content_type.startswith("video/"):
                    filename = name if Path(name).suffix else name + ".mp4"
                    log_message("telegram out", chat_id, f"{filename} ({len(data)} bytes)", kind="video")
                    self.telegram.send_video(chat_id, data, filename, content_type)
                elif len(data) <= limit:
                    log_message("telegram out", chat_id, f"{name} ({len(data)} bytes)", kind="document")
                    self.telegram.send_document(chat_id, data, name, content_type)
                else:
                    self._reply(chat_id, f"Новый файл Deepy слишком большой для Telegram: {name}")
            except Exception as exc:
                print(f"[telegram] media {item_id} failed: {exc}", file=sys.stderr, flush=True)
                self._reply(chat_id, f"Не удалось отправить файл {name}: {human_error(exc)}")


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def build_config(args) -> BotConfig:
    token = args.token or _env("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("Set TELEGRAM_BOT_TOKEN or pass --token.")
    wangp_url = args.wangp_url or _env("WANGP_URL") or _env("WANGP_DEEPY_URL") or DEFAULT_WANGP_URL
    public_url = args.public_url or _env("WANGP_PUBLIC_URL") or _env("TELEGRAM_PUBLIC_URL") or wangp_url
    password = args.password if args.password is not None else (_env("WANGP_PASSWORD") or _env("WANGP_DEEPY_PASSWORD"))
    allowed_users = parse_id_set(args.allowed_users if args.allowed_users is not None else _env("TELEGRAM_ALLOWED_USER_IDS"))
    allowed_chats = parse_id_set(args.allowed_chats if args.allowed_chats is not None else _env("TELEGRAM_ALLOWED_CHAT_IDS"))
    allow_anyone = bool(args.allow_anyone or (_env("TELEGRAM_ALLOW_ANYONE", "0") or "").lower() in {"1", "true", "yes", "on"})
    send_media = args.send_media or _env("TELEGRAM_SEND_MEDIA", "images")
    if send_media not in {"images", "all", "none"}:
        raise ValueError("--send-media must be images, all or none.")
    return BotConfig(
        token=token,
        wangp_url=normalise_base_url(wangp_url),
        password=password,
        allowed_users=allowed_users,
        allowed_chats=allowed_chats,
        allow_anyone=allow_anyone,
        request_timeout=float(args.timeout),
        poll_interval=float(args.poll_interval),
        send_media=send_media,
        telegram_api=args.telegram_api or _env("TELEGRAM_API_BASE") or DEFAULT_TELEGRAM_API,
        max_upload_mb=int(args.max_upload_mb),
        public_url=normalise_base_url(public_url),
        download_dir=args.download_dir or _env("TELEGRAM_DOWNLOAD_DIR") or DEFAULT_DOWNLOAD_DIR,
        download_format=args.download_format or _env("TELEGRAM_YTDLP_FORMAT") or DEFAULT_DOWNLOAD_FORMAT,
        download_proxy=args.download_proxy if args.download_proxy is not None else _env("TELEGRAM_DOWNLOAD_PROXY", ""),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Forward Telegram messages to WanGP Deepy.")
    parser.add_argument("--token", help="Telegram bot token (TELEGRAM_BOT_TOKEN)")
    parser.add_argument("--wangp-url", help="WanGP web root (WANGP_URL), for example http://127.0.0.1:7860")
    parser.add_argument("--public-url", help="Browser-facing WanGP URL for download links (WANGP_PUBLIC_URL)")
    parser.add_argument("--password", help="WanGP web password when --auth is enabled (WANGP_PASSWORD)")
    parser.add_argument("--allowed-users", help="Comma-separated Telegram user ids (TELEGRAM_ALLOWED_USER_IDS)")
    parser.add_argument("--allowed-chats", help="Comma-separated Telegram chat ids (TELEGRAM_ALLOWED_CHAT_IDS)")
    parser.add_argument("--allow-anyone", action="store_true", help="Allow any Telegram user (not recommended)")
    parser.add_argument("--timeout", type=float, default=float(_env("WANGP_DEEPY_TIMEOUT", DEFAULT_REQUEST_TIMEOUT)), help="Seconds to wait for Deepy; 0 waits without a limit")
    parser.add_argument("--poll-interval", type=float, default=float(_env("WANGP_DEEPY_POLL_INTERVAL", DEFAULT_POLL_INTERVAL)), help="Seconds between Deepy state polls")
    parser.add_argument("--send-media", choices=("images", "all", "none"), help="Send generated media back to Telegram")
    parser.add_argument("--download-dir", help="Where yt-dlp keeps downloaded videos (TELEGRAM_DOWNLOAD_DIR)")
    parser.add_argument("--download-format", help="yt-dlp format selector (TELEGRAM_YTDLP_FORMAT)")
    parser.add_argument("--download-proxy", help="Proxy for yt-dlp; empty (default) downloads directly, ignoring HTTPS_PROXY (TELEGRAM_DOWNLOAD_PROXY)")
    parser.add_argument("--telegram-api", help="Telegram Bot API base (TELEGRAM_API_BASE); a local Bot API server uses http://127.0.0.1:8088")
    parser.add_argument("--max-upload-mb", type=int, default=int(_env("TELEGRAM_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB)), help="Largest Telegram upload in MB (50 for the public API, up to 2000 for a local Bot API server)")
    args = parser.parse_args(argv)
    try:
        config = build_config(args)
        bot = DeepyTelegramBot(config)
    except (ValueError, TelegramError, DeepyError) as exc:
        print(f"telegram-deepy-bot: {human_error(exc)}", file=sys.stderr)
        return 2
    try:
        bot.run()
    except KeyboardInterrupt:
        bot.stop()
        print("\n[telegram] stopped", flush=True)
    except BotError as exc:
        print(f"telegram-deepy-bot: {human_error(exc)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
