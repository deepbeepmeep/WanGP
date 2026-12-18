# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The Avatar page's server: its files, its settings and avatars, the live session's controls and its events (a WebSocket)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from contextlib import suppress
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from shared.utils.app_outputs import extract_thumbnail, preview_path
from shared.utils.gallery_sources import APP_EXTENSIONS

from .engine import auto_profile_text, deepy_engine_choice, face_spec, render_plan
from .presets import USER_VOICES, VOICES
from .recorder import clip_video
from .store import IDLE_SETTINGS, MAX_GROUP, MEMORY_CHOICES, RENDER_MODES, RESOLUTIONS, UPSCALERS, WEB, WHILE_WORKING_CHOICES, saved_upscaling

GALLERY = Path(__file__).resolve().parents[2] / "shared" / "gradio"
GUIDE = Path(__file__).resolve().parents[2] / "docs" / "AVATAR.md"
SHARED_ASSETS = ("page_gpu.js", "confirm.js", "confirm.css", "media_viewer.js", "media_viewer.css", "image_zoom.js", "image_zoom.css")
ASSET = re.compile(r"(?:js|css)/[\w.-]+\.(?:js|css)|(?:portraits|voices|icons)/[\w.-]+\.(?:jpg|png|svg|mp3|ogg|wav)|[\w.-]+\.(?:svg|png)")
MEDIA_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".mp4", ".mov", ".webm", ".mkv", ".mp3", ".wav", ".ogg", ".flac", ".m4a"}
VOICE_TYPES = {".webm", ".ogg", ".wav", ".mp3", ".m4a", ".mp4", ".flac"}


class ConfigUpdate(BaseModel):
    mode: str | None = None
    solo: str | None = None
    group: list[str] | None = None
    resolution: str | None = None
    user_name: str | None = Field(default=None, max_length=40)
    idle_animation: bool | None = None
    kv_cache: str | None = None
    deepy_engine: str | None = None
    idle_audio: str | None = None
    idle_caption: str | None = None
    idle_reference: str | None = None
    idle_scratch: str | None = None
    memory_profile: float | str | None = None
    memory: str | None = None
    while_working: str | None = None
    weights: str | None = None
    voice_weights: str | None = None
    text_encoder: str | None = None
    upscaling: str | None = None
    upscaler: str | None = None

    @model_validator(mode="before")
    @classmethod
    def old_rendering_pair(cls, data):
        # A page opened before the update can still send the two original fields.
        if isinstance(data, dict) and ("refinement" in data or data.get("upscaling") in ("off", "half")):
            return dict(data, upscaling=saved_upscaling(data))
        return data


class Start(BaseModel):
    mode: str = "solo"
    cast: list[str] = Field(default_factory=list)
    rewind: str | None = None  # user message to replace
    replay: str | None = None  # user message to answer again
    conversation: str | None = None  # an id of the cast's, "new", or none for its latest


class DisplayedFrame(BaseModel):
    stream: str
    time: float = Field(ge=0, le=86400)


class PlaybackCursor(BaseModel):
    conversation: str
    line: str
    played: float = Field(ge=0, le=3600)
    chars: int = Field(ge=0, le=100000)
    frames: dict[str, DisplayedFrame] = Field(default_factory=dict, max_length=MAX_GROUP)


class Say(BaseModel):
    playback: PlaybackCursor | None = None
    text: str = Field(min_length=1, max_length=4000)
    started: float | None = None


def create_app(service) -> FastAPI:
    app = FastAPI(title="Avatar", docs_url=None, redoc_url=None, openapi_url=None)
    from . import diagnostics
    diagnostics.install(app, service)
    store = service.store
    # A tab survives a server restart and reconnects with its original JS modules.
    player_version = hashlib.sha256((WEB / "js/app.js").read_bytes() + (WEB / "js/player.js").read_bytes()).hexdigest()[:16]

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(RuntimeError)
    async def unavailable(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/", response_class=HTMLResponse)
    def index():
        page = (WEB / "index.html").read_text(encoding="utf-8")
        page = re.sub(r'href="(assets/)([^"?]+)"', lambda match: f'href="{match[1]}{match[2]}?v={(WEB / match[2]).stat().st_mtime_ns}"' if (WEB / match[2]).is_file() else match[0], page)
        page = page.replace('src="assets/js/app.js"', f'src="assets/js/app.js?v={player_version}"')
        page = page.replace("<!-- APP PLAYER -->", '<link rel="stylesheet" href="assets/app_player.css"><script defer src="assets/app_player.js"></script>')
        return HTMLResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/assets/{name:path}")
    def asset(name: str):
        if name in ("app_player.js", "app_player.css"):
            return FileResponse(GALLERY.parent / "deepy" / "web" / name, headers={"Cache-Control": "no-cache"})
        if name in SHARED_ASSETS:
            return FileResponse(GALLERY / name, headers={"Cache-Control": "no-cache"})
        if not ASSET.fullmatch(name) or not (WEB / name).is_file():
            raise HTTPException(404)
        return FileResponse(WEB / name, headers={"Cache-Control": "no-cache"})

    @app.get("/portraits/{name}")
    def portrait(name: str):
        return asset(f"portraits/{name}")

    @app.get("/api/portrait/{avatar_id}")
    def custom_portrait(avatar_id: str):
        avatar = store.avatar(avatar_id)
        if avatar is None or not Path(avatar["portrait"]).is_file():
            raise HTTPException(404)
        return FileResponse(avatar["portrait"], headers={"Cache-Control": "no-cache"})

    def avatar_choices(config=None):
        """The choices of the avatar's settings, from their sources: its model's KV Cache setting and WanGP's memory profiles."""
        from .engine import deepy_engine_choices, deepy_ram_advice, dlss_install_advice, face_model, idle_cache_modes, text_encoder_choices, upscaler_choices, upscaling_choices, video_kv_choices, voice_choices, w4_kernels_advice, weights_choices
        config = config or store.config()
        server_config = service.render_config
        idle = idle_cache_modes({**config, **dict.fromkeys(IDLE_SETTINGS, "auto")}, server_config)
        idle_choices = []
        for name, (title, choices) in IDLE_SETTINGS.items():
            resolved = choices[idle[name.removeprefix("idle_")]]
            options = [{"label": f"Auto · {resolved}" if value == "auto" else label, "value": value} for value, label in choices.items()]
            idle_choices.append({"name": name, "label": title, "choices": options})
        kv_cache = next(setting for setting in service.plugin.get_model_def(face_model(config, server_config)[0])["custom_settings"] if setting["id"] == "kv_cache")
        return {"kv_caches": video_kv_choices(config, server_config, kv_cache["choices"]),
                "deepy_engine_choices": deepy_engine_choices(),
                "voice_choices": voice_choices(server_config),
                "upscaler_choices": upscaler_choices(config, server_config),
                "idle_auto": idle["audio"],
                "idle_choices": idle_choices,
                "memory_profiles": [{"label": f"Auto: {auto_profile_text(config, server_config)}", "value": "auto"}, *({"label": label, "value": value} for label, value in service.plugin.memory_profile_choices)], "memory_choices": MEMORY_CHOICES,
                "while_working_choices": WHILE_WORKING_CHOICES, "weights_choices": weights_choices(server_config), "text_encoder_choices": text_encoder_choices(config, server_config), "upscaling_choices": upscaling_choices(config, server_config),
                "start_advice": [advice for advice in (w4_kernels_advice(config, server_config), dlss_install_advice(config, server_config),
                                                       deepy_ram_advice(config, server_config)) if advice]}

    @app.post("/api/settings-preview")
    def preview(update: ConfigUpdate):
        """Resolve Auto for an unsaved draft without changing a running session."""
        draft = store.config()
        if update.upscaling not in (None, "auto") and update.upscaling not in RENDER_MODES:
            raise ValueError(f"Unknown rendering mode: {update.upscaling}")
        if update.upscaler is not None and update.upscaler not in UPSCALERS:
            raise ValueError(f"Unknown upscaler: {update.upscaler}")
        if update.resolution is not None and update.resolution not in RESOLUTIONS:
            raise ValueError(f"Unknown resolution: {update.resolution}")
        for key in ("memory_profile", "upscaling", "upscaler", "weights", "resolution", "deepy_engine"):
            value = getattr(update, key)
            if value is not None:
                draft[key] = value
        return avatar_choices(draft)

    def avatars():
        """Every avatar, with the shape of its video (width / height: the portrait fitted to the Video Quality, as its runs are made), which
        the page's card takes."""
        from .engine import face_model
        config = store.config()
        server_config = service.render_config
        resolution, model_type = render_plan(config, server_config)[0], face_model(config, server_config)[0]
        listed = store.avatars()
        for avatar in listed:
            avatar["aspect"] = round(service.face.frame_aspect(avatar["portrait"], resolution, model_type), 4)
        return listed

    def state():
        config = store.config()
        if config["deepy_engine"] == "bonsai":
            config["deepy_engine"] = deepy_engine_choice("bonsai")
        choices = avatar_choices(config)
        if any(c.get("disabled") and c["value"] == config["upscaler"] for c in choices["upscaler_choices"]):
            config["upscaler"] = "auto"  # A DLSS preference saved on a different PC.
        casts = {"solo": [config["solo"]], "group": config["group"]}
        return {"config": config, "avatars": avatars(), "voices": [{"id": key, **value} for key, value in VOICES.items()], "resolutions": list(RESOLUTIONS),
                "you": store.you(), "user_voices": [{"id": key, "label": value["label"]} for key, value in USER_VOICES.items()],
                "max_group": MAX_GROUP, "conversations": {mode: store.conversations(cast) for mode, cast in casts.items()},
                "group_conversations": store.group_conversations(avatar["id"] for avatar in store.avatars()), **choices, **service.snapshot()}

    @app.get("/api/state")
    def get_state():
        return state()

    @app.get("/api/guide")
    def guide():
        """The Guide's pages, read when the page opens it: the sections of docs/AVATAR.md (its introduction as Overview), as HTML."""
        import markdown
        intro, *parts = re.split(r"^## ", GUIDE.read_text(encoding="utf-8").split("\n---\n")[0], flags=re.MULTILINE)
        pages = [("Overview", intro.split("\n", 1)[1]), *(part.split("\n", 1) for part in parts)]
        return {"pages": [{"title": title.strip(), "html": markdown.markdown(body.strip(), extensions=["tables", "sane_lists"], output_format="html5")} for title, body in pages]}

    @app.post("/api/config")
    def update_config(update: ConfigUpdate):
        fields = {key: value for key, value in update.model_dump().items() if value is not None}
        if fields.get("deepy_engine") == "bonsai":
            fields["deepy_engine"] = deepy_engine_choice("bonsai")
        if "group" in fields and not 1 <= len(fields["group"]) <= MAX_GROUP:
            raise ValueError(f"A group has 1 to {MAX_GROUP} avatars.")
        current = store.config()
        if fields.get("upscaling") in RENDER_MODES:
            current["upscaling"] = fields["upscaling"]
        choices = avatar_choices(current)
        for name, (_, options) in IDLE_SETTINGS.items():
            if name in fields and fields[name] not in options:
                raise ValueError(f"Unknown {name.replace('_', ' ')}: {fields[name]}")
        for name, key in (("kv_cache", "kv_caches"), ("memory_profile", "memory_profiles"), ("memory", "memory_choices"), ("while_working", "while_working_choices"),
                          ("deepy_engine", "deepy_engine_choices"), ("voice_weights", "voice_choices"), ("upscaler", "upscaler_choices"),
                          ("weights", "weights_choices"), ("text_encoder", "text_encoder_choices"), ("upscaling", "upscaling_choices")):
            if name in fields and fields[name] not in [choice["value"] for choice in choices[key] if not choice.get("disabled")]:
                raise ValueError(f"Unknown {name.replace('_', ' ')}: {fields[name]}")
        with service.run_lock:
            before = store.config()
            after = store.update(**fields)
            server_config = service.render_config
            reload_model = face_spec(before, server_config) != face_spec(after, server_config)
            if reload_model or render_plan(before, server_config) != render_plan(after, server_config) or any(
                    before[key] != after[key] for key in ("kv_cache", "upscaling", "resolution", "memory_profile", *IDLE_SETTINGS)):
                service.avatar_settings_changed(unload=reload_model)
            if before != after and service.session is not None:
                service.session.reset_pacing()
        return state()

    def memory_state():
        from shared.deepy import memory
        return {"notes": store.memory_notes(), "deepy_shared": memory.shared_enabled()}

    @app.get("/api/memory")
    def get_memory():
        """The Avatars' Memory notes, and whether the user's Deepy shared memory is on (needed by the "My Deepy Memory" choice)."""
        return memory_state()

    @app.get("/api/memory/{name}")
    def memory_note(name: str):
        if not re.fullmatch(r"[\w .-]+\.md", name) or not (store.memory / name).is_file():
            raise HTTPException(404, "Unknown note.")
        return {"name": name, "text": (store.memory / name).read_text(encoding="utf-8", errors="replace")}

    @app.delete("/api/memory/{name}")
    def forget_note(name: str):
        store.forget(name)
        return memory_state()

    @app.delete("/api/memory")
    def forget_all():
        store.forget()
        return memory_state()

    @app.get("/api/voice_sample/{avatar_id}")
    def voice_sample(avatar_id: str):
        avatar = store.avatar(avatar_id)
        if avatar is None or not avatar.get("voice_sample"):
            raise HTTPException(404)
        return FileResponse(avatar["voice_sample"], media_type="audio/wav", headers={"Cache-Control": "no-cache"})

    @app.post("/api/avatars")
    async def save_avatar(data: str = Form(...), portrait: UploadFile | None = File(default=None), sample: UploadFile | None = File(default=None)):
        fields = json.loads(data)
        content = await portrait.read() if portrait is not None else None
        if content is not None and len(content) > 20 * 2**20:
            raise ValueError("The portrait is too large (20 MB at most).")
        sound = (await sample.read(), sample.filename) if sample is not None else None
        if sound is not None and len(sound[0]) > 50 * 2**20:
            raise ValueError("The voice sample is too large (50 MB at most).")
        avatar = await run_in_threadpool(store.save_avatar, fields, content, sound)
        return {"avatar": avatar, **state()}

    @app.get("/api/avatars/{avatar_id}/export")
    def export_avatar(avatar_id: str):
        from urllib.parse import quote
        name, content = store.export_avatar(avatar_id)
        filename = f"{name}.avatar.zip"
        ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename)
        return Response(content, media_type="application/zip", headers={"Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"})

    @app.post("/api/avatars/import")
    async def import_avatar(file: UploadFile = File(...)):
        content = await file.read()
        if len(content) > 80 * 2**20:
            raise ValueError("This avatar file is too large (80 MB at most).")
        avatar = await run_in_threadpool(store.import_avatar, content)
        return {"avatar": avatar, **state()}

    @app.delete("/api/avatars/{avatar_id}")
    def delete_avatar(avatar_id: str):
        session = service.session
        if session is not None and session.alive and avatar_id in session.cast_ids:
            raise RuntimeError("This avatar is in the running session.")
        store.delete_avatar(avatar_id)
        return state()

    @app.get("/api/clock")
    async def clock():
        return JSONResponse(time.perf_counter(), headers={"Cache-Control": "no-store"})

    @app.post("/api/session/start")
    async def start(request: Start):
        if request.mode not in ("solo", "group"):
            raise ValueError("mode is solo or group")
        await run_in_threadpool(service.start, request.mode, request.cast[:MAX_GROUP], request.conversation, request.rewind, request.replay)
        return state()

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str):
        session = service.session
        if session is not None and session.alive and session.conversation_id == conversation_id:
            raise RuntimeError("This conversation is running: end it first.")
        store.delete_conversation(conversation_id)
        return state()

    @app.get("/api/conversations/{conversation_id}")
    def conversation(conversation_id: str):
        """A conversation to look at without a session: its messages and the clips of its lines (replays, export)."""
        if not store.conversation_dir(conversation_id).is_dir():
            raise HTTPException(404)
        return {"id": conversation_id, "transcript": store.transcript(conversation_id), "clips": store.clips(conversation_id)}

    @app.post("/api/conversations/{conversation_id}/export")
    def export_conversation(conversation_id: str):
        service.export_conversation(conversation_id)
        return {"export": service.export}

    @app.delete("/api/export")
    def cancel_export():
        service.cancel_export()
        return {"ok": True}

    def exported_file(conversation_id, name):
        target = store.conversation_dir(conversation_id) / "exports" / name
        if not re.fullmatch(r"[\w-]+\.(mp4|mkv|mov)", name) or not target.is_file():
            raise HTTPException(404)
        return target

    @app.get("/api/exports/{conversation_id}/{name}")
    def exported(conversation_id: str, name: str, download: bool = False):
        """An exported video: played in the page, or downloaded (download=1)."""
        target = exported_file(conversation_id, name)
        media_type = {".mp4": "video/mp4", ".mkv": "video/x-matroska", ".mov": "video/quicktime"}[target.suffix]
        return FileResponse(target, media_type=media_type, filename=name, content_disposition_type="attachment" if download else "inline")

    @app.post("/api/exports/{conversation_id}/{name}/keep")
    async def keep_exported(conversation_id: str, name: str):
        """A copy of an exported video in the user's own WanGP gallery."""
        copy = await run_in_threadpool(service.plugin.deepy.add_to_user_gallery, exported_file(conversation_id, name))
        return {"ok": True, "name": Path(copy["path"]).name}

    @app.get("/api/you/voice_sample")
    def you_voice_sample():
        if not store.you_sample.is_file():
            raise HTTPException(404)
        return FileResponse(store.you_sample, media_type="audio/wav", headers={"Cache-Control": "no-cache"})

    @app.post("/api/you")
    async def save_you(data: str = Form(...), sample: UploadFile | None = File(default=None)):
        sound = (await sample.read(), sample.filename) if sample is not None else None
        if sound is not None and len(sound[0]) > 50 * 2**20:
            raise ValueError("The voice sample is too large (50 MB at most).")
        await run_in_threadpool(store.save_you, json.loads(data), sound)
        return state()

    @app.get("/api/clips/{conversation_id}/{clip_id}")
    async def clip(conversation_id: str, clip_id: str):
        """A spoken line replayed: its MP4, made from the recording the first time it is asked for."""
        found = next((item for item in store.clips(conversation_id) if item["id"] == clip_id), None)
        if found is None or not re.fullmatch(r"\w+", found["run"]):
            raise HTTPException(404)
        folder = store.conversation_dir(conversation_id) / "recordings" / found["run"]
        version = f"cut_{round(found['to'] * 48000)}" if found.get("interrupted") else "v2"
        target = folder / f"clip_{clip_id}.{version}.mp4"
        if not target.is_file():  # (up to the run's next line: a character resting between its lines goes on in its stream right away)
            end = min([found["to"]] + [clip["from"] for clip in store.clips(conversation_id) if clip["run"] == found["run"] and clip["from"] > found["from"]])
            await run_in_threadpool(clip_video, folder, found["from"], end, target, found.get("last_frame"))
        return FileResponse(target, media_type="video/mp4")

    def table_item(conversation_id, key):
        found = next((item for items in store.table(conversation_id).values() for item in items if item["key"] == key), None)
        if found is None:
            found = next((item for event in store.deliveries(conversation_id) for item in event["items"] if item["key"] == key), None)
        if found is None or not Path(found["path"]).is_file():
            raise HTTPException(404)
        return found

    @app.get("/api/table/{conversation_id}/{key}")
    def table_media(conversation_id: str, key: str):
        """A medium a character put on its table."""
        return FileResponse(table_item(conversation_id, key)["path"], headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/table/{conversation_id}/{key}/thumbnail")
    async def table_thumbnail(conversation_id: str, key: str):
        from shared.deepy.thumbnails import render_thumbnail
        item = table_item(conversation_id, key)
        if item["kind"] in ("image", "video"):
            with suppress(OSError, ValueError, RuntimeError):
                data = await render_thumbnail(item["path"])
                if data:
                    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
        raise HTTPException(404)

    def table_package(conversation_id, key):
        item = table_item(conversation_id, key)
        package = Path(item["path"])
        if item["kind"] != "app" or package.suffix.lower() not in APP_EXTENSIONS:
            raise HTTPException(404)
        return package

    @app.get("/api/table/{conversation_id}/{key}/preview")
    def table_app_preview(conversation_id: str, key: str):
        package = table_package(conversation_id, key)
        thumbnail = Path(preview_path(package))
        if thumbnail.is_file():
            return FileResponse(thumbnail, media_type="image/png")
        # A package imported without its companion PNG can still carry its thumbnail.
        with suppress(OSError, KeyError, zipfile.BadZipFile):
            with zipfile.ZipFile(package) as archive:
                if archive.getinfo("thumbnail.png").file_size <= 8 * 2**20:
                    return Response(archive.read("thumbnail.png"), media_type="image/png")
        raise HTTPException(404)

    @app.post("/api/table/{conversation_id}/{key}/app")
    def table_app(conversation_id: str, key: str):
        """Register on Play only. The shared player opens the isolated /apps runtime."""
        from shared.apps import server as apps_server
        package = table_package(conversation_id, key)
        try:
            app_id = apps_server.register_package(package)
            return {"appId": app_id, "appName": apps_server.app_entry(app_id).name,
                    "appVersion": str(package.stat().st_mtime_ns), "download": package.name}
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
            raise HTTPException(400, f"Could not open this app. {error}") from error

    @app.post("/api/table/{conversation_id}/{key}/keep")
    async def keep_table_media(conversation_id: str, key: str):
        """A copy of a medium of a table in the user's own WanGP gallery."""
        item = table_item(conversation_id, key)
        copy = await run_in_threadpool(service.plugin.deepy.add_to_user_gallery, item["path"])
        if item["kind"] == "app" and Path(copy["path"]).suffix.lower() in APP_EXTENSIONS:
            await run_in_threadpool(extract_thumbnail, copy["path"])
        return {"ok": True, "name": Path(copy["path"]).name}

    @app.post("/api/session/stop")
    async def stop(unload: bool = False):
        await run_in_threadpool(service.stop, unload=unload)
        return {"ok": True}

    @app.post("/api/transformer/unload")
    def unload_transformer():
        service.unload_transformer()
        return {"ok": True}

    def live_session():
        session = service.session
        if session is None or not session.alive:
            raise RuntimeError("No session is running.")
        return session

    @app.post("/api/session/typing")
    def typing():
        session = service.session
        if session is not None and session.alive:
            session.user_typing()
        return {"ok": True}

    @app.post("/api/session/pause")
    async def pause():
        await run_in_threadpool(live_session().pause)
        return {"ok": True}

    @app.post("/api/session/resume")
    async def resume():
        await run_in_threadpool(live_session().resume)
        return {"ok": True}

    @app.post("/api/session/interrupt")
    async def interrupt(cursor: PlaybackCursor):
        await run_in_threadpool(live_session().playback.interrupt, cursor)
        return {"ok": True}

    @app.post("/api/session/say")
    async def say(request: Say):
        session = live_session()
        await run_in_threadpool(session.user_input, request.text, (), "text", _started(request.started), client_started=request.started, playback=request.playback)
        return {"ok": True}

    @app.post("/api/session/voice")
    async def voice(file: UploadFile = File(...), started: float | None = Form(default=None)):
        session = live_session()
        received = time.perf_counter()
        suffix = Path(file.filename or "voice.webm").suffix.lower() or ".webm"
        if suffix not in VOICE_TYPES:
            raise ValueError("Unsupported recording format.")
        path = Path(tempfile.gettempdir()) / f"wangp_avatar_voice_{uuid.uuid4().hex}{suffix}"
        with path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        try:
            text = await run_in_threadpool(session.hear, path, received if started is None else _started(started), client_started=started)
        finally:
            with suppress(OSError):
                path.unlink()
        return {"text": text}

    @app.post("/api/session/media")
    async def media(file: UploadFile = File(...), text: str = Form(default=""), started: float | None = Form(default=None)):
        session = live_session()
        received = _started(started) if started is not None else time.perf_counter()
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in MEDIA_TYPES:
            raise ValueError("Upload an image, a video or an audio file.")
        folder = session.session_dir / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^\w.-]+", "_", Path(file.filename).stem)[:60] or "upload"
        path = folder / f"{name}_{uuid.uuid4().hex[:6]}{suffix}"
        with path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        entry = await run_in_threadpool(service.plugin.deepy.import_media, path)
        await run_in_threadpool(session.user_input, text, [entry], "media", received, client_started=started)
        return {"media": entry}

    @app.websocket("/api/events")
    async def events(socket: WebSocket):
        await socket.accept()
        loop = asyncio.get_running_loop()
        subscriber = service.bus.subscribe()
        # Older pages understand error notices but have no version.
        # Keep the socket usable and leave non-browser event consumers alone.
        outdated = "origin" in socket.headers and socket.query_params.get("v") != player_version
        notice = {"type": "error", "text": "Avatar has been updated. Refresh the WanGP tab to load the new player."}

        async def send_events():
            await socket.send_text(json.dumps(state(), default=str))
            if outdated:
                await socket.send_json(notice)
            while True:
                event = await loop.run_in_executor(None, subscriber.get)
                await socket.send_text(json.dumps(event, default=str))
                if outdated and event.get("type") == "session" and event.get("session"):
                    await socket.send_json(notice)

        async def playback_events():
            playing = None
            try:
                async for data in socket.iter_json():
                    if not isinstance(data, dict) or "playing" not in data:
                        continue  # Ignore legacy end-of-line reports, including ones sent after a cut.
                    session = service.session
                    current = session if session and data.get("playing") == session.conversation_id else None
                    if current is playing:
                        continue
                    if playing:
                        playing.playback.viewing(socket, False)
                    playing = current
                    if playing:
                        playing.playback.viewing(socket, True)
            finally:
                if playing:
                    playing.playback.viewing(socket, False)

        sender, receiver = asyncio.create_task(send_events()), asyncio.create_task(playback_events())
        try:
            done, _ = await asyncio.wait([sender, receiver], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                with suppress(WebSocketDisconnect, RuntimeError):
                    task.result()
        finally:
            service.bus.unsubscribe(subscriber)
            subscriber.put_nowait({"type": "closed"})  # the executor thread waiting on it returns
            for task in (sender, receiver):
                task.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)

    return app


def _started(value):
    """A time the page measured (performance.now() based epoch seconds) -> perf_counter on this side: the page sends the wall clock (time.time())."""
    if value is None:
        return None
    return time.perf_counter() - max(0.0, time.time() - float(value))
