# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The Soulmancer page's server: its files, its settings and avatars, the live session's controls and its events (a WebSocket)."""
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
from typing import Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from shared.deepy.assets import browser_language
from shared.utils.app_outputs import extract_thumbnail, preview_path
from shared.utils.gallery_sources import APP_EXTENSIONS

from . import presets
from .engine import auto_profile_text, deepy_engine_choice, face_spec, render_plan
from .face import dlss_intensity
from .live_words import LiveWords
from .presets import PERSONALITY_CHARS, USER_VOICES, VOICES
from .recorder import clip_video
from .store import BONSAI_RESERVED_RAM, IDLE_SETTINGS, MAX_GROUP, MEMORY_CHOICES, RENDER_MODES, RETIRED_RENDER_MODES, RESOLUTIONS, UPSCALERS, WEB, WHILE_WORKING_CHOICES, saved_upscaling

GALLERY = Path(__file__).resolve().parents[2] / "shared" / "gradio"
GUIDE = Path(__file__).resolve().parents[2] / "docs" / "SOULMANCER.md"
SHARED_ASSETS = ("page_gpu.js", "progress.css", "activity_bar.js", "confirm.js", "confirm.css", "media_viewer.js", "media_viewer.css", "image_zoom.js", "image_zoom.css")
ASSET = re.compile(r"(?:js|css)/[\w.-]+\.(?:js|css)|(?:portraits|voices|icons)/[\w.-]+\.(?:jpg|png|svg|mp3|ogg|wav)|[\w.-]+\.(?:svg|png)")
MEDIA_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".mp4", ".mov", ".webm", ".mkv", ".mp3", ".wav", ".ogg", ".flac", ".m4a"}
VOICE_TYPES = {".webm", ".ogg", ".wav", ".mp3", ".m4a", ".mp4", ".flac"}


class ConfigUpdate(BaseModel):
    mode: str | None = None
    solo: str | None = None
    group: list[str] | None = None
    video: bool | None = None
    resolution: str | None = None
    user_name: str | None = Field(default=None, max_length=40)
    idle_animation: bool | None = None
    show_deepy_tab: bool | None = None
    voice_delivery: bool | None = None
    kv_cache: str | None = None
    deepy_engine: str | None = None
    bonsai_reserved_ram: str | None = None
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
    dlss_stabilize: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def migrate_rendering(cls, data):
        # An older page can send the original pair of fields or a discontinued preset.
        if not isinstance(data, dict):
            return data
        key = data.get("upscaling")
        if "refinement" in data or (isinstance(key, str) and key in RETIRED_RENDER_MODES):
            return dict(data, upscaling=saved_upscaling(data))
        return data


class Start(BaseModel):
    performance: bool = False
    mode: str = "solo"
    cast: list[str] = Field(default_factory=list)
    framing: Literal["close", "auto"] | None = None  # absent: use each character's saved choice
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
    delivery: str = Field(default="", max_length=100)
    playback: PlaybackCursor | None = None
    text: str = Field(min_length=1, max_length=4000)
    started: float | None = None


def create_app(service) -> FastAPI:
    app = FastAPI(title="Soulmancer", docs_url=None, redoc_url=None, openapi_url=None)
    from . import diagnostics
    diagnostics.install(app, service)
    store = service.store
    # A tab survives a server restart and reconnects with its original JS modules.
    player_version = hashlib.sha256(b"".join(path.read_bytes() for path in sorted((WEB / "js").glob("*.js")))).hexdigest()[:16]

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.exception_handler(RuntimeError)
    async def unavailable(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/", response_class=HTMLResponse)
    def index(accept_language: str | None = Header(None)):
        from shared.deepy.chat import embed_plugin_chat
        service.ears.browser = browser_language(accept_language)
        page = embed_plugin_chat((WEB / "index.html").read_text(encoding="utf-8"))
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
    def custom_portrait(avatar_id: str, body: bool = False):
        avatar = store.avatar(avatar_id)
        if avatar is None:
            raise HTTPException(404)
        path = store._body_path(avatar) if body else (store._portrait_path(avatar) if avatar.get("close_url") else Path(avatar["portrait"]))
        if path is None or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "no-cache"})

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
        ram_advice = deepy_ram_advice(config, server_config)
        return {"kv_caches": video_kv_choices(config, server_config, kv_cache["choices"]),
                "deepy_engine_choices": deepy_engine_choices(),
                "bonsai_ram_choices": [dict(value=value, label=label) for value, label in BONSAI_RESERVED_RAM.items()],
                "deepy_ram_advice": ram_advice,
                "voice_choices": voice_choices(server_config),
                "upscaler_choices": upscaler_choices(config, server_config),
                "idle_auto": idle["audio"],
                "idle_choices": idle_choices,
                "memory_profiles": [{"label": f"Auto: {auto_profile_text(config, server_config)}", "value": "auto"}, *({"label": label, "value": value} for label, value in service.plugin.memory_profile_choices)], "memory_choices": MEMORY_CHOICES,
                "while_working_choices": WHILE_WORKING_CHOICES, "weights_choices": weights_choices(server_config), "text_encoder_choices": text_encoder_choices(config, server_config), "upscaling_choices": upscaling_choices(config, server_config),
                "start_advice": [advice for advice in (config["video"] and w4_kernels_advice(config, server_config), config["video"] and dlss_install_advice(config, server_config),
                                                       ram_advice) if advice]}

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
        if update.bonsai_reserved_ram is not None and update.bonsai_reserved_ram not in BONSAI_RESERVED_RAM:
            raise ValueError(f"Unknown Bonsai Reserved RAM setting: {update.bonsai_reserved_ram}")
        for key in ("memory_profile", "upscaling", "upscaler", "weights", "text_encoder", "voice_weights", "resolution", "deepy_engine", "bonsai_reserved_ram"):
            value = getattr(update, key)
            if value is not None:
                draft[key] = value
        return avatar_choices(draft)

    def avatars():
        """The page can switch between Solo and a group without fetching the cast again."""
        from .engine import face_model
        config = store.config()
        server_config = service.render_config
        resolution, model_type = render_plan(config, server_config)[0], face_model(config, server_config)[0]
        listed = store.avatars()
        for avatar in listed:
            try:
                body = avatar.get("framing") == "body"
                close = str(store._portrait_path(avatar)) if body else avatar["portrait"]
                if body:
                    avatar["close_aspect"] = round(service.face.frame_aspect(close, resolution, model_type), 4)
                avatar["aspect"] = round(service.face.frame_aspect(avatar["portrait"], resolution, model_type, full_body=body), 4)
                avatar["solo_aspect"] = round(service.face.frame_aspect(close, resolution, model_type, solo=True), 4)
            except (OSError, Image.DecompressionBombError):
                # Keep the card editable. The placeholder is only for the page, never a face for generation.
                avatar.update(aspect=0.75, portrait_url="portraits/unavailable.svg")
                if avatar.get("close_url"):
                    avatar["body_url" if "close_aspect" in avatar else "close_url"] = avatar["portrait_url"]
        return listed

    def state():
        config = store.config()
        if config["deepy_engine"] == "bonsai":
            config["deepy_engine"] = deepy_engine_choice("bonsai")
        choices = avatar_choices(config)
        if any(c.get("disabled") and c["value"] == config["upscaler"] for c in choices["upscaler_choices"]):
            config["upscaler"] = "auto"  # A DLSS preference saved on a different PC.
        casts = {"solo": [config["solo"]], "group": config["group"]}
        return {"config": config, "avatars": avatars(), "distant_views": presets.DISTANT_VIEWS,
                "voices": [{"id": key, **value} for key, value in VOICES.items()], "resolutions": list(RESOLUTIONS),
                "you": store.you(), "user_voices": [{"id": key, "label": value["label"]} for key, value in USER_VOICES.items()],
                "max_group": MAX_GROUP, "personality_chars": PERSONALITY_CHARS, "conversations": {mode: store.conversations(cast) for mode, cast in casts.items()},
                "group_conversations": store.group_conversations(avatar["id"] for avatar in store.avatars()), **choices, **service.snapshot()}

    @app.get("/api/state")
    def get_state():
        return state()

    @app.get("/api/guide")
    def guide():
        """The Guide's pages, read when the page opens it: the sections of docs/SOULMANCER.md (its introduction as Overview), as HTML."""
        import markdown
        intro, *parts = re.split(r"^## ", GUIDE.read_text(encoding="utf-8").split("\n---\n")[0], flags=re.MULTILINE)
        pages = [("Overview", intro.split("\n", 1)[1]), *(part.split("\n", 1) for part in parts)]
        return {"pages": [{"title": title.strip(), "html": markdown.markdown(body.strip(), extensions=["tables", "sane_lists"], output_format="html5")} for title, body in pages]}

    @app.post("/api/config")
    def update_config(update: ConfigUpdate):
        if service.rendering_play:
            raise RuntimeError("Wait for the Ultra render to finish before changing settings.")
        fields = {key: value for key, value in update.model_dump().items() if value is not None}
        if fields.get("deepy_engine") == "bonsai":
            fields["deepy_engine"] = deepy_engine_choice("bonsai")
        if "group" in fields and not 1 <= len(fields["group"]) <= MAX_GROUP:
            raise ValueError(f"A group has 1 to {MAX_GROUP} avatars.")
        choices = avatar_choices()
        for name, (_, options) in IDLE_SETTINGS.items():
            if name in fields and fields[name] not in options:
                raise ValueError(f"Unknown {name.replace('_', ' ')}: {fields[name]}")
        for name, key in (("kv_cache", "kv_caches"), ("memory_profile", "memory_profiles"), ("memory", "memory_choices"), ("while_working", "while_working_choices"),
                          ("deepy_engine", "deepy_engine_choices"), ("bonsai_reserved_ram", "bonsai_ram_choices"),
                          ("voice_weights", "voice_choices"), ("upscaler", "upscaler_choices"),
                          ("weights", "weights_choices"), ("text_encoder", "text_encoder_choices"), ("upscaling", "upscaling_choices")):
            if name in fields and fields[name] not in [choice["value"] for choice in choices[key] if not choice.get("disabled")]:
                raise ValueError(f"Unknown {name.replace('_', ' ')}: {fields[name]}")
        with service.run_lock:
            before = store.config()
            after = store.update(**fields)
            server_config = service.render_config
            session = service.session
            if session is not None and not session.finished.is_set():
                # Saved Deepy changes take effect on reopen. They must not reload the avatar mid-line.
                before, after = session.video_config(before), session.video_config(after)
            reload_model = face_spec(before, server_config) != face_spec(after, server_config)
            render = render_plan(after, server_config)
            dlss_changed = dlss_intensity(render[1]) is not None and before["dlss_stabilize"] != after["dlss_stabilize"]
            if reload_model or dlss_changed or render_plan(before, server_config) != render or any(
                    before[key] != after[key] for key in ("kv_cache", "upscaling", "resolution", "memory_profile", *IDLE_SETTINGS)):
                service.avatar_settings_changed(unload=reload_model)
            if service.session is not None and before["show_deepy_tab"] != after["show_deepy_tab"]:
                session = service.session
                session.show_deepy_tab = after["show_deepy_tab"]
                job = session.job
                if job is not None:
                    job.chat_events = session.chat_update if session.show_deepy_tab else False
            if service.session is not None and any(before[k] != after[k] for k in fields if k != "show_deepy_tab"):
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
    async def save_avatar(data: str = Form(...), portrait: UploadFile | None = File(default=None), sample: UploadFile | None = File(default=None),
                          body: UploadFile | None = File(default=None)):
        fields = json.loads(data)
        content = await portrait.read() if portrait is not None else None
        full = await body.read() if body is not None else None
        if max(len(content or b""), len(full or b"")) > 20 * 2**20:
            raise ValueError("The portrait is too large (20 MB at most).")
        sound = (await sample.read(), sample.filename) if sample is not None else None
        if sound is not None and len(sound[0]) > 50 * 2**20:
            raise ValueError("The voice sample is too large (50 MB at most).")
        avatar = await run_in_threadpool(store.save_avatar, fields, content, sound, full)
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
    async def start(request: Start, accept_language: str | None = Header(None)):
        service.ears.browser = browser_language(accept_language)
        if request.mode not in ("solo", "group"):
            raise ValueError("mode is solo or group")
        await run_in_threadpool(service.start, request.mode, request.cast[:MAX_GROUP], request.conversation, request.rewind, request.replay,
                                request.performance, framing=request.framing)
        return state()

    @app.get("/api/theater")
    def plays():
        return store.plays()

    @app.get("/api/studio")
    def productions():
        return store.productions()

    @app.post("/api/studio/free")
    def free_stage(cast: list[str] = Form(...), title: str = Form("", max_length=150),
                   preview: bool = Form(False), motion: str = Form("off"), images: list[UploadFile] = File(default=[]),
                   references: str = Form("[]", max_length=4000)):
        from .theater import MAX_ACTORS, Reference, Theater
        if not 1 <= len(cast) <= MAX_ACTORS or len(images) > 6 or any((f.size or 0) > 12 * 1024**2 for f in images):
            raise ValueError("Choose up to eight actors and six stage images of up to 12 MB each.")
        refs = json.loads(references)
        if not isinstance(refs, list):
            raise ValueError("Choose stage references.")
        stage = Theater.free(store, cast, title, preview=preview, motion=motion,
                             references=[Reference.model_validate(ref) for ref in refs], uploads=[f.file for f in images])
        service.start("solo" if len(cast) == 1 else "group", cast, theater=stage)
        return state()

    @app.post("/api/studio/resume")
    def resume_production(conversation: str = Form(...)):
        from .theater import Theater
        info = store.conversation_info(conversation)
        stage = Theater.resume_review(store, conversation) if info.get("review_draft") else Theater.reopen(store, conversation)
        cast = stage.play.cast if info.get("review_draft") else info["cast"]
        service.start("solo" if len(cast) == 1 else "group", cast, conversation, theater=stage)
        return state()

    @app.post("/api/studio/auto")
    def automatic_dialogue(conversation: str = Form(...), enabled: bool = Form(...)):
        session = live_session()
        if not session.theater or session.conversation_id != conversation:
            raise ValueError("This production is no longer on stage.")
        session.theater.set_auto(session, enabled)
        return {"auto_continue": session.theater.auto_continue}

    @app.get("/api/theater/previous")
    def previous_play():
        return store.last_play_request()

    @app.get("/api/theater/{conversation}/template")
    def play_template(conversation: str):
        from .theater import Theater
        inputs, draft = Theater.saved_play(store, conversation)
        return {"inputs": inputs.model_dump(), "title": draft.title, "characters": [role.character for role in draft.cast]}

    @app.get("/api/theater/{conversation}/reference/{index}")
    def play_reference(conversation: str, index: int):
        inputs = store.play_request(conversation)
        path = store.conversation_dir(conversation) / f"reference-{index}.jpg"
        if not inputs or not 1 <= index <= len(inputs.get("references", ())) or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/theater/{conversation}/portrait/{index}")
    def play_portrait(conversation: str, index: int):
        path = store.play_portrait_path(conversation, index)
        if not store.conversation_info(conversation).get("theater") or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/jpeg")

    def reviewing_play(conversation):
        session = live_session()
        if not session.theater or session.conversation_id != conversation or session.theater.phase != "review":
            raise ValueError("This production is no longer waiting for review.")
        return session

    @app.get("/api/theater/{conversation}/cast/{index}/{item}")
    def cast_preview(conversation: str, index: int, item: str):
        asset = reviewing_play(conversation).theater.assets.get((index, item))
        if not asset:
            raise HTTPException(404)
        return FileResponse(asset, media_type="audio/wav" if item == "voice" else "image/jpeg",
                            headers={"Cache-Control": "no-store"})

    @app.delete("/api/theater/{conversation}/cast/{index}/{item}")
    def remove_preview(conversation: str, index: int, item: str, revision: int):
        session = reviewing_play(conversation)
        return session.theater.edit_asset(session, revision, index, item)

    @app.post("/api/theater/{conversation}/cast/{index}/{item}")
    def upload_preview(conversation: str, index: int, item: str, revision: int, file: UploadFile = File(...)):
        session = reviewing_play(conversation)
        if item == "voice" and (Path(file.filename or "").suffix.lower() not in VOICE_TYPES or (file.size or 0) > 32*1024**2):
            raise ValueError("Choose a voice recording up to 32 MB.")
        if item == "portrait" and (file.size or 0) > 12*1024**2:
            raise ValueError("Choose a portrait up to 12 MB.")
        return session.theater.edit_asset(session, revision, index, item, file)

    @app.post("/api/theater/start")
    def start_play(settings: str = Form(..., max_length=12000), images: list[UploadFile] = File(default=[]), template: str = Form("")):
        from .theater import Play, Theater
        if any((image.size or 0) > 12 * 1024**2 for image in images):
            raise ValueError("Choose stage images up to 12 MB each.")
        play = Play.model_validate_json(settings)
        if play.free_stage:
            raise ValueError("Use Free Stage for a production without a story.")
        theater = Theater(play, [image.file for image in images])
        if template:
            theater.use_template(store, template)
        service.start("solo" if len(play.cast) == 1 else "group", play.cast, theater=theater)
        return state()

    @app.post("/api/theater/resume")
    def resume_play(conversation: str = Form(...)):
        from .theater import Theater
        theater = Theater.resume_review(store, conversation)
        cast = theater.play.cast
        service.start("solo" if len(cast) == 1 else "group", cast, conversation, theater=theater)
        return state()

    @app.post("/api/theater/approve")
    def approve(conversation: str = Form(...), outline: str = Form(..., max_length=160000),
                revision: int | None = Form(None), revisions: str = Form("", max_length=32000),
                stage: str = Form("", max_length=4000), images: list[UploadFile] = File(default=[]),
                save_draft: bool = Form(False)):
        from .theater import Draft, ReviewOutline, Revisions, StageImages
        session = reviewing_play(conversation)
        if any((image.size or 0) > 12 * 1024**2 for image in images):
            raise ValueError("Choose stage images up to 12 MB each.")
        model = ReviewOutline if save_draft else Draft
        session.theater.approve(session, model.model_validate_json(outline), revision=revision, save_draft=save_draft,
                                revisions=Revisions.model_validate_json(revisions) if revisions else None,
                                stage=StageImages.model_validate_json(stage) if stage else None, uploads=[image.file for image in images])
        return {"ok": True}

    @app.post("/api/theater/transcribe")
    def transcribe_edit(conversation: str = Form(...), file: UploadFile = File(...)):
        suffix = Path(file.filename or "voice.webm").suffix.lower()
        if suffix not in VOICE_TYPES or (file.size or 0) > 12 * 1024**2:
            raise ValueError("Choose a voice recording up to 12 MB.")
        if not store.is_production(conversation) or service.rendering_play:
            raise ValueError("Choose a production that is available for editing.")
        with tempfile.TemporaryDirectory(prefix="soulmancer_edit_") as folder:
            path = Path(folder) / f"line{suffix}"
            with path.open("wb") as stream:
                shutil.copyfileobj(file.file, stream)
            return {"text": service.transcribe_edit(conversation, path)}

    @app.post("/api/theater/direct")
    def direct(conversation: str = Form(...), actor: str = Form(""), text: str = Form("", max_length=2000),
               started: float | None = Form(None),
               playback: str = Form(""), file: UploadFile | None = File(default=None),
               edit: str = Form(""), target: str = Form(""), insert_kind: str = Form("line")):
        from .theater import Theater
        session = service.session
        active = session and session.alive
        if active and (not session.theater or session.conversation_id != conversation):
            raise ValueError("This production is no longer on stage.")
        if edit not in ("rewind", "retake", "insert", "redirect", "delete", "note") and not (active and edit in ("", "continue")):
            raise ValueError("Choose a production and a valid action.")
        if service.rendering_play or edit and service.export and service.export["state"] == "running":
            raise ValueError("Wait for the export to finish before editing.")
        if edit in ("retake", "insert", "redirect", "note") and not text.strip() and not file:
            raise ValueError("Enter or record a line or direction.")
        if not store.is_production(conversation):
            raise ValueError("Choose a production.")
        if edit in ("delete", "note"):
            if active:
                session.theater.edit_history(session, edit, target, text.strip())
            else:
                Theater.modify_history(store, conversation, edit, target, text.strip())
            return {"ok": True}
        cursor = PlaybackCursor.model_validate_json(playback) if playback else None
        recording = None
        if file:
            suffix = Path(file.filename or "voice.webm").suffix.lower()
            if suffix not in VOICE_TYPES or (file.size or 0) > 12 * 1024**2:
                raise ValueError("Choose a voice recording up to 12 MB.")
            recording = store.conversation_dir(conversation) / f"direction-{uuid.uuid4().hex}{suffix}"
        try:
            if recording:
                with recording.open("wb") as stream:
                    shutil.copyfileobj(file.file, stream)
            if active:
                session.theater.direct(session, actor, text, cursor, recording, edit, target, insert_kind, started)
            else:
                stage = Theater.reopen(store, conversation, edit, target, text, recording, actor, insert_kind)
                cast = store.conversation_info(conversation)["cast"]
                service.start("solo" if len(cast) == 1 else "group", cast, conversation, theater=stage)
        except Exception:
            if recording:
                recording.unlink(missing_ok=True)
            raise
        return {"ok": True}

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str):
        service.delete_conversation(conversation_id)
        return state()

    @app.get("/api/conversations/{conversation_id}/deepy")
    def deepy_chat(conversation_id: str, writer: str = "", after: int = 0):
        from .activity import chat_history
        if not store.config()["show_deepy_tab"]:
            raise HTTPException(404)
        return chat_history(store, conversation_id, writer, after)

    @app.get("/api/conversations/{conversation_id}")
    def conversation(conversation_id: str, opening: bool = False):
        """A conversation to look at without a session: its messages and the clips of its lines (replays, export)."""
        if not store.conversation_dir(conversation_id).is_dir():
            raise HTTPException(404)
        data = {"id": conversation_id, "transcript": store.transcript(conversation_id), "clips": store.clips(conversation_id)}
        if store.is_production(conversation_id):
            data["draft_video"] = bool(store.conversation_info(conversation_id).get("draft_video"))
            data["actors"] = {key: {"id": key, "name": actor["name"], "portrait_url": actor["portrait_url"]}
                              for key, actor in store.play_cast(conversation_id).items() if actor.get("portrait_url")}
        if opening:
            info = store.conversation_info(conversation_id)
            if "actors" in data:
                data["production"] = {"id": conversation_id, "title": store.conversation_title(info, data["transcript"]),
                                      "cast": info.get("cast", []), "free_stage": bool(info.get("free_stage") or info.get("performance"))}
            elif cast := info.get("cast"):
                mode = "group" if len(cast) > 1 else "solo"
                data["selection"] = {"mode": mode, mode: cast if mode == "group" else cast[0]}
                data["conversations"] = store.conversations(cast)
        return data

    @app.post("/api/conversations/{conversation_id}/export")
    def export_conversation(conversation_id: str, clean: bool = False, subtitles: bool = False, ultra: bool = False):
        service.export_conversation(conversation_id, clean=clean, subtitles=subtitles, ultra=ultra)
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

    @app.get("/api/exports/{conversation_id}/{name}/subtitles")
    def subtitles(conversation_id: str, name: str):
        target = exported_file(conversation_id, name).with_suffix(".srt")
        if not target.is_file():
            raise HTTPException(404)
        return FileResponse(target, filename=target.name, media_type="application/x-subrip")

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

    @app.get("/api/clips/{conversation_id}/{clip_id}/audio")
    def clip_audio(conversation_id: str, clip_id: str):
        from .recorder import clip_wav
        found = next((item for item in store.clips(conversation_id) if item["id"] == clip_id), None)
        if not found or not re.fullmatch(r"\w+", found["run"]) or not re.fullmatch(r"\w+", clip_id):
            raise HTTPException(404)
        folder = store.conversation_dir(conversation_id) / "recordings" / found["run"]
        return Response(clip_wav(folder, found), media_type="audio/wav",
                        headers={"Content-Disposition": f'attachment; filename="line_{clip_id}.wav"'})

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
        session = live_session()
        await run_in_threadpool(session.pause)
        return {"ok": True, "conversation": session.conversation_id, **session.pause_state()}

    @app.post("/api/session/resume")
    async def resume():
        session = live_session()
        await run_in_threadpool(session.resume)
        return {"ok": True, "conversation": session.conversation_id, **session.pause_state()}

    @app.post("/api/session/interrupt")
    async def interrupt(cursor: PlaybackCursor):
        await run_in_threadpool(live_session().playback.interrupt, cursor)
        return {"ok": True}

    def performance_session(conversation, file):
        session = live_session()
        if not (session.performance or getattr(session, "theater", None)) or session.conversation_id != conversation:
            raise ValueError("Start a production in Studio first.")
        if file and (Path(file.filename or "").suffix.lower() not in VOICE_TYPES or file.size > 32 * 2**20):
            raise ValueError("Choose an audio file up to 32 MB.")
        return session

    @app.post("/api/session/voice-script")
    async def voice_script(request: Request, conversation: str = Form(...), file: UploadFile = File(...)):
        session = performance_session(conversation, file)
        job = await run_in_threadpool((session.performance or session.theater).analyze, session, file.file)
        result = asyncio.wrap_future(job.result)
        try:
            while not result.done():
                await asyncio.wait([result], timeout=.4)
                if session.stopping.is_set() or await request.is_disconnected():
                    job.cancelled.set()
                    if session.finished.is_set() and not result.done():
                        raise ValueError("The session ended.")
            return {"text": result.result()}
        finally:
            job.cancelled.set()

    @app.post("/api/session/perform")
    async def perform(conversation: str = Form(...), speaker: str = Form(...), text: str = Form(""), action: str = Form(""),
                      script: bool = Form(False), started: float | None = Form(None), file: UploadFile | None = File(None),
                      playback: str = Form(""), target: str = Form("")):
        session = performance_session(conversation, file)
        if not session.performance:
            from .performance import StageTake
            cursor = PlaybackCursor.model_validate_json(playback) if playback else None
            take = await run_in_threadpool(StageTake, session, speaker, text, action, script, file.file if file else None)
            if target:
                if service.rendering_play or service.export and service.export["state"] == "running":
                    raise ValueError("Wait for the export to finish before editing.")
                if script or not any(e["id"] == target and e.get("avatar") == take.speaker for e in store.transcript(conversation)):
                    raise ValueError("Retake one line with its original speaker.")
            label = f"Script · {len(take.rows)} lines" if script else text or "Lip sync"
            session.theater.direct(session, take.speaker, label, cursor, take, "retake" if target else "", target, client_started=started)
            return {"ok": True}
        await run_in_threadpool(session.performance.submit, session, speaker, text, action, script, file.file if file else None, started)
        return {"ok": True}

    def chatting():
        session = live_session()
        if getattr(session, "theater", None):
            raise ValueError("Use the director controls in Studio.")
        if session.performance:
            raise ValueError("Use the performance controls in Say Exactly.")
        return session

    @app.post("/api/session/say")
    async def say(request: Say):
        session = chatting()
        await run_in_threadpool(session.user_input, request.text, (), "text", _started(request.started), client_started=request.started,
                                playback=request.playback, preferences=request.delivery)
        return {"ok": True}

    @app.post("/api/session/voice")
    async def voice(file: UploadFile = File(...), started: float | None = Form(default=None), conversation: str | None = Form(default=None),
                    delivery: str = Form("", max_length=100), held: bool = Form(default=False), message: str = Form(""), samples: int = Form(0),
                    thinking_grace_ms: int | None = Form(None, ge=0, le=5000), pause_revision: int | None = Form(None, ge=0),
                    playback: str = Form("")):
        session = chatting()
        if conversation is not None and conversation != session.conversation_id:
            raise ValueError("This voice message belongs to a different conversation.")
        cursor = PlaybackCursor.model_validate_json(playback) if playback else None
        received = time.perf_counter()
        suffix = Path(file.filename or "voice.webm").suffix.lower() or ".webm"
        if suffix not in VOICE_TYPES:
            raise ValueError("Unsupported recording format.")
        path = Path(tempfile.gettempdir()) / f"wangp_soulmancer_voice_{uuid.uuid4().hex}{suffix}"
        with path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        live = service.saying.get(message)
        try:
            result = await run_in_threadpool(session.hear, path, received if started is None else _started(started), client_started=started, preferences=delivery, held=held,
                                             live=live, samples=samples, thinking_grace_ms=thinking_grace_ms,
                                             pause_revision=pause_revision, playback=cursor)
        finally:
            if live is not None:
                live.resume()  # discard any unconfirmed reading (silence, Pause, failed upload)
            with suppress(OSError):
                path.unlink()
        return result if isinstance(result, dict) else {"text": result}

    @app.websocket("/api/session/microphone")
    async def microphone(socket: WebSocket, conversation: str, message: str, rate: int = Query(ge=8000, le=192000)):
        """A voice message while the user says it: its mono 16-bit sound, {"pause": samples} where it may end. Its words so far come back."""
        await socket.accept()
        session = service.session
        if session is None or session.conversation_id != conversation or not session.live_words:
            return await socket.close()
        loop, texts = asyncio.get_running_loop(), asyncio.Queue()
        live = service.saying[message] = LiveWords(session, rate, lambda text: loop.call_soon_threadsafe(texts.put_nowait, text))

        async def answer():
            while True:
                await socket.send_json({"text": await texts.get()})

        sender = asyncio.create_task(answer())
        try:
            while (part := await socket.receive())["type"] != "websocket.disconnect":
                if part.get("bytes"):
                    live.add(part["bytes"])
                else:
                    event = json.loads(part["text"])
                    if event.get("resumed"):
                        live.resume()
                    else:
                        live.pause(int(event["pause"]), event.get("preview"), event.get("remainingMs", 0))
        finally:
            del service.saying[message]
            live.close()
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    @app.post("/api/session/media")
    async def media(file: UploadFile = File(...), text: str = Form(default=""), started: float | None = Form(default=None), delivery: str = Form("", max_length=100)):
        from shared.deepy import documents
        session = chatting()
        received = _started(started) if started is not None else time.perf_counter()
        suffix = Path(file.filename or "").suffix.lower()
        if suffix in documents.EXTENSIONS:
            entry = await documents.receive(file, documents.save_plugin_upload, session.session_dir / "documents")
            if session is not chatting():
                raise ValueError("The conversation changed while the document was uploading. Attach it again.")
            await run_in_threadpool(session.user_input, text, [entry], "media", received, client_started=started, preferences=delivery)
            return {"document": entry["name"]}
        if suffix not in MEDIA_TYPES:
            raise ValueError("Upload an image, video, audio, text, PDF or Office document.")
        folder = session.session_dir / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^\w.-]+", "_", Path(file.filename).stem)[:60] or "upload"
        path = folder / f"{name}_{uuid.uuid4().hex[:6]}{suffix}"
        with path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        entry = await run_in_threadpool(service.plugin.deepy.import_media, path)
        await run_in_threadpool(session.user_input, text, [entry], "media", received, client_started=started, preferences=delivery)
        return {"media": entry}

    @app.websocket("/api/events")
    async def events(socket: WebSocket):
        await socket.accept()
        loop = asyncio.get_running_loop()
        subscriber = service.bus.subscribe()
        # Older pages understand error notices but have no version.
        # Keep the socket usable and leave non-browser event consumers alone.
        outdated = "origin" in socket.headers and socket.query_params.get("v") != player_version
        notice = {"type": "error", "text": "Soulmancer has been updated. Refresh the WanGP tab to load the new player."}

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
                    if playing and current is not playing:
                        playing.playback.viewing(socket, False)
                    playing = current
                    if playing:
                        playing.playback.viewing(socket, True, data.get("queued"))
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
