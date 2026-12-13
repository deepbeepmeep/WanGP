# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP Avatar: talk live with an animated character (Vidu S3 Avatar) whose mind is Deepy Prime and whose voice is ZONOS3 Mini, in a
dedicated page (a tab, or full screen at /avatar/)."""
from __future__ import annotations

import os
import threading
import traceback
from pathlib import Path

import gradio as gr

from shared.utils.plugins import WAN2GPPlugin

KINDS = {**dict.fromkeys((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"), "image"), **dict.fromkeys((".mp4", ".webm", ".mov", ".mkv"), "video"),
         **dict.fromkeys((".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac"), "audio")}


def media_kind(path):
    """The kind of a file put on a table that is not in Deepy's gallery (one the user shared): image, video, audio, or other."""
    return KINDS.get(Path(path).suffix.lower(), "other")

PlugIn_Name = "Avatar"
PlugIn_Id = "Avatar"
WEB_PATH = "/avatar"


class AvatarPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = PlugIn_Name
        self.version = "0.1.0"
        self.description = "Talk live with an animated character: Deepy is its mind, ZONOS3 its voice, Vidu S3 Avatar its face."
        self._service = None
        self._lock = threading.Lock()

    def setup_ui(self):
        for name in ("server_config", "args", "get_model_def", "get_model_handler", "get_model_filename", "download_models", "load_models", "hold_main_profile",
                     "memory_profile_choices", "WanGP_version"):
            self.request_global(name)
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui)
        self.register_web_app(WEB_PATH, self.create_web_app)
        self.register_deepy_prime_tool(self.avatar_say, name="avatar_say", display_name="Avatar: Say", pause_runtime=True, pause_reason="tool")
        self.register_deepy_prime_tool(self.avatar_show, name="avatar_show", display_name="Avatar: Show", pause_runtime=False)
        self.register_deepy_prime_tool(self.avatar_table, name="avatar_table", display_name="Avatar: Table", pause_runtime=False)
        # waiting for the user, Deepy gives the GPU away but keeps its models loaded, parked (what loads meanwhile, e.g. the transcription,
        # takes only the blocks it needs): the user's words find it in VRAM, without the restore its say call's pause made it go through
        self.register_deepy_prime_tool(self.avatar_listen, name="avatar_listen", display_name="Avatar: Listen", pause_runtime=True, pause_reason="light_job")

    @property
    def service(self):
        with self._lock:
            if self._service is None:
                from .engine import AvatarService
                from .store import AvatarStore
                self._service = AvatarService(self, AvatarStore(self.settings_root()))
            return self._service

    def settings_root(self) -> Path:
        settings = getattr(self.args, "settings", None) or "settings"
        return Path(os.path.expanduser(settings))

    def create_web_app(self):
        from .api import create_app
        return create_app(self.service)

    def create_ui(self):
        gr.HTML(f"""<div class="wangp-addon-web-view">
  <iframe data-src=".{WEB_PATH}/?embedded=1" title="Avatar" allow="fullscreen; microphone; autoplay; clipboard-write" style="width:100%;height:calc(100vh - 150px);min-height:640px;border:0;background:#0a0b10"></iframe>
</div>
""", padding=False)

    # ---------------------------------------------------------------------------------------------------------------- Deepy's tools

    def avatar_say(self, speech: str = "", action: str = "", speaker: str = "", lines: list[dict] | None = None) -> dict:
        """Avatar sessions only (started from the Avatar page): speak aloud through the live avatar. Returns once the words are said
        ({"status": "said"}: do what they announced, or call avatar_listen to hear the user), with the user's words if they
        spoke as the lines ended ("user", and "media" they shared), "interrupted" when they cut the speaker off, or a status "stopped" when the
        session ended. speech: the words the character says (natural spoken language, no markdown); action: one sentence describing the
        speaker's body language and expression, naming them <Subject1>; speaker: the character's name. For several characters in a row, give
        lines instead: [{"speaker", "speech", "action"}, ...]."""
        session = self.service.session
        if session is None or not session.alive:
            return {"status": "stopped", "note": "No avatar session is running: end your turn without calling any tool."}
        items = [line for line in (lines or []) if isinstance(line, dict) and str(line.get("speech", "")).strip()]
        if not items and str(speech).strip():
            items = [{"speaker": speaker, "speech": speech, "action": action}]
        if not items:
            return {"status": "error", "error": "Give the words to say in speech (or lines for several characters)."}
        try:
            return session.say(items, lambda: False)
        except Exception as error:  # (the traceback in the console; Deepy listens instead of retrying the same lines: a failure would repeat)
            traceback.print_exc()
            session.service.publish({"type": "error", "text": f"The avatar could not speak: {error}"})
            return {"status": "error", "error": str(error), "note": "The avatar could not speak these lines. Do not retry them: call avatar_listen."}

    def avatar_listen(self) -> dict:
        """Avatar sessions only: after avatar_say, when you have nothing more to do, wait for the user and return what they say ("user", and
        "media" they shared), {"user": null} after a silence (group sessions), or a status "stopped" when the session ended."""
        session = self.service.session
        if session is None or not session.alive:
            return {"status": "stopped", "note": "No avatar session is running: end your turn without calling any tool."}
        return session.listen()

    def avatar_table(self, media: list[str], speaker: str = "", clear: bool = False) -> dict:
        """Avatar sessions only: put media of the gallery (images, videos, sounds: what you made for the user) on the virtual table in front
        of the speaker, below its card, where the user opens, plays and keeps them. media: gallery media ids; at most 3 stay on a character's
        table (the oldest leave); clear: true empties the speaker's table first. Then present them with avatar_say."""
        session = self.service.session
        if session is None or not session.alive:
            return {"status": "stopped", "note": "No avatar session is running."}
        known = {item["id"]: item for item in self.deepy.gallery(session.workspace)}
        found = []
        for media_id in [str(item.get("id", "")) if isinstance(item, dict) else str(item) for item in (media or [])][:3]:
            item = known.get(media_id)
            path = item["path"] if item else session.media.get(media_id, media_id)
            if not os.path.isfile(path):
                return {"status": "error", "error": f"Unknown media {media_id}: give gallery media ids."}
            found.append((path, item["kind"] if item else media_kind(path)))
        if not found and not clear:
            return {"status": "error", "error": "Give the gallery media ids to put on the table in media."}
        return session.put_on_table(speaker, found, clear=bool(clear))

    def avatar_show(self, images: list[dict], action: str = "", speaker: str = "") -> dict:
        """Avatar sessions only: a character takes up to 3 images of the gallery (one the user shared, one you made) from its next words on.
        images: [{"id": gallery media id, "description": what it is on screen, e.g. "a printed photo of a red fox in a snowy forest at dawn",
        "use": "prop" (held or shown: a picture becomes a printed photo) | "garment" (worn) | "background" (replaces the setting)}]; action:
        one sentence naming them <Image1>, <Image2>... in that order, e.g. "<Subject1> holds up <Image1> to the camera, smiling." Then go on
        with avatar_say."""
        session = self.service.session
        if session is None or not session.alive:
            return {"status": "stopped", "note": "No avatar session is running."}
        entries = [image if isinstance(image, dict) else {"id": image} for image in (images or [])][:3]
        gallery = {**{item["id"]: item["path"] for item in self.deepy.gallery(session.workspace)}, **session.media}
        paths = [gallery.get(str(entry.get("id", "")), str(entry.get("id", ""))) for entry in entries]
        missing = [path for path in paths if not os.path.isfile(path)]
        if not paths or missing:
            return {"status": "error", "error": f"Unknown images {missing or images}: give gallery media ids of images."}
        if any(not str(entry.get("description", "")).strip() or entry.get("use") not in ("prop", "garment", "background") for entry in entries):
            return {"status": "error", "error": 'Give each image a "description" (what it is on screen) and a "use": "prop", "garment" or "background".'}
        return session.show(speaker, [(path, str(entry["description"]), entry["use"]) for path, entry in zip(paths, entries)], action)
