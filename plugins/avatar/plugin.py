# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP Avatar: talk live with an animated character (Vidu S3 Avatar) whose mind is Deepy Prime and whose voice is ZONOS3 Mini, in a
dedicated page (a tab, or full screen at /avatar/)."""
from __future__ import annotations

import os
import threading
import traceback
from pathlib import Path

import gradio as gr

from shared.utils.gallery_sources import APP_EXTENSIONS
from shared.utils.plugins import WAN2GPPlugin

KINDS = {**dict.fromkeys((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"), "image"), **dict.fromkeys((".mp4", ".webm", ".mov", ".mkv"), "video"),
         **dict.fromkeys((".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac"), "audio"), **dict.fromkeys(APP_EXTENSIONS, "app")}


def media_kind(path):
    """The kind of a file put on a table that is not in Deepy's gallery (one the user shared): image, video, audio, app, or other."""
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

    def query_checkpoint_inventory(self):
        from .store import VOICE_WEIGHTS, WEIGHTS, voice_checkpoint
        from .tts import MODEL_TYPE
        for key, label in VOICE_WEIGHTS.items():
            filename = voice_checkpoint(key)
            source = {"files": [filename]} if filename else {"model_types": [MODEL_TYPE]}
            yield {"name": "Avatar · ZONOS3 Mini", "variant": label, **source}
        for label, _, models in WEIGHTS.values():
            yield {"name": "Avatar · Vidu S3", "variant": label, "model_types": list(dict.fromkeys(models.values()))}

    def setup_ui(self):
        for name in ("server_config", "args", "get_model_def", "get_model_handler", "get_model_filename", "download_models", "load_models", "hold_main_profile",
                     "memory_profile_choices", "WanGP_version"):
            self.request_global(name)
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui)
        self.register_web_app(WEB_PATH, self.create_web_app)
        self.register_deepy_prime_tool(self.avatar_say, name="avatar_say", display_name="Avatar: Say", pause_runtime=True, pause_reason="tool")
        self.register_deepy_prime_tool(self.avatar_show, name="avatar_show", display_name="Avatar: Show", pause_runtime=False)
        self.register_deepy_prime_tool(self.avatar_photos, name="avatar_photos", display_name="Avatar: Photos and Voices", pause_runtime=False)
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

    def avatar_say(self, speech: str = "", action: str = "", speaker: str = "", lines: list[dict] | None = None, new_look: bool = False, background: str = "", outfit: str = "", props: str = "") -> dict:
        """Avatar sessions only (started from the Avatar page): speak aloud through the live avatar. Returns when generated, while playback may continue
        ({"status": "said"}: do what they announced, or call avatar_listen to hear the user), with the user's words if they
        spoke as the lines ended ("user", and "media" they shared), "interrupted" when they cut the speaker off, or a status "stopped" when the
        session ended. speech: the words the character says (natural spoken language, no markdown); action: a short live scene in the present tense,
        naming the speaker <Subject1>. Let Vidu create costumes, scenery, props and effects directly from action. Save image generation for
        specific assets or separate files. speaker: the character's name. For several characters in a row, give
        lines instead: [{"speaker", "speech", "action", "outfit", "new_look"}, ...]. Set new_look to true on a line changing the character's
        appearance or surroundings beyond that line, so the listening animation keeps the change. Omit for ordinary gestures.
        For each wardrobe change or retry set outfit to the final clothing per speaker. Include visible collar and shoulder details.
        "said" confirms speech only. Never insist a visual change succeeded when the user reports it missing.
        props: a short sentence describing all objects that stay with this speaker and where they are. Set "none" to clear.
        Omit props, outfit and background to keep them across turns. Use "original" to reset either one.
        For a new location set background once, alongside lines, to the scenery visible behind the speakers' heads and shoulders.
        This replaces the background in each listed speaker's video and implies new_look. A line can override background."""
        session = self.service.session
        if session is None or not session.alive:
            return {"status": "stopped", "note": "No avatar session is running: end your turn without calling any tool."}
        items = [line for line in (lines or []) if isinstance(line, dict) and str(line.get("speech", "")).strip()]
        if not items and str(speech).strip():
            items = [{"speaker": speaker, "speech": speech, "action": action, "new_look": new_look}]
        if not items:
            return {"status": "error", "error": "Give the words to say in speech (or lines for several characters)."}
        try:
            shared = {key: value for key, value in (("background", background), ("outfit", outfit), ("props", props)) if value.strip()}
            items = [{**shared, **item} for item in items]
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

    def avatar_photos(self, speakers: list[str] | None = None, voices_only: bool = False) -> dict:
        """Avatar sessions only. Get ordered image_refs and named voice_refs (up to 5 seconds each) for the cast.
        Omit speakers for everyone. For requested live changes call avatar_say first. Follow Deepy's template discovery
        before this tool (gen_video_with_refs for a cast video, edit_image for a cast picture). Read the result before
        wangp_generate. Use the selected model's supported inputs. Script exact dialogue or explicitly direct silence.
        Set voices_only=true for an audio request. Skip this tool for live actions alone."""
        session = self.service.session
        if session is None or not session.alive:
            return {"status": "stopped", "note": "No avatar session is running."}
        avatars = session.avatars
        if speakers:
            names = list(dict.fromkeys(str(name).strip().lower() for name in speakers))
            if any(name not in session.by_name for name in names):
                return {"status": "error", "error": "Choose from " + ", ".join(a["name"] for a in avatars) + " or omit speakers for everyone."}
            avatars = [session.by_name[name] for name in names]
        return session.playback.reference_photos(avatars, voices_only=voices_only)

    def avatar_table(self, media: list[str], speaker: str = "", clear: bool = False) -> dict:
        """Avatar sessions only: put media of the gallery (images, videos, sounds, published apps) on the virtual table in front
        of the speaker, below its card, where the user opens, plays and keeps them. media: gallery media ids; at most 3 stay on a character's
        table (the oldest leave); clear: true empties the speaker's table first. Then present them with avatar_say."""
        session = self.service.session
        if session is None or not session.alive:
            return {"status": "stopped", "note": "No avatar session is running."}
        known = {item["id"]: item for item in self.deepy.gallery(session.workspace)}
        found = []
        for media_id in [str(item.get("id", "")) if isinstance(item, dict) else str(item) for item in (media or [])][:3]:
            item = known.get(media_id)
            path = item["path"] if item else session.media.get(media_id)
            if not path or not os.path.isfile(path):
                return {"status": "error", "error": f"Unknown media {media_id}: give gallery media ids."}
            found.append((path, item["kind"] if item else media_kind(path)))
        if not found and not clear:
            return {"status": "error", "error": "Give the gallery media ids to put on the table in media."}
        return session.put_on_table(speaker, found, clear=bool(clear))

    def avatar_show(self, images: list[dict], action: str = "", speaker: str = "") -> dict:
        """Avatar sessions only: bring up to 3 specific gallery images into the live scene. For an action without a reference use avatar_say directly.
        images: [{"id": gallery media id, "description": the thing itself, "use": "prop" (physical object), "subject" (person or creature),
        "garment" (worn), "background" (setting) or "picture" (literal print)}]. Use a garment the user supplied. For a particular
        gallery design the user explicitly requested, set requested_design=true in that image entry. Never use a substitute image
        for a failed costume change. Add persistent=true on a prop to keep its image between scenes. In action name the speaker <Subject1> and images <Image1>,
        <Image2>... in order, e.g. "<Subject1> opens <Image1> and <Image2> hops out." Use images=[] with an action only to
        clear all image references including saved clothing and background. For other scene changes use avatar_say with new_look=true. Follow with avatar_say."""
        session = self.service.session
        if session is None or not session.alive:
            return {"status": "stopped", "note": "No avatar session is running."}
        entries = [image if isinstance(image, dict) else {"id": image} for image in (images or [])][:3]
        if not entries:
            if images != [] or not str(action or "").strip():
                return {"status": "error", "error": "Give reference images or a live action with images=[] to clear them."}
            return session.show(speaker, [], action)
        gallery = {**{item["id"]: item["path"] for item in self.deepy.gallery(session.workspace)}, **session.media}
        ids = [str(entry.get("id", "")) for entry in entries]
        missing = [key for key in ids if key not in gallery or media_kind(gallery[key]) != "image" or not os.path.isfile(gallery[key])]
        if missing:
            return {"status": "error", "error": f"Unknown images {missing or images}: give gallery media ids of images."}
        paths = [gallery[key] for key in ids]
        if any(not str(entry.get("description") or "").strip() or entry.get("use") not in ("prop", "subject", "picture", "garment", "background") for entry in entries):
            return {"status": "error", "error": 'Give each image a description and a use of "prop", "subject", "picture", "garment" or "background".'}
        # Do this before show() attaches the image to the live stream and saves it across sessions.
        if any(entry["use"] == "garment" and key not in session.media and entry.get("requested_design") is not True
               for key, entry in zip(ids, entries)):
            avatar = session.by_name.get(str(speaker or "").strip().lower()) or session._addressed()
            if session.looks.get(avatar["id"], {}).get("outfit"):
                return {"status": "error", "error": "Keep the live outfit. Retry with avatar_say and a complete outfit, without images. "
                        "Use requested_design=true only for a specific design the user explicitly asked to wear."}
        images = [(path, str(entry["description"]), "kept_prop" if entry["use"] == "prop" and entry.get("persistent") is True else entry["use"])
                  for path, entry in zip(paths, entries)]
        return session.show(speaker, images, action)
