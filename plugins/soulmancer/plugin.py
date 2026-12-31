# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP Soulmancer: talk live with an animated character (Vidu S3 Avatar) whose mind is Deepy Prime and whose voice is ZONOS3 Mini, in a
dedicated page (a tab, or full screen at /soulmancer/)."""
from __future__ import annotations

import os
import re
import threading
import traceback
from pathlib import Path

import gradio as gr

from shared.utils.gallery_sources import APP_EXTENSIONS
from shared.utils.plugins import WAN2GPPlugin, WorkspaceSession

KINDS = {**dict.fromkeys((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"), "image"), **dict.fromkeys((".mp4", ".webm", ".mov", ".mkv"), "video"),
         **dict.fromkeys((".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac"), "audio"), **dict.fromkeys(APP_EXTENSIONS, "app")}


def media_kind(path):
    """The kind of a file put on a table that is not in Deepy's gallery (one the user shared): image, video, audio, app, or other."""
    return KINDS.get(Path(path).suffix.lower(), "other")

PlugIn_Name = "Soulmancer"
PlugIn_Id = "Soulmancer"
WEB_PATH = "/soulmancer"


class SoulmancerPlugin(WAN2GPPlugin):
    deepy_workspace_icon = "🎭"

    def __init__(self):
        super().__init__()
        self.name = PlugIn_Name
        self.version = "0.1.0"
        self.description = "Talk with live avatars, perform your own lines or direct a production with Deepy Prime, ZONOS3 Mini and Vidu S3 Avatar."
        self._service = None
        self._lock = threading.Lock()

    def query_checkpoint_inventory(self):
        from .store import PDD_WEIGHTS, TEXT_ENCODERS, VOICE_WEIGHTS, WEIGHTS, voice_checkpoint
        from .tts import MODEL_TYPE
        for key, label in VOICE_WEIGHTS.items():
            filename = voice_checkpoint(key)
            source = {"files": [filename]} if filename else {"model_types": [MODEL_TYPE]}
            yield {"name": "Soulmancer · ZONOS3 Mini", "variant": label, **source}
            compact = voice_checkpoint(key, compact=True)
            if compact:
                yield {"name": "Soulmancer · ZONOS3 Mini", "variant": f"{label} (Compact)", "files": [compact]}
                yield {"name": "Soulmancer · ZONOS3 Mini", "variant": f"{label} (Pruned)", "files": [voice_checkpoint(key, pruned=True)]}
        from models.vidu_s3.avatar_options import slim_files
        from models.vidu_s3.vidu_s3_handler import AVATAR_MINI, family_handler
        from shared.config_groups import CONFIG_KEYS, selected_model_configs
        from shared.utils.checkpoint_quantization import Q4_FORMATS, format_of

        name = "Soulmancer · Vidu S3"
        for key, (label, _, models) in WEIGHTS.items():
            for fmt in (key,) if key == "int8" else Q4_FORMATS:
                variant = label if key == "int8" else f"{label} ({fmt.upper()})"
                if key in PDD_WEIGHTS:
                    yield {"name": name, "variant": variant, "files": list(slim_files(fmt, pdd=True))}
                else:
                    yield {"name": name, "variant": variant, "model_transformers": dict.fromkeys(models.values(), fmt)}

        # Text encoder choice is independent of the avatar's precision and pass count.
        definition = family_handler.query_model_def(AVATAR_MINI, {})
        groups = [definition.get(key, {}) for key in CONFIG_KEYS]
        for fmt, (label, _, config) in TEXT_ENCODERS.items():
            urls = definition["text_encoder_URLs"]
            for _, _, choice in selected_model_configs(groups, config):
                urls = choice.get("text_encoder_URLs", urls)
            url = next(url for url in urls if format_of(url) == fmt)
            yield {"name": name, "variant": f"Text Encoder · {label}", "files": [f"{definition['text_encoder_folder']}/{os.path.basename(url)}"]}
        yield {"name": name, "variant": "Audio, Video and Tokenizer", "download_defs": family_handler.query_model_files(None, AVATAR_MINI, definition)}

    def setup_ui(self):
        self.register_workspace_provider(self.owns_avatar_workspace, self.prepare_workspace_delete, group="avatar", label="Avatar",
                                         icon="👤", legacy_title=self.legacy_avatar_title, history_sessions=self.history_sessions)
        self.register_workspace_provider(self.owns_studio_workspace, self.prepare_workspace_delete, group="studio", label="Studio",
                                         icon=self.deepy_workspace_icon, legacy_title=self.legacy_studio_title, history_sessions=self.history_sessions)
        for name in ("server_config", "args", "get_model_def", "get_model_handler", "get_model_filename", "download_models", "load_models", "hold_main_profile",
                     "memory_profile_choices", "WanGP_version"):
            self.request_global(name)
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui)
        self.register_web_app(WEB_PATH, self.create_web_app)
        self.register_deepy_prime_tool(self.soulmancer_say, name="soulmancer_say", display_name="Soulmancer: Say", pause_runtime=True, pause_reason="tool", private=True)
        self.register_deepy_prime_tool(self.soulmancer_show, name="soulmancer_show", display_name="Soulmancer: Show", pause_runtime=False, private=True)
        self.register_deepy_prime_tool(self.soulmancer_photos, name="soulmancer_photos", display_name="Soulmancer: Photos and Voices", pause_runtime=False, private=True)
        self.register_deepy_prime_tool(self.soulmancer_table, name="soulmancer_table", display_name="Soulmancer: Table", pause_runtime=False, private=True)
        # waiting for the user, Deepy gives the GPU away but keeps its models loaded, parked (what loads meanwhile, e.g. the transcription,
        # takes only the blocks it needs): the user's words find it in VRAM, without the restore its say call's pause made it go through
        self.register_deepy_prime_tool(self.soulmancer_listen, name="soulmancer_listen", display_name="Soulmancer: Listen", pause_runtime=True, pause_reason="light_job", private=True)
        self.register_deepy_toolbox("Private Studio actions for an active Soulmancer request.", toolbox_id="soulmancer", display_name="Soulmancer", private=True,
                                    guide="Only when Studio requests it, use prepare for director review or production for continuity after approval.")
        self.register_deepy_action(self.prepare, scripts=False, listed=False, summary="Prepare the story and cast for director review.")
        self.register_deepy_action(self.production, scripts=False, listed=False, summary="Plan the approved production's continuity and staging.")

    def owns_avatar_workspace(self, folder):
        return folder.parent == (self.settings_root() / "soulmancer" / "media").resolve() and not folder.name.startswith("theater-")

    def owns_studio_workspace(self, folder):
        return folder.parent == (self.settings_root() / "soulmancer" / "media").resolve() and folder.name.startswith("theater-")

    @staticmethod
    def legacy_avatar_title(folder, name):
        match = re.fullmatch(r"(?:Soulmancer|Avatar) [·-] (.+?)(?: \(\d+\))?", name)
        if not match:
            return
        from .presets import PRESETS
        from .store import SoulmancerStore
        title = match.group(1)
        config = SoulmancerStore._read_json(folder.parent.parent / "config.json")
        custom = config.get("custom") if isinstance(config, dict) else None
        ids = {actor["name"]: actor["id"] for actor in PRESETS}
        if isinstance(custom, list):
            ids.update((a["name"], a["id"]) for a in custom
                       if isinstance(a, dict) and isinstance(a.get("name"), str) and isinstance(a.get("id"), str))
        cast = [ids.get(person, person.casefold()) for person in title.split(" & ")]
        if folder.name == SoulmancerStore.cast_key(cast):
            return title

    @staticmethod
    def legacy_studio_title(folder, name):
        identity = folder.name.removeprefix("theater-")
        if re.fullmatch(r"(?:Soulmancer|Avatar) · (?:Studio|Theater) · " + re.escape(identity), name):
            return identity

    def history_sessions(self, folders):
        from .activity import writing_steps
        store = self.service.store
        for folder, identity in store.conversations_by_workspace(folders):
            root = store.conversation_dir(identity).absolute()
            directory = store.deepy_dir(identity).absolute()
            location = "#/conversation/" + identity
            if (directory / "session.json").is_file():
                yield WorkspaceSession(folder, directory, location,
                                       title=store.history_title(identity)[:120], documents=root / "documents")
            for step in writing_steps(root):
                yield WorkspaceSession(folder, root / "writing" / step, location, documents=root / "documents")

    def prepare_workspace_delete(self, folder):
        service = self.service
        conversations = service.store.workspace_conversations(folder)
        if self.owns_studio_workspace(folder):
            scope = "The Studio production, including its Deepy chat, recordings and media," if conversations else "The Studio media folder"
        else:
            count = len(conversations)
            scope = f"All {count} Avatar conversations for this cast, including their Deepy chats, recordings and media," if count > 1 else (
                "The Avatar conversation, including its Deepy chat, recordings and media," if count else "The cast’s media folder")
        warning = f"{scope} will also move to the trash. Saved avatars and voices will be kept."
        return warning, conversations, lambda: service.trash_workspace(folder, conversations)

    def production(self, ctx, actors: list[str], beats: list[dict]) -> dict:
        """Only after Studio approval. In approved order, give one acting note per role and one beat per chapter with setup, action and outcome. Use original sentence numbers for reveal."""
        session = self.service.session
        stage = session and session.theater
        from .theater import play_folder
        if not stage or not stage.preparing_notes or Path(ctx.outputs_dir).resolve() != play_folder(session.store, session.conversation_id).resolve():
            return {"status": "error", "error": "No matching production request."}
        return stage.preparing_notes(dict(actors=actors, beats=beats))

    def prepare(self, ctx, title: str = "", story: str = "", chapters: list[str] | None = None,
                cast: dict | list[dict] | None = None, props: list[dict] | None = None, changes: list[dict] | None = None) -> dict:
        """Only for the Studio director's current request. Submit a complete plan or requested changes."""
        session = self.service.session
        stage = session and session.theater
        from .theater import play_folder
        if not stage or not stage.prepare_action or Path(ctx.outputs_dir).resolve() != play_folder(session.store, session.conversation_id).resolve():
            return {"status": "error", "error": "No matching Studio review request."}
        plan = None
        if title or story or chapters or cast or props:
            plan = dict(title=title, story=story, chapters=chapters, cast=cast, props=props or [])
        return stage.prepare_action(ctx, plan, changes)

    @property
    def service(self):
        with self._lock:
            if self._service is None:
                from .engine import SoulmancerService
                from .store import SoulmancerStore
                self._service = SoulmancerService(self, SoulmancerStore(self.settings_root(), self.workspaces_root()))
            return self._service

    def settings_root(self) -> Path:
        settings = getattr(self.args, "settings", None) or "settings"
        return Path(os.path.expanduser(settings))

    def workspaces_root(self) -> Path:
        folder = getattr(self.args, "workspaces_dir", None) or self.server_config.get("workspaces_dir")
        return Path(folder) if folder else Path(__file__).resolve().parents[2] / "workspaces"

    def migrate_app_data(self):
        from .migration import migrate_data
        migrate_data(self.settings_root(), self.workspaces_root(), report_conflict=True)

    def create_web_app(self):
        from .api import create_app
        return create_app(self.service)

    def create_ui(self):
        gr.HTML(f"""<div class="wangp-addon-web-view">
  <iframe data-src=".{WEB_PATH}/?embedded=1" title="Soulmancer" allow="fullscreen; microphone; autoplay; clipboard-write" style="width:100%;height:calc(100vh - 150px);min-height:640px;border:0;background:#0a0b10"></iframe>
</div>
""", padding=False)

    # ---------------------------------------------------------------------------------------------------------------- Deepy's tools

    def soulmancer_say(self, speech: str = "", action: str = "", speaker: str = "", lines: list[dict] | None = None, new_look: bool = False, background: str = "", outfit: str = "", props: str = "", animation: list[dict] | None = None, speech_timing: str = "during") -> dict:
        """Speak or perform in a Soulmancer session. speech is spoken aloud. Use action for appearance transitions.
        For requested movements use animation=[{"seconds":4,"action":"<Subject1> ..."}] with up to six consecutive phases,
        0.5–5 seconds each, 15 seconds total. Combine speech and animation. Place speech "before", "during" or "after" the movement
        with speech_timing on that line. Leave speech empty for silence. Keep movements in the available framing.
        For complex motion give successive visible poses in separate phases. Put the final pose only in the last one.
        Set new_look for persistent changes. Omit unchanged outfit, background and props.
        In groups use one lines array with speaker, speech and optional visual fields per line.
        Returns said with line_numbers while playback may continue, user and media for new input,
        interrupted with a playback report, or stopped at session end."""
        session = self.service.session
        theater = getattr(session, "theater", None)
        if session is None or not session.alive or theater and theater.turn is None:
            return {"status": "stopped", "note": "No avatar session is running: end your turn without calling any tool."}
        items = [line for line in (lines or []) if isinstance(line, dict) and (str(line.get("speech", "")).strip() or line.get("animation"))]
        if not items and (str(speech).strip() or animation):
            items = [{"speaker": speaker, "speech": speech, "action": action, "new_look": new_look}]
            if animation:
                items[0]["animation"] = animation
        elif animation:
            return {"status": "error", "error": "Put animation inside the relevant speaker's line."}
        if any(item.get("animation") for item in items):
            if speech_timing != "during":
                items = [{"speech_timing": speech_timing, **item} if item.get("animation") else item for item in items]
            if theater or not session.video or session.performance:
                return {"status": "error", "error": "Timed movements require live video chat. Use speech for this session."}
            from .engine import animation_segments
            try:
                for item in items:
                    animation_segments(item)
            except ValueError as error:
                return {"status": "error", "error": str(error)}
        if not items:
            return {"status": "error", "error": "Give the words to say in speech (or lines for several characters)."}
        try:
            shared = {key: value for key, value in (("background", background), ("outfit", outfit), ("props", props)) if value.strip()}
            items = [{**shared, **item} for item in items]
            if theater:
                if new_look:
                    items[0]["new_look"] = True
                return theater.turn.say(items)
            return session.say(items, lambda: False)
        except Exception as error:  # (the traceback in the console; Deepy listens instead of retrying the same lines: a failure would repeat)
            traceback.print_exc()
            session.service.publish({"type": "error", "text": f"The avatar could not speak: {error}"})
            return {"status": "error", "error": str(error), "note": "The avatar could not speak these lines. Do not retry them: call soulmancer_listen."}

    def soulmancer_listen(self) -> dict:
        """Soulmancer sessions only: after soulmancer_say, when you have nothing more to do, wait for the user and return what they say ("user", and
        "media" they shared), {"user": null} after a silence (group sessions), or a status "stopped" when the session ended."""
        session = self.service.session
        if session and session.alive and getattr(session, "theater", None) and session.theater.turn:
            return session.theater.turn.listen()
        if session is None or not session.alive or getattr(session, "theater", None):
            return {"status": "stopped", "note": "No avatar session is running: end your turn without calling any tool."}
        return session.listen()

    def soulmancer_photos(self, speakers: list[str] | None = None, voices_only: bool = False) -> dict:
        """Soulmancer sessions only. Get ordered image_refs and named voice_refs (up to 5 seconds each) for the cast.
        Omit speakers for everyone. For requested live changes call soulmancer_say first. Follow Deepy's template discovery
        before this tool (gen_video_with_refs for a cast video, edit_image for a cast picture). Read the result before
        wangp_generate. Use the selected model's supported inputs. Script exact dialogue or explicitly direct silence.
        Set voices_only=true for an audio request. Skip this tool for live actions alone."""
        session = self.service.session
        if session is None or not session.alive or getattr(session, "theater", None):
            return {"status": "stopped", "note": "No avatar session is running."}
        avatars = session.avatars
        if speakers:
            names = list(dict.fromkeys(str(name).strip().lower() for name in speakers))
            if any(name not in session.by_name for name in names):
                return {"status": "error", "error": "Choose from " + ", ".join(a["name"] for a in avatars) + " or omit speakers for everyone."}
            avatars = [session.by_name[name] for name in names]
        return session.playback.reference_photos(avatars, voices_only=voices_only)

    def soulmancer_table(self, media: list[str], speaker: str = "", clear: bool = False) -> dict:
        """Soulmancer sessions only: put media of the gallery (images, videos, sounds, published apps) on the virtual table in front
        of the speaker, below its card, where the user opens, plays and keeps them. media: gallery media ids; at most 3 stay on a character's
        table (the oldest leave); clear: true empties the speaker's table first. Then present them with soulmancer_say."""
        session = self.service.session
        if session is None or not session.alive or getattr(session, "theater", None):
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

    def soulmancer_show(self, images: list[dict], action: str = "", speaker: str = "") -> dict:
        """Soulmancer sessions only: bring up to 3 specific gallery images into the live scene. For an action without a reference use soulmancer_say directly.
        images: [{"id": gallery media id, "description": the thing itself, "use": "prop" (physical object), "subject" (person or creature),
        "garment" (worn), "background" (setting) or "picture" (literal print)}]. Use a garment the user supplied. For a particular
        gallery design the user explicitly requested, set requested_design=true in that image entry. Never use a substitute image
        for a failed costume change. Add persistent=true on a prop to keep its image between scenes. In action name the speaker <Subject1> and images <Image1>,
        <Image2>... in order, e.g. "<Subject1> opens <Image1> and <Image2> hops out." Use images=[] with an action only to
        clear all image references including saved clothing and background. For other scene changes use soulmancer_say with new_look=true. Follow with soulmancer_say."""
        session = self.service.session
        if session and session.alive and getattr(session, "theater", None) and session.theater.turn:
            return session.theater.turn.show(images, action, speaker)
        if session is None or not session.alive or getattr(session, "theater", None):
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
        # A made-up prop description can otherwise bind a cast portrait to every subsequent caption.
        playback = getattr(session, "playback", None)
        if playback is not None and any(entry["use"] == "prop" and key not in session.media and playback.photos.is_original(path)
                                        for entry, key, path in zip(entries, ids, paths)):
            return {"status": "error", "error": "That image is a cast portrait. For an ordinary object use soulmancer_say "
                     "with animation directly. To display the portrait itself use picture."}
        if any(entry["use"] == "garment" and key not in session.media and entry.get("requested_design") is not True
               for key, entry in zip(ids, entries)):
            avatar = session.by_name.get(str(speaker or "").strip().lower()) or session._addressed()
            if session.looks.get(avatar["id"], {}).get("outfit"):
                return {"status": "error", "error": "Keep the live outfit. Retry with soulmancer_say and a complete outfit, without images. "
                        "Use requested_design=true only for a specific design the user explicitly asked to wear."}
        images = [(path, str(entry["description"]), "kept_prop" if entry["use"] == "prop" and entry.get("persistent") is True else entry["use"])
                  for path, entry in zip(paths, entries)]
        return session.show(speaker, images, action)
