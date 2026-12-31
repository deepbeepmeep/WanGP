# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP Showrunner: productions directed by Deepy, defined and reviewed in a dedicated page (a tab, or full screen at /showrunner/)."""
from __future__ import annotations

import json
import math
import os
import re
import threading
from pathlib import Path

import gradio as gr

from shared.utils.plugins import WAN2GPPlugin, WorkspaceSession

PlugIn_Name = "Showrunner"
PlugIn_Id = "Showrunner"
WEB_PATH = "/showrunner"


class _Progress:
    def __init__(self, on_progress):
        self._on_progress = on_progress

    def on_progress(self, update):
        if self._on_progress is not None:
            self._on_progress(update)


ADVISED_CONTEXT = 64000  # tokens: a production's conversation is long, and below this Deepy keeps condensing it


def advice_for_deepy(context_tokens: int, kv_cache: str, lower_kv_cache: bool, room_for_context: bool = True) -> str:
    """One notice for what a local Deepy's settings cost a production: a short context, a KV cache that could leave room for a longer one. Empty when both are fine. room_for_context: this GPU holds
    the model with the advised context; on a smaller one, following the advice would push the model out of VRAM."""
    short, large = room_for_context and context_tokens < ADVISED_CONTEXT, lower_kv_cache and kv_cache in ("", "int8")
    context, cache = f"Context Window Tokens to at least 64K (it is {context_tokens // 1000}K)", f"KV Cache Quantization to Q4 or lower (it is {'INT8' if kv_cache else 'BF16'})"
    where = "In Configuration > Deepy / Prompt Enhancer."
    if short and large:
        return f"For long productions, set Deepy's {context} and its {cache}, which fits that context in less VRAM. {where}"
    if short:
        return f"For long productions, set Deepy's {context}: with less, it keeps condensing the conversation and loses details. {where}"
    return f"To fit more context in the same VRAM, set Deepy's {cache}. {where}" if large else ""


class WanGPHost:
    """What Showrunner needs from WanGP: Deepy jobs, the production workspaces, the web UI queue and the output codec settings."""

    def __init__(self, plugin):
        self.plugin = plugin

    def _client(self):
        return self.plugin.deepy

    def director_unavailable(self) -> str:
        try:
            client = self._client()
        except RuntimeError as error:
            return str(error)
        if client.unavailable_reason:
            return client.unavailable_reason
        if client.deepy_type != "prime":
            return "Showrunner needs Deepy Prime (local or with a remote agent): Deepy Zero cannot plan long productions. Choose Prime in Configuration > Deepy / Prompt Enhancer, or make the shots yourself: + Shot, then Render now."
        return ""

    def director_info(self) -> dict:
        reason = self.director_unavailable()
        try:
            kind = self._client().deepy_type
        except RuntimeError:
            kind = None
        return {"available": not reason, "reason": reason, "type": kind, "advice": "" if reason else self.deepy_advice()}

    def deepy_advice(self) -> str:
        from shared.deepy.config import DEEPY_CONTEXT_TOKENS_DEFAULT, DEEPY_CONTEXT_TOKENS_KEY, DEEPY_KV_CACHE_QUANTIZATION_DEFAULT, DEEPY_KV_CACHE_QUANTIZATION_KEY, deepy_lower_kv_cache_supported, get_deepy_runtime_config, normalize_deepy_context_tokens, resolve_deepy_kv_cache_quantization
        from shared.deepy.onboarding import DEEPY_FULL_CONTEXT_MIN_VRAM_GB, deepy_performance_warning, reported_vram
        from shared.remote_llm.config import is_remote_engine, resolve_role_engine
        config = get_deepy_runtime_config()
        if is_remote_engine(resolve_role_engine(config, "deepy")):  # a remote agent has its own context
            return ""
        warning, vram = deepy_performance_warning(config), reported_vram()
        advice = advice_for_deepy(normalize_deepy_context_tokens(config.get(DEEPY_CONTEXT_TOKENS_KEY, DEEPY_CONTEXT_TOKENS_DEFAULT)), resolve_deepy_kv_cache_quantization(config.get(DEEPY_KV_CACHE_QUANTIZATION_KEY, DEEPY_KV_CACHE_QUANTIZATION_DEFAULT))[0], deepy_lower_kv_cache_supported(), not warning and (vram == 0 or vram >= DEEPY_FULL_CONTEXT_MIN_VRAM_GB))
        return " ".join(part for part in (warning, advice) if part)

    def production_workspace(self, title: str, folder: Path) -> str:
        return self._client().ensure_workspace(title[:120], folder)

    def recent_generations(self, limit: int = 40) -> list[dict]:
        """The videos and pictures of the gallery WanGP shows, the latest first: what a shot can take from the video generator."""
        items = [item for item in self._client().gallery() if item["kind"] in ("video", "image") and os.path.isfile(item["path"])]
        return sorted(items, key=lambda item: os.path.getmtime(item["path"]), reverse=True)[:limit]

    def gallery_media(self, workspace: str, media_id: str) -> str | None:
        """The file of a Gallery media id in a production's workspace, None when its Gallery has no such media."""
        return next((item["path"] for item in self._client().gallery(workspace) if item["id"] == media_id), None)

    def gpu_turn(self, cancelled):
        """The turn of renders made without the showrunner: after the showrunners at work in other productions, in order with them, never beside Deepy's model."""
        return self._client().turn(cancelled)

    def run_director(self, prompt: str, *, session_dir: Path, workspace: str, title: str, required_models, instructions: str = ""):
        return self._client().run(prompt, session_dir=session_dir, workspace=workspace, title=title[:120], instructions=instructions,
                                  documents=session_dir.parent / "documents", required_models=required_models, chat_events=True)

    def forget_director_session(self, session_dir: Path, keep_in: Path) -> None:
        """The showrunner's next task starts a new conversation: Deepy lets go of the old one, which moves to keep_in."""
        self._client().forget_session(session_dir, keep_in)

    def release_gpu(self) -> bool:
        """Free the VRAM after the director paused: WanGP's loaded models and Deepy's model leave the GPU (Deepy's conversation stays), as the
        Unload Models tool does. Nothing is released while a generation runs or Deepy works; returns whether it was."""
        import torch
        from shared.utils.model_unload import model_unload_guard
        plugin = self.plugin
        free = lambda: torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        before = free()
        with model_unload_guard():
            if plugin.is_generation_in_progress() or not self._client().release_vram():
                print("[Showrunner] The director paused; the GPU stays in use (a generation runs or Deepy works).", flush=True)
                return False
            plugin.release_extension_offloadobjs()
            plugin.release_model()
        print(f"[Showrunner] The director paused: {(free() - before) / 2 ** 30:.1f} GB of VRAM freed.", flush=True)
        return True

    def lip_reader(self):
        """How a shot's lips follow the voice: a function for the shots of one review (the pose models stay in RAM between shots)."""
        from shared.deepy import lip_sync
        return lip_sync.measure

    def speaker_turns(self, ctx, path) -> list[tuple[str, str]]:
        """Who is heard in a version, as (speaker number, words) turns, when Nemotron is enabled in the Deepy configuration; [] otherwise."""
        from shared.deepy.config import advanced_transcription_model
        import re
        if not advanced_transcription_model():
            return []
        result = ctx.call("wangp_toolbox", {"action": "advanced_transcription", "arguments": {"media_id": ctx.virtualize(str(path)), "speakers": True, "timestamps": "turn"}})
        return re.findall(r"Speaker (\d+): (.*)", str((result.get("result") or result).get("text") or ""))

    def voice_pitch(self, path) -> float | None:
        """The median pitch of a voice alone (a voice sample, a spoken line, a song's vocal stem)."""
        from shared.deepy.audio_inspection import voice_pitch
        return voice_pitch(str(path))

    def song_words(self, path, language: str | None = None) -> list[tuple[str, float, float]]:
        """The words heard in a song with their times. Each stretch is read on its own: read after the words before it, a transcript of a song falls into repeating its chorus."""
        from shared.deepy import transcription
        payload = transcription.transcribe_media(str(path), timestamp_type="word", language=language, condition_on_previous_text=False)
        return [(word["word"], word["start"], word["end"]) for segment in payload["segments"] for word in segment.get("words", []) if word["start"] is not None and word["end"] is not None]

    def submit_generation(self, settings: dict, workspace: str, on_progress=None):
        from shared.deepy.model_downloads import template_models
        required = template_models(settings["template"]) if settings.get("template") else {settings["model_type"]}
        session = self._client().web_session(workspace, required_models=required)
        return session.submit_task(self.expand_template(settings, session), callbacks=_Progress(on_progress))

    def expand_template(self, settings: dict, session=None) -> dict:
        """settings may name a Deepy template ("task/name"), as the shots' do: they start from its settings, as with wangp_generate (whose
        expansion lives inside the MCP server): the template's example prompts dropped, the shot's keys over it, custom_settings merged."""
        if not settings.get("template"):
            return settings
        from shared.mcp.server import _deepy_template_settings
        task, _, name = settings["template"].partition("/")
        base = {key: value for key, value in _deepy_template_settings(session or self._client().web_session(), task, name.strip() or "default")["settings"].items() if key not in ("prompt", "alt_prompt")}
        merged = {**base, **{key: value for key, value in settings.items() if key != "template"}}
        if isinstance(base.get("custom_settings"), dict) and isinstance(settings.get("custom_settings"), dict):
            merged["custom_settings"] = {**base["custom_settings"], **settings["custom_settings"]}
        return merged

    def prompt_guide(self, model_type: str) -> str:
        """How a model's prompts are written, for an agent (its sections, how it names references): its agent prompt help, "" when it has none."""
        model_def = self.plugin.get_model_def(model_type) or {}
        return model_def.get("deepy_prompt_infos", model_def.get("prompt_infos", "")) or ""

    def mockup_task(self, model_type: str, part: dict) -> dict:
        """How a model films one staged part of a 3D screenplay (a model declaring mockup_guide): its prompt, the order of its reference pictures and voices, its input modes."""
        return self.plugin.get_model_handler(model_type).mockup_guide_task(self.plugin.get_base_model_type(model_type), part)

    def singer_voice_unavailable(self) -> str:
        """Song voice replacement needs SeedVC's singing model; speech modes do not preserve the melody."""
        from postprocessing import audio_processors
        from postprocessing.seedvc_processor.bridge import SeedVCBridge
        handler = audio_processors.find_processor(audio_processors.SEEDVC_ONE_SPEAKER_METHOD)
        return "" if handler is not None and audio_processors.read_config_section(handler.server_config, handler)["mode"] == SeedVCBridge.MODE_SINGING else "Select SeedVC v1.0 Singing in Configuration > Extensions to change the singer's voice."

    def upscalers(self) -> list[dict]:
        """WanGP's spatial upsamplers that can run on a video now, each with what it does (its help) and the scales it offers (none: it has one)."""
        from postprocessing import catalog
        return [{"id": process["id"], "label": process["label"], "description": process["description"],
                 "multipliers": next((parameter.get("enum") or [] for parameter in process["parameters"] if parameter["name"] == "multiplier"), [])}
                for process in catalog.query_processes("video") if process["type"] == catalog.PROCESS_TYPE_SPATIAL_UPSAMPLING]

    def upscale_video(self, path, process: str, multiplier, workspace: str, on_progress=None) -> Path:
        """A video at a larger size, by one of WanGP's spatial upsamplers (its Late Post Processing): the same frames, sound and length."""
        from postprocessing import spatial_upsamplers
        value = spatial_upsamplers.build_upsampling_value(process, multiplier)
        if not value:
            raise ValueError(f"No upsampler {process} in this WanGP.")
        result = self._client().web_session(workspace).submit_media_postprocessing(str(path), spatial_upsampling=value, callbacks=_Progress(on_progress)).result()
        files = [file for file in getattr(result, "generated_files", None) or [] if str(file).lower().endswith((".mp4", ".mkv", ".mov", ".webm"))]
        if not getattr(result, "success", False) or not files:
            raise RuntimeError("; ".join(getattr(result, "errors", None) or []) or "The upsampler made no video.")
        return Path(files[0])

    def replace_singer_voice(self, song, voice_samples, workspace: str, on_progress=None) -> Path:
        """The song sung in other voices, by WanGP's SeedVC audio processor as it is: it takes the singing out of the music, converts it and puts
        the music back. voice_samples: one, or two for a duet, in the order their voices are first heard (SeedVC tells the two apart with pyannote)."""
        from postprocessing.audio_processors import SEEDVC_ONE_SPEAKER_METHOD, SEEDVC_TWO_SPEAKERS_METHOD
        if unavailable := self.singer_voice_unavailable():
            raise ValueError(unavailable)
        first, *second = [str(sample) for sample in voice_samples]
        session = self._client().web_session(workspace)
        result = session.submit_audio_postprocessing(str(song), postprocess_audio=SEEDVC_TWO_SPEAKERS_METHOD if second else SEEDVC_ONE_SPEAKER_METHOD, replace_voice_sample=first,
                                                     replace_voice_sample2=second[0] if second else None, callbacks=_Progress(on_progress)).result()
        files = list(getattr(result, "generated_files", None) or [])
        if not getattr(result, "success", False) or not files:
            raise RuntimeError("; ".join(getattr(result, "errors", None) or []) or "SeedVC made no file.")
        return Path(files[0])

    def template_catalog(self, keep=()) -> list[dict]:
        """Deepy's templates of the categories a production uses, as Deepy's settings list them (the built-in ones and the custom one selected
        there), plus the custom templates in `keep` ("category/name") that Showrunner still uses after Deepy's settings moved on; with what the
        video ones take: reference images ("I" in video_prompt_type) and driving audio ("A" in audio_prompt_type)."""
        from shared import resolutions
        from shared.deepy import tool_settings
        from shared.deepy.ui_settings import get_persisted_assistant_tool_ui_settings
        from .templates import EDIT_TASKS, MOVING_TASKS, ROLES, STAGED_TASK, soundtrack_choice
        settings = get_persisted_assistant_tool_ui_settings(self.plugin.server_config)
        catalog = []
        for task in dict.fromkeys(role["task"] for role in ROLES if role["task"] in tool_settings.TOOL_UI_KEYS):  # two roles draw on the image editor's templates; a task Deepy hides offers none
            default = settings[tool_settings.TOOL_UI_KEYS[task]]
            kept = [name for category, _, name in (str(item or "").partition("/") for item in keep) if category == task]
            choices = {variant: label for current in (default, *kept) for label, variant in tool_settings.list_tool_variant_choices(task, current_variant=current)}
            for variant, label in choices.items():
                preset = tool_settings.clone_tool_preset(task, variant)  # the model type of every template: speech models differ in how they take cues
                video = preset if task in (*MOVING_TASKS, *EDIT_TASKS) else {}
                model_def = (self.plugin.get_model_def(preset["model_type"]) or {}) if video or task == "edit_image" else {}  # an image editor may declare its trained swap sentences
                if task in EDIT_TASKS and not model_def.get("video_edit"):  # a remake's shots take painted frames and pins: only a model made for that is offered
                    continue
                if task == STAGED_TASK and not model_def.get("mockup_guide"):  # a staged shot is filmed from its mock-up clip: only a model that follows one
                    continue
                refs = str((preset if task in (*MOVING_TASKS, *EDIT_TASKS, "edit_image") else {}).get("video_prompt_type") or "")  # image edits take the cast's pictures too
                edit = model_def.get("video_edit")
                edit_prompt = self.plugin.get_model_handler(preset["model_type"]).video_edit_prompt(edit) if edit and edit.get("window_prompt") else None
                spoken = None
                if model_def.get("spoken_line_prompt"):
                    model_type = preset["model_type"]
                    spoken = self.plugin.get_model_handler(model_type).spoken_line_prompt(self.plugin.get_base_model_type(model_type), video)
                catalog.append({"task": task, "category": tool_settings.TOOL_DISPLAY_NAMES[task], "name": variant, "label": label, "default": variant == default,
                                "model_type": preset.get("model_type"), "refs": "I" in refs, "audio": "A" in str(video.get("audio_prompt_type") or ""),
                                "video_edit": edit, "edit_prompt": edit_prompt, "needs_mask": task in EDIT_TASKS and "A" in refs,  # what a remake must prepare for it
                                "pixels": resolutions.resolution_budget(model_def)["default"] if task in EDIT_TASKS else None,
                                "soundtrack": soundtrack_choice(model_def),  # "" when its model cannot follow an audio_guide kept as the soundtrack
                                "spoken_line": spoken,  # how its model takes a line to voice, written in its prompt
                                "frame_painter": task == "edit_image" and variant == model_def.get("frame_painter_template"),
                                "swap_prompt": model_def.get("character_swap_prompt"),  # the sentences its model was trained on to replace people, filled by the frame painter
                                "mockup_guide": model_def.get("mockup_guide"),  # what one mock-up clip may hold for its model: frames and their grid, pictures, voices
                                "sized_by_ref": "K" in refs,  # its output takes the first reference's size, not the production's format
                                "shortest_s": math.floor(model_def.get("frames_minimum", 0) / model_def.get("fps", 16) * 1000) / 1000,  # the shortest take its model makes
                                "take_frames": [model_def.get("frames_minimum", 0), model_def.get("frames_steps", 1), model_def.get("fps", 16)],  # its first length and the steps after it
                                "longest_frames": video.get("sliding_window_size") or (model_def.get("sliding_window_defaults") or {}).get("window_default"),  # the longest take of one window: past it, WanGP generates a second one
                                "sliding_window": bool(model_def.get("sliding_window")),  # its model continues a take past one window
                                "window_max": (model_def.get("sliding_window_defaults") or {}).get("window_max"),  # the longest one window can be
                                # what its model starts or ends a video on: S a start picture, E an end picture, V the end of another video it continues
                                "frames": "".join(letter for letter in "SEV" if letter in str(model_def.get("image_prompt_types_allowed") or "") and (letter != "V" or model_def.get("video_continuation"))),
                                "overlap": video.get("sliding_window_overlap") or (model_def.get("sliding_window_defaults") or {}).get("overlap_default") or 1})  # the frames a continuation shares with the video it continues
        for task in EDIT_TASKS:  # Deepy's settings selected another editing model: a remake uses the first one made for it
            entries = [entry for entry in catalog if entry["task"] == task]
            if entries and not any(entry["default"] for entry in entries):
                entries[0]["default"] = True
        return catalog

    def default_templates(self) -> dict:
        """The templates new productions start with, by kind of shot or media (the brief's picks)."""
        return self.plugin.config().get("templates") or {}

    def save_default_templates(self, picks: dict) -> None:
        self.plugin.save_config(templates=picks)

    def prompt_rules(self) -> dict:
        """The user's rules for writing prompts with a template ("category/name": text), for every production."""
        return self.plugin.config().get("prompt_rules") or {}

    def save_prompt_rules(self, rules: dict) -> None:
        self.plugin.save_config(prompt_rules=rules)

    def frame_size(self, entry: dict, resolution: str) -> str:
        """The size a template's model makes of a resolution: fitted to its grid, as generation does."""
        from shared import resolutions
        return resolutions.align_resolution_value(resolution, (self.plugin.get_model_def(entry["model_type"]) or {}).get("vae_block_size", 16))

    def card_buttons(self) -> list[dict]:
        """The buttons other plugins add to the cast cards."""
        return list(self.plugin.card_buttons.values())

    def settings(self) -> dict:
        """Showrunner's own settings (its Settings screen), for every production."""
        config = self.plugin.config()
        return {"notify_turns": bool(config.get("notify_turns")), "cast_loras": bool(config.get("cast_loras")), "show_all_errors": bool(config.get("show_all_errors")), "show_deepy_tab": bool(config.get("show_deepy_tab")), "any_shot_length": bool(config.get("any_shot_length"))}

    def save_settings(self, **fields) -> None:
        self.plugin.save_config(**fields)

    def notify(self, title: str, message: str) -> None:
        """WanGP's notification sound on this computer, whatever it does for generations, at its volume, and its notification destinations when any is set."""
        from shared.notifications import send_notification_async
        from shared.utils.notification_sound import play_notification_async
        config = self.plugin.server_config
        play_notification_async(config.get("notification_sound_volume", 50))
        send_notification_async(config, title, message)

    def lora_folder(self, model_type: str) -> str | None:
        """The LoRA folder of a model (None: it takes no LoRAs): a LoRA fits the models that share its folder."""
        return None if (self.plugin.get_model_def(model_type) or {}).get("no_lora") else self._client().web_session().get_lora_dir(model_type)

    def list_loras(self, model_type: str) -> list[str]:
        return list(self._client().web_session().list_loras(model_type)["loras"])

    def template_loras(self, template: str) -> tuple[list[str], str]:
        """The LoRAs a Deepy template generates with, and their multipliers."""
        from shared.mcp.server import _deepy_template_settings
        task, _, name = template.partition("/")
        settings = _deepy_template_settings(self._client().web_session(), task, name.strip() or "default")["settings"]
        return list(settings.get("activated_loras") or []), str(settings.get("loras_multipliers") or "")

    def encode_settings(self):
        from shared.utils.audio_video import get_mp4_audio_codec_settings, get_video_audio_extra_args
        from shared.utils.video_codecs import get_video_container_extension, get_video_encode_args
        config = self.plugin.server_config
        container = str(config.get("video_container", "mp4") or "mp4")
        audio_key = str(config.get("audio_output_codec", "aac_128") or "aac_128")
        audio = get_mp4_audio_codec_settings(audio_key)
        audio_args = ["-c:a", audio["codec"], *get_video_audio_extra_args(audio_key), *(["-b:a", audio["bitrate"]] if audio.get("bitrate") else [])]
        codec = str(config.get("video_output_codec", "libx264_8") or "libx264_8")
        return lambda size: get_video_encode_args(codec, container, size=size), audio_args, get_video_container_extension(container)  # video arguments for the edit's frame size


class ShowrunnerPlugin(WAN2GPPlugin):
    deepy_workspace_icon = "🎬"

    def __init__(self):
        super().__init__()
        self.name = PlugIn_Name
        self.version = "0.2.1"
        self.description = "Productions directed by Deepy: music videos, films, ads and stories, defined and reviewed shot by shot."
        self._showrunner = None
        self._lock = threading.Lock()
        self.card_buttons = {}  # other plugins' buttons on the cast cards, by plugin and label (plugin_api.py)

    def setup_ui(self):
        self.register_workspace_provider(self.owns_workspace, self.prepare_workspace_delete, legacy_title=self.legacy_workspace_title,
                                         history_sessions=self.history_sessions)
        self.request_global("server_config")
        self.request_global("args")
        self.request_global("get_model_def")  # which templates can follow a soundtrack
        for name in ("get_model_handler", "get_base_model_type"):  # model-specific prompts for a shot, including dialogue and staging
            self.request_global(name)
        for name in ("is_generation_in_progress", "release_model", "release_extension_offloadobjs"):  # pausing the director frees the GPU
            self.request_global(name)
        self.request_global("load_settings_from_file")  # a shot sent to the video generator
        for name in ("state", "main_tabs", "refresh_form_trigger", "model_choice_target"):
            self.request_component(name)
        self.add_custom_js(GENERATOR_BRIDGE)
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui)
        self.register_web_app(WEB_PATH, self.create_web_app)
        from .toolbox import ShowrunnerToolbox
        ShowrunnerToolbox(_LazyShowrunner(self)).register(self)

    def owns_workspace(self, folder):
        if folder.name != "media":
            return False
        root = self._showrunner.store.root if self._showrunner else Path(self.config()["productions_root"]).expanduser()
        return folder.parent.parent == root.resolve()

    @staticmethod
    def history_sessions(folders):
        from .store import DOCUMENT, SESSION
        for folder in folders:
            production = folder.parent
            if (production / DOCUMENT).is_file():
                yield WorkspaceSession(folder, production / SESSION, f"#/p/{production.name}", documents=production / "documents")

    @staticmethod
    def legacy_workspace_title(folder, name):
        from .store import DOCUMENT
        if not name.startswith("Showrunner - "):
            return
        try:
            title = json.loads((folder.parent / DOCUMENT).read_text(encoding="utf-8"))["title"]
        except (OSError, ValueError, KeyError, TypeError):
            return
        if not isinstance(title, str):
            return
        original = f"Showrunner - {title}"[:120].strip()
        if name == original or re.fullmatch(re.escape(original[:112]) + r" \(\d+\)", name):
            return title[:120].strip()

    def prepare_workspace_delete(self, folder):
        from .store import DOCUMENT
        production = folder.parent
        if not (production / DOCUMENT).is_file():
            return "The Showrunner production is already gone. Only the workspace will be removed.", [], None
        target = self.showrunner.store.get(production.name)
        if target.folder.resolve() != production:
            raise ValueError("The Showrunner production folder has changed.")
        title = target.snapshot()["title"]
        warning = f'The Showrunner production “{title}”, including its Deepy chat, versions, exports and media, will also move to the trash.'
        return warning, [target.id, production.stat().st_ctime_ns], lambda: self.showrunner.trash_workspace(target.id)

    def settings_folder(self) -> Path:
        """The plugin's configuration lives in WanGP's settings folder."""
        from .store import settings_folder
        return settings_folder(getattr(self.args, "settings", None))

    def config(self) -> dict:
        path = self.settings_folder() / "config.json"
        config = {"productions_root": str(self.settings_folder() / "productions")}
        if path.is_file():
            config.update(json.loads(path.read_text(encoding="utf-8")))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config, indent=1), encoding="utf-8")
        return config

    def save_config(self, **fields) -> None:
        with self._lock:
            (self.settings_folder() / "config.json").write_text(json.dumps({**self.config(), **fields}, indent=1), encoding="utf-8")

    @property
    def showrunner(self):
        with self._lock:
            if self._showrunner is None:
                from .service import Showrunner
                from .store import ProductionStore
                root = Path(os.path.expanduser(self.config()["productions_root"]))
                self._showrunner = Showrunner(ProductionStore(root), WanGPHost(self))
            return self._showrunner

    def plugin_api(self, plugin):
        from .plugin_api import ShowrunnerAPI
        return ShowrunnerAPI(self, plugin)

    def create_web_app(self):
        from .api import create_app
        return create_app(self.showrunner)

    def create_ui(self):
        # data-src: WanGP's navigation loads the app when its tab is first shown and tells it when the tab is hidden.
        gr.HTML(f"""<div class="wangp-addon-web-view">
  <iframe data-src=".{WEB_PATH}/?embedded=1" title="Showrunner" allow="fullscreen; clipboard-write" style="width:100%;height:calc(100vh - 150px);min-height:640px;border:0;background:#0b0d12"></iframe>
</div>
""", padding=False)
        # A shot sent to the video generator: the page names its settings file (GENERATOR_BRIDGE), the generator's form loads it as from a settings file.
        path = gr.Textbox(visible=False, elem_id="showrunner_generator_path")
        load = gr.Button(visible=False, elem_id="showrunner_generator_load")
        load.click(fn=self.to_generator, inputs=[self.state, path], outputs=[self.refresh_form_trigger, self.model_choice_target], show_progress="hidden").then(
            fn=self.goto_media_tab, inputs=[self.state], outputs=[self.main_tabs])

    def to_generator(self, state, path):
        """Load a shot's settings file, written by the Showrunner page's Open in the Video Generator, into the generator's form (its model chosen)."""
        path = Path(str(path or "")).resolve()
        if path.suffix != ".json" or path.parent.name != "generator" or not path.is_relative_to(self.showrunner.store.root.resolve()) or not path.is_file():
            raise gr.Error("This is not a shot's settings file of Showrunner.")
        return self.load_settings_from_file(state, str(path))[:2]


# In WanGP's page: the Showrunner tab's message "open this shot's settings in the video generator" sets the hidden path and presses the hidden button.
GENERATOR_BRIDGE = r"""
window.addEventListener("message", event => {
  if (event.origin !== location.origin || event.data?.wangpShowrunner !== "generator" || typeof event.data.path !== "string") return;
  const root = window.gradioApp ? window.gradioApp() : document;
  const input = root.querySelector("#showrunner_generator_path textarea, #showrunner_generator_path input");
  const button = root.querySelector("#showrunner_generator_load button, button#showrunner_generator_load, #showrunner_generator_load");
  if (!input || !button) return;
  input.value = event.data.path;
  input.dispatchEvent(new Event("input", { bubbles: true }));
  setTimeout(() => button.click(), 50);
});
"""


class _LazyShowrunner:
    """The toolbox is registered at setup, before WanGP's globals exist; it reaches the Showrunner on its first call."""

    def __init__(self, plugin):
        self._plugin = plugin

    def __getattr__(self, name):
        return getattr(self._plugin.showrunner, name)
