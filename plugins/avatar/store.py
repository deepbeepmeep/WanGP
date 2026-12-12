# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The Avatar plugin's settings (<settings>/avatar/config.json), its custom avatars and their portraits, and its conversations: one folder
each (sessions/<id>: conversation.json, transcript.jsonl, clips.jsonl, the recordings of its spoken lines, and its Deepy session in deepy/)."""
import copy
import io
import json
import re
import subprocess
import threading
import time
import uuid
import zipfile
from pathlib import Path

from .presets import DEFAULT_VOICE, PRESETS, PRESET_IDS, USER_VOICES, VOICES

WEB = Path(__file__).with_name("web")
RESOLUTIONS = {"480p": "480x832", "540p": "544x960", "720p": "720x1280"}
SAMPLE_SECONDS, SAMPLE_MIN_SECONDS = 60, 3  # a custom voice sample: kept up to the speaker encoder's 60 s; shorter than 3 s, refused
# kv_cache: the avatar model's KV Cache setting (its choices in its model definition); memory_profile: the avatar's MMGP memory profile
# (WanGP's choices), Profile 1 by default: its blocks kept in VRAM by the dynamic preload, every model of a chunk loaded beside the others
# weights / text_encoder / upscaling / playback: the avatar's Weights, Text Encoder, Upscaling and Line Playback settings (WEIGHTS,
# TEXT_ENCODERS, UPSCALING, PLAYBACK), Auto by default (engine.auto_weights / auto_text_encoder / auto_upscaling / auto_playback)
# user_name / user_about / user_voice: About You (the user's name and few words about them for the characters, and the voice of the requests
# they typed in an exported conversation: a stock voice of USER_VOICES or "sample", their own voice sample)
DEFAULTS = {"mode": "solo", "solo": "zoe", "group": ["zoe", "jack", "gizmo"], "resolution": "480p", "custom": [], "user_name": "", "user_about": "", "user_voice": "you_male", "idle_animation": True,
            "kv_cache": "int8", "memory_profile": "auto", "memory": "off", "while_working": "finish", "weights": "auto", "text_encoder": "auto",
            "upscaling": "auto", "playback": "auto"}
# The avatar's weights: one model per format, its backbone and refiner in that format (as Vidu S3 Editing's).
# value -> (label, detail, {an RTX 50: model type})
WEIGHTS = {
    "int8": ("INT8", "The most faithful picture: an 8-bit backbone and refiner, about 24 GB of weights.",
             {False: "vidu_s3_avatar_mini", True: "vidu_s3_avatar_mini"}),
    "nvfp4": ("NVFP4", "RTX 50: the backbone's video layers in NVFP4, the others in INT8, an NVFP4 refiner (18.5 GB); a little less faithful.",
              {True: "vidu_s3_avatar_mini_nvfp4"}),
    "w4a8": ("W4A8", "The smallest: a 4-bit backbone and refiner (about 13.7 GB), for 24 GB and smaller GPUs; a little less faithful to the portrait.",
             {False: "vidu_s3_avatar_mini_w4a8", True: "vidu_s3_avatar_mini_w4a8"}),
}
# The text encoder that reads the avatar's directions (T5Gemma 9B): value -> (label, detail, the Vidu S3 loading config: its first group, the
# Text Encoder; "" its Auto, forced to 8-bit)
TEXT_ENCODERS = {
    "int8": ("8-bit", "The 8-bit encoder (about 10 GB): reads directions the most exactly.", ""),
    "w4a8": ("4-bit", "The 4-bit encoder (about 6.5 GB): less RAM and a faster load; it reads directions slightly less exactly, with no visible difference in tests.", "w4a8"),
}
# How the avatar is made and shown: at a share of the Video Quality's size, DLSS 5 Neural Rendering (Windows, RTX 30 and newer) bringing it
# back up. value -> (label, detail, share of the Video Quality's width and height, DLSS 5 mode or None)
UPSCALING = {
    "off": ("Off", "Made at the Video Quality's size.", 1, None),
    "two_thirds": ("2/3 + DLSS x1.5", "Made at two thirds of the Video Quality's size, which DLSS 5 brings back: about twice as fast.", 2 / 3, 1.5),
    "half": ("1/2 + DLSS x2", "Made at half the Video Quality's size, which DLSS 5 brings back: faster still, a little softer.", 1 / 2, 2),
    "dlss2": ("DLSS x2", "Made at the Video Quality's size and shown twice as large by DLSS 5: sharper on a large screen, a little slower.", 1, 2),
}
# How a line plays on the page: as it is made, after a delay estimated so that it does not stop, or once made in full (the GPUs that cannot
# make the avatar in real time: their estimated delays still let a line stop or stutter now and then). value -> (label, detail)
PLAYBACK = {
    "live": ("Live", "Each line plays as it is made, after a short delay estimated so that it does not stop: the quickest answers when the GPU keeps up with real time."),
    "whole": ("Whole Line", "Each line is made in full, then played: a longer wait before each line, but it never stops or stutters. For GPUs that cannot make the avatar in real time."),
}
# while_working: what the user's words do while Deepy runs a generation (an image it announced): wait for it, or cancel it
WHILE_WORKING_CHOICES = [
    {"value": "finish", "label": "Let It Finish", "detail": "What Deepy is making (an image, a video) finishes, then it answers what you said."},
    {"value": "cancel", "label": "Cancel the Work", "detail": "What Deepy is making is cancelled at once and it answers what you said: a change of mind costs "
     "no wait, but a remark while you wait cancels it too."},
]
# memory: what the characters remember between conversations (each conversation's own notes are always kept, in its Deepy session)
MEMORY_CHOICES = [
    {"value": "off", "label": "Off", "detail": "Each conversation remembers only itself."},
    {"value": "avatars", "label": "Avatars' Memory", "detail": "Every character and conversation shares notes about you (your name, tastes, plans, what was talked "
     "about), kept apart from your main Deepy's notes."},
    {"value": "deepy", "label": "My Deepy Memory", "detail": "The characters use your Deepy notes, shared with Deepy and the other apps (Configuration > "
     "Deepy > Memory, where shared memory must be on)."},
]
MAX_GROUP = 3


class AvatarStore:
    def __init__(self, settings_root):
        self.root = Path(settings_root) / "avatar"
        self.portraits = self.root / "portraits"
        self.voice_samples = self.root / "voices"  # the voice samples of custom avatars (mono 16 kHz WAV, as ZONOS3's speaker encoder reads them)
        self.you_sample = self.voice_samples / "_you.wav"  # the user's own (About You; avatar ids never start with "_")
        self.sessions = self.root / "sessions"
        self.media = self.root / "media"
        self.memory = self.root / "memory"  # the Avatars' Memory notes (Deepy's @memory for the characters)
        for folder in (self.portraits, self.voice_samples, self.sessions, self.media):
            folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ---------------------------------------------------------------------------------------------------------------- config

    def config(self):
        with self._lock:
            return self._read()

    def _read(self):
        path = self.root / "config.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (OSError, ValueError):
            data = {}
        config = {**copy.deepcopy(DEFAULTS), **{key: value for key, value in data.items() if key in DEFAULTS}}
        known = set(PRESET_IDS) | {avatar["id"] for avatar in config["custom"]}
        config["solo"] = config["solo"] if config["solo"] in known else DEFAULTS["solo"]
        config["group"] = [avatar for avatar in config["group"] if avatar in known][:MAX_GROUP] or list(DEFAULTS["group"])
        config["mode"] = config["mode"] if config["mode"] in ("solo", "group") else "solo"
        config["resolution"] = config["resolution"] if config["resolution"] in RESOLUTIONS else "480p"
        config["idle_animation"] = bool(config["idle_animation"])
        config["kv_cache"] = str(config["kv_cache"])
        config["memory"] = config["memory"] if config["memory"] in [choice["value"] for choice in MEMORY_CHOICES] else DEFAULTS["memory"]
        config["while_working"] = config["while_working"] if config["while_working"] in [choice["value"] for choice in WHILE_WORKING_CHOICES] else DEFAULTS["while_working"]
        config["weights"] = config["weights"] if config["weights"] in WEIGHTS else "auto"
        config["text_encoder"] = config["text_encoder"] if config["text_encoder"] in TEXT_ENCODERS else "auto"
        config["upscaling"] = config["upscaling"] if config["upscaling"] in UPSCALING else "auto"
        config["playback"] = config["playback"] if config["playback"] in PLAYBACK else "auto"
        config["user_name"], config["user_about"] = str(config["user_name"])[:40], str(config["user_about"])[:600]
        config["user_voice"] = config["user_voice"] if config["user_voice"] in USER_VOICES or config["user_voice"] == "sample" and self.you_sample.is_file() else DEFAULTS["user_voice"]
        try:
            profile = float(config["memory_profile"])
            config["memory_profile"] = int(profile) if profile.is_integer() else profile
        except (TypeError, ValueError):
            config["memory_profile"] = "auto"  # (Auto, or a value that is not a profile)
        return config

    def update(self, **fields):
        with self._lock:
            config = self._read()
            config.update({key: value for key, value in fields.items() if key in DEFAULTS and key != "custom"})
            self._write(config)
            return self._read()

    def _write(self, config):
        path = self.root / "config.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(config, indent=1), encoding="utf-8")
        temporary.replace(path)

    # ---------------------------------------------------------------------------------------------------------------- avatars

    def avatars(self):
        """Every avatar: the built-in ones, then the user's, with their portrait's URL path and file."""
        config = self.config()
        result = []
        for preset in PRESETS:
            result.append({**preset, "builtin": True, "portrait_url": f"portraits/{preset['id']}.jpg", "portrait": str(WEB / "portraits" / f"{preset['id']}.jpg")})
        for avatar in config["custom"]:
            portrait, sample = self._portrait_path(avatar), self.voice_samples / f"{avatar['id']}.wav"
            extra = {"voice_sample": str(sample), "voice_sample_url": f"api/voice_sample/{avatar['id']}?v={int(sample.stat().st_mtime)}"} if sample.is_file() else {}
            voice = avatar["voice"] if avatar["voice"] != "sample" or extra else DEFAULT_VOICE
            result.append({**avatar, "voice": voice, **extra, "builtin": False, "portrait": str(portrait),
                           "portrait_url": f"api/portrait/{avatar['id']}?v={int(portrait.stat().st_mtime) if portrait.is_file() else 0}"})
        return result

    def avatar(self, avatar_id):
        return next((avatar for avatar in self.avatars() if avatar["id"] == avatar_id), None)

    def _portrait_path(self, avatar):
        source = avatar.get("portrait_source", "")
        if source in PRESET_IDS:  # a custom avatar with a built-in portrait
            return WEB / "portraits" / f"{source}.jpg"
        return self.portraits / f"{avatar['id']}.jpg"

    def save_avatar(self, data, portrait_bytes=None, sample=None):
        """Creates or updates a custom avatar (data: id or none, name, personality, look, voice: a preset or "sample", portrait_source: a built-in
        id or "upload", voice_sample: "remove" to drop its sample). sample: (the bytes of an audio file, its name), the voice it speaks with."""
        name = " ".join(str(data.get("name", "")).split())[:40]
        if not name:
            raise ValueError("An avatar needs a name.")
        voice = data.get("voice") if data.get("voice") in VOICES or data.get("voice") == "sample" else DEFAULT_VOICE
        with self._lock:
            config = self._read()
            avatar_id = str(data.get("id") or "")
            existing = next((avatar for avatar in config["custom"] if avatar["id"] == avatar_id), None)
            if avatar_id in PRESET_IDS or (avatar_id and existing is None):
                avatar_id, existing = "", None  # a built-in avatar edited: saved as a new one
            if not avatar_id:
                avatar_id = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24] + "-" + uuid.uuid4().hex[:6]
            source = data.get("portrait_source") or (existing or {}).get("portrait_source") or ""
            if portrait_bytes is not None:
                self._store_portrait(avatar_id, portrait_bytes)
                source = "upload"
            if source not in PRESET_IDS and not (self.portraits / f"{avatar_id}.jpg").is_file():
                raise ValueError("Choose a portrait for this avatar: a built-in one or an image of your own.")
            sample_path = self.voice_samples / f"{avatar_id}.wav"
            if sample is not None:
                self._store_sample(sample_path, *sample)
            elif data.get("voice_sample") == "remove" and sample_path.is_file():
                sample_path.unlink()
            if voice == "sample" and not sample_path.is_file():
                voice = (existing or {}).get("voice") if (existing or {}).get("voice") in VOICES else DEFAULT_VOICE
            avatar = {"id": avatar_id, "name": name, "voice": voice, "portrait_source": source, "updated": time.time(),
                      "personality": str(data.get("personality", "")).strip()[:1500], "look": str(data.get("look", "")).strip()[:300]}
            config["custom"] = [avatar if item["id"] == avatar_id else item for item in config["custom"]] if existing else config["custom"] + [avatar]
            self._write(config)
        return self.avatar(avatar_id)

    def you(self):
        """About You: the user's name, their few words, the voice of their typed requests in exported conversations and their sample's URL."""
        config = self.config()
        sample = self.you_sample
        return {"name": config["user_name"], "about": config["user_about"], "voice": config["user_voice"],
                **({"voice_sample_url": f"api/you/voice_sample?v={int(sample.stat().st_mtime)}"} if sample.is_file() else {})}

    def save_you(self, data, sample=None):
        """Saves About You (data: name, about, voice: a stock voice or "sample", voice_sample: "remove" to drop the sample). sample: (the bytes of
        an audio file, its name)."""
        if sample is not None:
            self._store_sample(self.you_sample, *sample)
        elif data.get("voice_sample") == "remove":
            self.you_sample.unlink(missing_ok=True)
        voice = data.get("voice") if data.get("voice") in USER_VOICES or data.get("voice") == "sample" and self.you_sample.is_file() else DEFAULTS["user_voice"]
        self.update(user_name=" ".join(str(data.get("name", "")).split())[:40], user_about=str(data.get("about", "")).strip()[:600], user_voice=voice)
        return self.you()

    def export_avatar(self, avatar_id):
        """An avatar as the bytes of a zip file: avatar.json (its name, personality, look and voice), portrait.jpg and voice_sample.wav (a
        voice of its own). Returns (its name, the bytes)."""
        avatar = self.avatar(avatar_id)
        if avatar is None:
            raise ValueError("This avatar does not exist.")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            fields = {"format": "wangp-avatar", "version": 1, **{key: avatar.get(key, "") for key in ("name", "personality", "look", "voice")}}
            archive.writestr("avatar.json", json.dumps(fields, indent=2, ensure_ascii=False))
            archive.write(avatar["portrait"], "portrait.jpg")
            if avatar.get("voice_sample"):
                archive.write(avatar["voice_sample"], "voice_sample.wav")
        return avatar["name"], buffer.getvalue()

    def import_avatar(self, data):
        """A zip file of export_avatar -> a new avatar of the user's (its other files are ignored)."""
        try:
            archive = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            raise ValueError("This is not an avatar file (a .zip exported by the Avatar app).") from None
        with archive:
            names = set(archive.namelist())
            if not {"avatar.json", "portrait.jpg"} <= names:
                raise ValueError("This is not an avatar file: it has no avatar.json or no portrait.jpg.")
            def read(name, limit):
                with archive.open(name) as file:
                    content = file.read(limit + 1)
                if len(content) > limit:
                    raise ValueError(f"The {name} of this avatar file is too large.")
                return content
            try:
                fields = json.loads(read("avatar.json", 2**20).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                fields = None
            if not isinstance(fields, dict):
                raise ValueError("The avatar.json of this avatar file cannot be read.")
            portrait = read("portrait.jpg", 20 * 2**20)
            sample = (read("voice_sample.wav", 50 * 2**20), "voice_sample.wav") if "voice_sample.wav" in names else None
        fields = {**{key: str(fields.get(key) or "") for key in ("name", "personality", "look", "voice")}, "id": "", "portrait_source": "upload"}
        return self.save_avatar(fields, portrait, sample)

    def _store_portrait(self, avatar_id, data):
        import io
        from PIL import Image, ImageOps
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        if max(image.size) > 2048:
            image.thumbnail((2048, 2048))
        image.save(self.portraits / f"{avatar_id}.jpg", quality=92)

    @staticmethod
    def _store_sample(path, data, filename):
        """An audio file of the user's -> mono 16 kHz 16-bit WAV, its first SAMPLE_SECONDS (ffmpeg reads any format a browser records)."""
        import soundfile
        from shared.utils.video_decode import resolve_media_binary
        suffix = Path(filename or "sample").suffix.lower()[:8] or ".audio"
        source = path.with_name(f"{path.stem}.upload{suffix}")
        source.write_bytes(data)
        try:
            result = subprocess.run([resolve_media_binary("ffmpeg"), "-y", "-loglevel", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                                     "-t", str(SAMPLE_SECONDS), "-c:a", "pcm_s16le", str(path.with_suffix(".tmp.wav"))], capture_output=True, text=True)
            if result.returncode:
                raise ValueError(f"This voice sample could not be read as audio ({result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'unknown format'}).")
            seconds = soundfile.info(str(path.with_suffix(".tmp.wav"))).duration
            if seconds < SAMPLE_MIN_SECONDS:
                path.with_suffix(".tmp.wav").unlink()
                raise ValueError(f"This voice sample lasts {seconds:.1f} s: give at least {SAMPLE_MIN_SECONDS} seconds of speech (10 to 30 work best).")
            path.with_suffix(".tmp.wav").replace(path)
        finally:
            source.unlink(missing_ok=True)

    def delete_avatar(self, avatar_id):
        with self._lock:
            config = self._read()
            config["custom"] = [avatar for avatar in config["custom"] if avatar["id"] != avatar_id]
            self._write(config)
        for path in (self.portraits / f"{avatar_id}.jpg", self.voice_samples / f"{avatar_id}.wav"):
            path.unlink(missing_ok=True)

    # ---------------------------------------------------------------------------------------------------------------- conversations

    @staticmethod
    def cast_key(cast_ids):
        return "-".join(sorted(cast_ids))

    def conversation_dir(self, conversation_id):
        if not re.fullmatch(r"[\w-]+", conversation_id or ""):
            raise ValueError("Unknown conversation.")
        return self.sessions / conversation_id

    def deepy_dir(self, conversation_id):
        """The folder of a conversation's Deepy session (Deepy takes an empty folder or one of its sessions): deepy/, or the conversation's own
        folder for the single conversation a cast had in the first versions."""
        folder = self.conversation_dir(conversation_id)
        return folder if (folder / "session.json").is_file() else folder / "deepy"

    def conversations(self, cast_ids):
        """The conversations of a cast, the latest first: id, cast, title (the user's first words, else the character's), created, updated,
        lines."""
        key = self.cast_key(cast_ids)
        legacy = self.sessions / key  # a cast's single conversation of the first versions
        if (legacy / "session.json").is_file() and not (legacy / "conversation.json").is_file():
            self._write_json(legacy / "conversation.json", {"cast": sorted(cast_ids), "created": legacy.stat().st_ctime})
        return self._conversations(lambda cast: self.cast_key(cast) == key)

    def group_conversations(self, known_ids):
        """The group conversations of every cast whose characters all exist (known_ids), the latest first."""
        known = set(known_ids)
        return self._conversations(lambda cast: len(cast) > 1 and known.issuperset(cast))

    def _conversations(self, wanted):
        result = []
        for folder in self.sessions.iterdir():
            info = self._read_json(folder / "conversation.json")
            if not info or not wanted(info.get("cast", [])):
                continue
            session, transcript = self.deepy_dir(folder.name) / "session.json", folder / "transcript.jsonl"
            updated = max(path.stat().st_mtime for path in (folder / "conversation.json", transcript, session) if path.is_file())
            lines = self._read_lines(transcript)
            first = next((line for line in lines if line.get("role") == "user"), lines[0] if lines else None)
            title = " ".join(str((first or {}).get("text", "")).split())
            result.append({"id": folder.name, "cast": list(info.get("cast", [])), "title": title if len(title) <= 70 else title[:69].rstrip() + "…",
                           "created": info.get("created", updated), "updated": updated, "lines": len(lines)})
        return sorted(result, key=lambda item: -item["updated"])

    def new_conversation(self, cast_ids):
        conversation_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        folder = self.sessions / conversation_id
        folder.mkdir(parents=True)
        self._write_json(folder / "conversation.json", {"cast": sorted(cast_ids), "created": time.time()})
        return conversation_id

    def conversation_info(self, conversation_id):
        """conversation.json: its cast, creation time and the settings of its sessions."""
        return self._read_json(self.conversation_dir(conversation_id) / "conversation.json") or {}

    def note_session(self, conversation_id, settings):
        """Adds a session's settings to its conversation (an exported video's metadata lists them; the last 50 kept)."""
        with self._lock:
            path = self.conversation_dir(conversation_id) / "conversation.json"
            info = self._read_json(path) or {}
            info["sessions"] = (info.get("sessions") or [])[-49:] + [settings]
            self._write_json(path, info)

    def delete_conversation(self, conversation_id):
        import shutil
        folder = self.conversation_dir(conversation_id)
        if (folder / "conversation.json").is_file():
            shutil.rmtree(folder, ignore_errors=True)

    def transcript(self, conversation_id):
        return self._read_lines(self.conversation_dir(conversation_id) / "transcript.jsonl")

    def clips(self, conversation_id):
        return self._read_lines(self.conversation_dir(conversation_id) / "clips.jsonl")

    def append(self, conversation_id, name, entry):
        """Appends an entry to the conversation's transcript.jsonl or clips.jsonl."""
        with self._lock, (self.conversation_dir(conversation_id) / name).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def table(self, conversation_id):
        """What the characters of a conversation put on their tables: avatar id -> [{"key", "path", "kind", "name"}], oldest first."""
        return self._read_json(self.conversation_dir(conversation_id) / "table.json") or {}

    def save_table(self, conversation_id, table):
        self._write_json(self.conversation_dir(conversation_id) / "table.json", table)

    def shows(self, conversation_id):
        """The images each character of a conversation took last (show): avatar id -> {"images": [[path, description, use]], "action"}."""
        return self._read_json(self.conversation_dir(conversation_id) / "shows.json") or {}

    def save_shows(self, conversation_id, shows):
        self._write_json(self.conversation_dir(conversation_id) / "shows.json", shows)

    def memory_notes(self):
        """The Avatars' Memory notes, the most recently changed first (shared.deepy.memory.notes)."""
        from shared.deepy import memory
        return memory.notes(self.memory) if self.memory.is_dir() else []

    def forget(self, name=None):
        """Deletes an Avatars' Memory note (its file name), or all of them."""
        if name is not None and not re.fullmatch(r"[\w .-]+\.md", name):
            raise ValueError("Unknown note.")
        for path in [self.memory / name] if name is not None else list(self.memory.glob("*.md")) if self.memory.is_dir() else []:
            path.unlink(missing_ok=True)

    def update_entry(self, conversation_id, name, entry_id, fields):
        """Updates the entry entry_id of the conversation's transcript.jsonl or clips.jsonl with fields (None: removes it)."""
        path = self.conversation_dir(conversation_id) / name
        with self._lock:
            entries = [entry if entry.get("id") != entry_id else None if fields is None else {**entry, **fields} for entry in self._read_lines(path)]
            path.write_text("".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries if entry is not None), encoding="utf-8")

    @staticmethod
    def _read_lines(path):
        if not path.is_file():
            return []
        entries = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                entries.append(json.loads(line))
            except ValueError:  # a line cut by a crash
                pass
        return entries

    @staticmethod
    def _read_json(path):
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _write_json(path, data):
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
