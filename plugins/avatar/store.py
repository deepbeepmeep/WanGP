# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The Avatar plugin's settings (<settings>/avatar/config.json), its custom avatars and their portraits, and its conversations: one folder
each (sessions/<id>: conversation.json, transcript.jsonl, clips.jsonl, the recordings of its spoken lines, and its Deepy session in deepy/)."""
import copy
import json
import re
import threading
import time
import uuid
from pathlib import Path

from .presets import DEFAULT_VOICE, PRESETS, PRESET_IDS, VOICES

WEB = Path(__file__).with_name("web")
RESOLUTIONS = {"480p": "480x832", "540p": "544x960", "720p": "720x1280"}
# kv_cache: the avatar model's KV Cache setting (its choices in its model definition); memory_profile: the avatar's MMGP memory profile
# (WanGP's choices), Profile 1 by default: its blocks kept in VRAM by the dynamic preload, every model of a chunk loaded beside the others
# weights / upscaling: the avatar's Weights and Upscaling settings (WEIGHTS, UPSCALING), Auto by default (engine.auto_weights / auto_upscaling)
DEFAULTS = {"mode": "solo", "solo": "zoe", "group": ["zoe", "jack", "gizmo"], "resolution": "480p", "custom": [], "user_name": "", "idle_animation": True,
            "kv_cache": "int8", "memory_profile": "auto", "memory": "off", "while_working": "finish", "weights": "auto", "upscaling": "auto"}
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
# How the avatar is made and shown: at a share of the Video Quality's size, DLSS 5 Neural Rendering (Windows, RTX 30 and newer) bringing it
# back up. value -> (label, detail, share of the Video Quality's width and height, DLSS 5 mode or None)
UPSCALING = {
    "off": ("Off", "Made at the Video Quality's size.", 1, None),
    "two_thirds": ("2/3 + DLSS x1.5", "Made at two thirds of the Video Quality's size, which DLSS 5 brings back: about twice as fast.", 2 / 3, 1.5),
    "half": ("1/2 + DLSS x2", "Made at half the Video Quality's size, which DLSS 5 brings back: faster still, a little softer.", 1 / 2, 2),
    "dlss2": ("DLSS x2", "Made at the Video Quality's size and shown twice as large by DLSS 5: sharper on a large screen, a little slower.", 1, 2),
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
        self.sessions = self.root / "sessions"
        self.media = self.root / "media"
        self.memory = self.root / "memory"  # the Avatars' Memory notes (Deepy's @memory for the characters)
        for folder in (self.portraits, self.sessions, self.media):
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
        config["upscaling"] = config["upscaling"] if config["upscaling"] in UPSCALING else "auto"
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
            portrait = self._portrait_path(avatar)
            result.append({**avatar, "builtin": False, "portrait_url": f"api/portrait/{avatar['id']}?v={int(portrait.stat().st_mtime) if portrait.is_file() else 0}", "portrait": str(portrait)})
        return result

    def avatar(self, avatar_id):
        return next((avatar for avatar in self.avatars() if avatar["id"] == avatar_id), None)

    def _portrait_path(self, avatar):
        source = avatar.get("portrait_source", "")
        if source in PRESET_IDS:  # a custom avatar with a built-in portrait
            return WEB / "portraits" / f"{source}.jpg"
        return self.portraits / f"{avatar['id']}.jpg"

    def save_avatar(self, data, portrait_bytes=None):
        """Creates or updates a custom avatar (data: id or none, name, personality, look, voice, portrait_source: a built-in id or "upload")."""
        name = " ".join(str(data.get("name", "")).split())[:40]
        if not name:
            raise ValueError("An avatar needs a name.")
        voice = data.get("voice") if data.get("voice") in VOICES else DEFAULT_VOICE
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
            avatar = {"id": avatar_id, "name": name, "voice": voice, "portrait_source": source, "updated": time.time(),
                      "personality": str(data.get("personality", "")).strip()[:1500], "look": str(data.get("look", "")).strip()[:300]}
            config["custom"] = [avatar if item["id"] == avatar_id else item for item in config["custom"]] if existing else config["custom"] + [avatar]
            self._write(config)
        return self.avatar(avatar_id)

    def _store_portrait(self, avatar_id, data):
        import io
        from PIL import Image, ImageOps
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        if max(image.size) > 2048:
            image.thumbnail((2048, 2048))
        image.save(self.portraits / f"{avatar_id}.jpg", quality=92)

    def delete_avatar(self, avatar_id):
        with self._lock:
            config = self._read()
            config["custom"] = [avatar for avatar in config["custom"] if avatar["id"] != avatar_id]
            self._write(config)
        portrait = self.portraits / f"{avatar_id}.jpg"
        if portrait.is_file():
            portrait.unlink()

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
