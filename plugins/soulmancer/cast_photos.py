# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Named cast portraits, current appearances and short voice references in the conversation gallery."""
import io
import json
import os
import threading
import uuid
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .recorder import TAIL_SECONDS, recorded_audio, recorded_frame

VOICE_SECONDS = 5
MIN_VOICE_SECONDS = 2


def _voice_wav(samples, rate):
    """A contiguous, speech-rich excerpt. Preserve the source and never transmit more than five seconds."""
    import soundfile
    if len(samples) < MIN_VOICE_SECONDS * rate:
        return None
    width = rate // 10
    blocks = samples[:len(samples) // width * width].reshape(-1, width).astype(np.float32)
    power = np.mean(blocks * blocks, axis=1)
    active = power > max(1., power.max() * .001)
    if not active.any():
        return None
    start = 0
    if len(samples) > VOICE_SECONDS * rate:
        counts = np.cumsum(np.r_[0, active])
        start = int(np.argmax(counts[10 * VOICE_SECONDS:] - counts[:-10 * VOICE_SECONDS])) * width
    data = io.BytesIO()
    soundfile.write(data, samples[start:start + rate * VOICE_SECONDS], rate, format="WAV", subtype="PCM_16")
    return data.getvalue()


def _replace(path, data):
    # A gallery viewer or a vision tool can open the old picture while the new one arrives.
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class CastPhotos:
    def __init__(self, session):
        self.session = session
        self.lock = threading.Lock()
        self.originals = {}
        self.current = {}
        self.voices = {}
        self.initial = {}  # saved recording offsets for a rollback before this session's first line
        self.published = {}
        self.pending = {}

    def attachments(self, workspace_folder):
        """Stable paths in the cast workspace keep the gallery bounded through changes and job handoffs."""
        with self.lock:
            if not self.originals:
                # Deepy canonicalizes its workspace. WanGP's default settings folder
                # is relative, so use the same absolute paths for both reads and writes.
                workspace_folder = Path(workspace_folder).resolve()
                for avatar in self.session.avatars:
                    aid = avatar["id"]
                    folder = workspace_folder / "Cast portraits" / aid
                    folder.mkdir(parents=True, exist_ok=True)
                    original = folder / "Original portrait.jpg"
                    jpeg = Path(avatar["portrait"]).read_bytes()
                    _replace(original, jpeg)
                    self.originals[aid] = self._entry(original, avatar["name"], "original portrait")
                    # Different conversations share this workspace. A previous run's current
                    # picture must not describe a new stream starting from the portrait.
                    latest = folder / "Current appearance.jpg"
                    restored = self.restored_frame(aid)
                    if restored or latest.is_file():
                        _replace(latest, restored or jpeg)
                        self.current[aid] = self._entry(latest, avatar["name"], "current appearance")
                    if avatar.get("voice") == "sample" and avatar.get("voice_sample"):
                        self._add_voice(avatar)
                    elif avatar.get("voice") and avatar["voice"] != "sample":
                        # Only use a retained recording from this conversation and the selected preset.
                        for clip in self.session.clips:
                            if clip["avatar"] == aid and clip.get("voice_preset") == avatar["voice"]:
                                self._add_voice(avatar, clip)
                                if aid in self.voices:
                                    break
            return [*self.originals.values(), *self.current.values(), *self.voices.values()]

    def is_original(self, path):
        """Identify a cast reference by its registered path, independent of gallery labels."""
        with self.lock:
            return any(Path(entry["path"]) == Path(path) for entry in self.originals.values())

    def _add_voice(self, avatar, clip=None, *, publish=False):
        """Use the selected source sample. A preset has no recording until it speaks."""
        import soundfile
        aid = avatar["id"]
        try:
            if clip is None:
                samples, rate = soundfile.read(avatar["voice_sample"], dtype="int16")
            else:
                if clip.get("interrupted") or clip["to"] - clip["from"] < MIN_VOICE_SECONDS + TAIL_SECONDS:
                    return
                folder = self.session.session_dir / "recordings" / clip["run"]
                rate = json.loads((folder / "meta.json").read_text(encoding="utf-8"))["rate"]
                end = min(clip["to"] - TAIL_SECONDS, clip["from"] + VOICE_SECONDS + 2)
                samples = recorded_audio(folder, clip["from"], end, rate)
            data = _voice_wav(samples, rate)
            if data is None:
                return
            path = Path(self.originals[aid]["path"]).with_name("Voice sample.wav")
            _replace(path, data)
            voice = self._entry(path, avatar["name"], "voice sample")
            if publish:
                job = self.session.job
                if job is None or not job.update_reference(path, voice["reference_title"]):
                    return
            self.voices[aid] = voice
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            tqdm.write(f"[Soulmancer] Could not add {avatar['name']}'s voice sample: {error}")

    def restored_frame(self, aid, *, full_body=None):
        # Match text-directed looks as well as clothing and scenery supplied as images.
        look = self.session.looks.get(aid, {})
        images = look.get("images", [])
        if not all(Path(image[0]).is_file() for image in images):
            return
        try:
            saved = json.loads((self.session.session_dir / f"appearance-{aid}.json").read_text(encoding="utf-8"))
            if (saved.get("rewind") or any(look.values())) and saved["images"] == images and all(saved.get(key) == look.get(key) for key in ("outfit", "background", "props")):
                clip = next((clip for clip in self.session.clips if clip["id"] == saved["line"] and clip["avatar"] == aid), None)
                # A photo for Deepy can use either view. A rewind seed must match the new shot.
                if clip and (full_body is None or clip.get("full_body", False) == full_body):
                    jpeg = recorded_frame(self.session.session_dir / "recordings" / clip["run"], saved["time"])
                    if jpeg:
                        self.initial[aid] = (clip["run"], saved)
                    return jpeg
        except (OSError, KeyError, TypeError, ValueError):
            return

    @staticmethod
    def _entry(path, name, role):
        return {"path": str(path), "reference_title": f"{name} - {role}"}

    def _publish(self, aid, name, jpeg, saved):
        path = Path(self.originals[aid]["path"]).with_name("Current appearance.jpg")
        _replace(path, jpeg)
        photo = self.current[aid] = self._entry(path, name, "current appearance")
        metadata = self.session.session_dir / f"appearance-{aid}.json"
        if saved:
            _replace(metadata, json.dumps(saved).encode())
        else:
            metadata.unlink(missing_ok=True)
        self.pending.pop(aid, None)
        job = self.session.job
        if job is not None:
            record = job.update_reference(path, photo["reference_title"])
            if record:
                self.pending[aid] = f'{record["title"]} ({record["media_id"]})'

    def reset(self, aid):
        """The first line for this speaker never played. Restore the session's starting photo in place."""
        with self.lock:
            if aid not in self.current or self.session.stopping.is_set():
                return
            name = next(a["name"] for a in self.session.avatars if a["id"] == aid)
            try:
                run, saved = self.initial.get(aid, (None, None))
                jpeg = recorded_frame(self.session.session_dir / "recordings" / run, saved["time"]) if saved else None
                if not jpeg:
                    jpeg, saved = Path(self.originals[aid]["path"]).read_bytes(), None
                self.published.pop(aid, None)
                self._publish(aid, name, jpeg, saved)
            except (OSError, ValueError, RuntimeError) as error:
                tqdm.write(f"[Soulmancer] Could not restore {name}'s gallery picture: {error}")

    def update(self, line, stamp):
        """Playback serializes changes. A rollback can deliberately select an earlier timestamp."""
        entry = line["entry"]
        aid = entry["avatar"]
        key = entry["id"], stamp
        with self.lock:
            if aid not in self.originals or self.session.stopping.is_set():
                return False
            if aid not in self.voices:
                avatar = next(a for a in self.session.avatars if a["id"] == aid)
                if avatar.get("voice"):
                    clip = next((c for c in reversed(self.session.clips) if c["id"] == entry["id"]), None)
                    if clip:
                        self._add_voice(avatar, clip, publish=True)
            if key == self.published.get(aid) or not self.session.video:  # (voice only: the portrait is all there is to see)
                return True
            try:
                jpeg = recorded_frame(self.session.session_dir / "recordings" / line["run"], stamp)
                if not jpeg:
                    return False
                # A temporary prop must not be revived after the conversation resumes.
                look = line["look"] or {}
                saved = None
                if any(look.values()) and all(use in ("garment", "background", "kept_prop") for _, _, use in line["references"]):
                    saved = {"line": entry["id"], "time": stamp, "images": look.get("images", [])}
                    saved.update({key: look[key] for key in ("outfit", "background", "props") if look.get(key)})
                self.published.pop(aid, None)
                self._publish(aid, entry["name"], jpeg, saved)
                self.published[aid] = key
                return True
            except (OSError, ValueError, RuntimeError) as error:
                tqdm.write(f"[Soulmancer] Could not update {entry['name']}'s gallery picture: {error}")
                return False

    def references(self, avatars, voices_only=False):
        """Return ordered pictures and named voice samples, including gaps in voice availability."""
        with self.lock:
            gallery = self.session.plugin.deepy.gallery(self.session.workspace)
            ids = {Path(item["path"]).absolute(): item["id"] for item in gallery}
            titles, refs, voices, missing = [], [], {}, []
            for avatar in avatars:
                aid, name = avatar["id"], avatar["name"]
                if not voices_only:
                    photo = self.current.get(aid) or self.originals.get(aid)
                    media_id = ids.get(Path(photo["path"])) if photo else None
                    if not media_id:
                        return {"status": "error", "error": f"No gallery photo found for {name}. Stop and tell the user. Do not substitute an original portrait or text."}
                    titles.append(photo["reference_title"])
                    refs.append(media_id)
                voice = self.voices.get(aid)
                audio_id = ids.get(Path(voice["path"])) if voice else None
                if audio_id:
                    voices[name] = audio_id
                else:
                    missing.append(name)
            result = {"status": "done", "voice_refs": voices}
            if missing:
                result["missing_voices"] = missing
            if voices_only:
                return {**result, "note": "For speech use gen_speech_from_sample with the speaker's voice_refs ID in audio_guide. Never substitute someone else's voice."}
            result.update(in_order=titles, image_refs=refs)
            note = ('Pass image_refs in this order. If no model or template was requested, read the configured default with '
                    'wangp_templates(task="gen_video_with_refs", template="default") for a video or task="edit_image" for a still '
                    'if not already read. When using a template, pass its key in wangp_generate and omit model_type. '
                    'Use only inputs supported by the selected model. For video script exact dialogue or explicitly direct silence.')
            if voices:
                note += (" For dialogue, use the matching voice_refs by name when supported. Follow the selected model's "
                         "prompt and input guidance. For silent scenes omit voice samples.")
            return {**result, "note": note}

    def take_note(self, *, preview=False):
        with self.lock:
            if not self.pending:
                return ""
            note = " Updated gallery photos from the current scene: " + ", ".join(self.pending.values()) + "."
            if not preview:
                self.pending.clear()
            return note
