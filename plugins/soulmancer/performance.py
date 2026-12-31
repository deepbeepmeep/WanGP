# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Explicit performances. Only a requested voice script uses speech recognition."""
import re
import threading
import time
from concurrent.futures import Future

import numpy as np
from tqdm import tqdm

from .tts import AVATAR_RATE, voice_cues

from shared import media_process


def read_audio(source, rate=AVATAR_RATE):
    from shared.utils.video_decode import resolve_media_binary
    # Bound decoded recordings as well as uploads. Lip sync uses the 48 kHz session clock.
    result = media_process.run([resolve_media_binary("ffmpeg"), "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
                                "-i", "pipe:0", "-vn", "-t", "60.1", "-ac", "1", "-ar", str(rate),
                                "-f", "f32le", "pipe:1"], stdin=source, capture_output=True, timeout=60)
    if result.returncode:
        raise ValueError("Could not read the audio recording.")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if not rate // 4 <= len(samples) <= 60 * rate:
        raise ValueError("Use a recording between a quarter second and one minute.")
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) < .0001:
        raise ValueError("The recording contains no usable audio.")
    return samples


def script_lines(avatars, speaker, text, action, script=False, recorded=False):
    from .engine import EMOJI
    if len(text) > 4000 or len(action) > 500:
        raise ValueError("Use up to 4,000 characters for speech and 500 for the direction.")
    selected = next((a for a in avatars if a["id"] == speaker), None)
    if not selected:
        raise ValueError("Choose a speaker from this cast.")
    if not script and sum(a["name"].lower() == selected["name"].lower() for a in avatars) > 1:
        raise ValueError("Give each speaker a different name.")
    if recorded and script:
        raise ValueError("A recording belongs to one speaker.")
    rows = [s.strip() for s in text.splitlines() if s.strip()] if script else [text.strip()]
    if not 1 <= len(rows) <= 32:
        raise ValueError("Use one to 32 lines in a script.")
    lines = []
    for i, row in enumerate(rows, 1):
        avatar = selected
        if script:
            name, colon, row = row.partition(":")
            match = re.fullmatch(r"(.+?)\s*(\[[^]]+\])?", name.strip())
            matches = [a for a in avatars if match and a["name"].casefold() == match[1].strip().casefold()]
            if not colon or len(matches) != 1:
                raise ValueError(f"Line {i} needs one unambiguous cast name followed by a colon.")
            avatar = matches[0]
            row = ((match[2] or "") + " " + row.lstrip()).strip()
        if not recorded and not voice_cues(EMOJI.sub("", row))[1]:
            raise ValueError(f"Line {i} has no spoken words.")
        lines.append(dict(speaker=avatar["name"], speech=row, action=action.strip(), recorded=recorded))
    return lines


class StageTake:
    """Validated before interrupting playback. A script stays one batch on the session thread."""
    def __init__(self, session, speaker, text, action, script, source):
        self.rows = script_lines(session.avatars, speaker, text, action, script, source is not None)
        self.samples = read_audio(source) if source is not None else None
        self.speaker = session.by_name[self.rows[0]["speaker"].lower()]["id"]


class VoiceScript:
    """Whisper runs on the session thread and returns a draft to the requesting editor only."""
    def __init__(self, source):
        from shared.deepy.audio_inspection import SPEECH_RATE
        self.samples = read_audio(source, SPEECH_RATE)
        self.result = Future()
        self.cancelled = threading.Event()

    def run(self, session):
        def check_cancelled():
            if self.cancelled.is_set() or session.stopping.is_set() or session.paused:
                raise ValueError("Voice analysis stopped.")

        try:
            from .delivery import prepare_script
            check_cancelled()
            session.status("hearing", "Preparing Voice Script")
            text = prepare_script(session, self.samples, check_cancelled)
            check_cancelled()
        except Exception as error:
            self.result.set_exception(error)
        else:
            self.result.set_result(text)


class Performance:
    """One take at a time on the session thread. Stop and shutdown use the normal inbox."""
    def __init__(self):
        self.busy = threading.Lock()

    def _reserve(self, session):
        if not session.ready or session.stopping.is_set() or session.paused:
            raise ValueError("Wait for the session to be ready and resumed.")
        if not self.busy.acquire(blocking=False):
            raise ValueError("Wait for the current performance to finish.")

    def analyze(self, session, source):
        self._reserve(session)
        try:
            request = VoiceScript(source)
            if session.stopping.is_set():
                raise ValueError("The session ended.")
            session.inbox.put(request)
            return request
        except Exception:
            self.busy.release()
            raise

    def submit(self, session, speaker, text, action, script, path, started):
        self._reserve(session)
        try:
            lines = script_lines(session.avatars, speaker, text, action, script, path is not None)
            samples = read_audio(path) if path is not None else None
            if session.stopping.is_set():
                raise ValueError("The session ended.")
            session.inbox.put((lines, samples, started, time.perf_counter()))
        except Exception:
            self.busy.release()
            raise

    def run(self, session):
        session.status("loading", "Preparing the Cast")
        with session._warming:
            session._warm_cast()
        while not session.stopping.is_set():
            if not session.paused:
                session.status("listening")
            request = session.inbox.get()
            if request is None:
                break
            if isinstance(request, VoiceScript):
                try:
                    request.run(session)
                finally:
                    self.busy.release()
                    del request
                continue
            lines, samples, started, now = request
            del request
            try:
                session.marks = dict(input=now, heard=now, said=now, client_started=started)
                session._speak_lines(lines, recording=samples)
            except Exception as error:
                tqdm.write(f"[Soulmancer] Performance failed: {error}")
                session.service.publish({"type": "error", "text": str(error)})
            finally:
                del samples
                self.busy.release()
