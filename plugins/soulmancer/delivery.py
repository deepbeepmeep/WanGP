# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Convert one recording into editable, phrase-level ZONOS directions for Say Exactly."""
import math
import re
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from shared.deepy.audio_inspection import SPEECH_RATE
from .tts import active_db


def prepare_script(session, samples, check_cancelled):
    """Use a bounded, decoded recording. Whisper and the live models take separate GPU turns."""
    ears = session.service.ears
    with tempfile.TemporaryDirectory(prefix="soulmancer_delivery_") as folder:
        path = Path(folder) / "speech.wav"
        with wave.open(str(path), "wb") as target:
            target.setparams((1, 2, SPEECH_RATE, 0, "NONE", ""))
            target.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        check_cancelled()
        with session.gpu.holding("voice-script"), session.turn.hold():
            check_cancelled()
            temporary = ears.model is None
            try:
                ears.load()
                check_cancelled()
                result = ears.transcribe_words(path, check_cancelled)
            finally:
                if temporary:
                    ears.release()
    check_cancelled()
    return delivery_script(result, samples)


def _pitches(voice):
    """One F0 estimate per voiced 40 ms frame, in semitones. Reject weak or ambiguous periods."""
    size = SPEECH_RATE // 25
    frames = voice[:len(voice) // size * size].reshape(-1, size)
    if not len(frames):
        return np.empty(0)
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.square(frames).mean(axis=1)
    pitches = []
    for frame in frames[power > max(1e-8, power.max() * .004)]:
        # The first strong local peak avoids picking an octave below the actual note.
        corr = np.correlate(frame, frame, "full")[size - 1:]
        peaks = np.flatnonzero((corr[1:-1] > corr[:-2]) & (corr[1:-1] >= corr[2:])) + 1
        peaks = peaks[(peaks >= SPEECH_RATE / 450) & (peaks <= SPEECH_RATE / 70)]
        if len(peaks):
            strong = peaks[corr[peaks] >= max(.45 * corr[0], .88 * corr[peaks].max())]
            if len(strong):
                pitches.append(12 * math.log2(SPEECH_RATE / strong[0]))
    return np.asarray(pitches)


def _phrases(result, duration):
    """Group Whisper's words at pauses and sentence boundaries. Preserve the text when timing is missing."""
    words = []
    for segment in result["segments"]:
        items = segment.get("words")
        if not items or any(w.get("start") is None or w.get("end") is None for w in items):
            items = [dict(word=segment["text"], start=segment.get("start"), end=segment.get("end"))]
        for word in items:
            text = word["word"].strip()
            if not text:
                continue
            start = min(duration, max(0., word["start"] or 0.))
            end = min(duration, max(start, word["end"] if word["end"] is not None else duration))
            words.append((text, start, end))
    if not words and result["text"]:
        words.append((result["text"], 0., duration))

    group = []
    for word in words:
        if group and (word[1] - group[-1][2] >= .32 or re.search(r'[.!?…]["”)]?$', group[-1][0])
                      or (word[1] - group[0][1] > 2 and group[-1][0].endswith((",", ";", ":")))):
            yield group
            group = []
        group.append(word)
    if group:
        yield group


def _style(text, rate, level, pitch, spread):
    """Use changes inside this recording. Absolute pitch and microphone gain say little about emotion."""
    cues = []
    # A quiet, high phrase (or a loud, low one) is ambiguous. Preserve its dynamics
    # without inferring an emotion from the microphone's pitch estimate alone.
    conflicting = abs(level) >= 3 and abs(pitch) >= 2 and level * pitch < 0
    energetic = level >= 3 and (pitch >= 2 or spread >= 5)
    if not conflicting and (energetic or text.endswith("!") and spread >= 5 and level > -3):
        cues.append("excited 0.6")
    elif not conflicting and level <= -3 and (pitch < -1.5 or 0 < rate < 2):
        cues.append("calm 0.6")
    elif spread >= 5:
        cues.append("lively 0.55")
    elif not conflicting and abs(pitch) >= 2:
        cues.append("arousal=1" if pitch > 0 else "arousal=-1")
    if abs(level) >= 3:
        cues.append("projection=0.8" if level > 0 else "projection=-0.6")
    if rate and (rate > 3.2 or rate < 1.9):
        cues.append("pace=0.7" if rate > 3.2 else "pace=-0.7")
    return ", ".join(cues) or "neutral"


def _emphasis(words, samples):
    """Mark at most one clearly louder, sustained word in a phrase."""
    if len(words) < 3:
        return None
    levels = []
    for i, (word, start, end) in enumerate(words):
        if end - start < .12:
            continue
        level = active_db(samples[round(start * SPEECH_RATE):round(end * SPEECH_RATE)])
        if level is not None:
            levels.append((level, i))
    if len(levels) >= 3:
        levels.sort()
        peak, index = levels[-1]
        if peak - levels[-2][0] >= 4 and peak - levels[len(levels) // 2][0] >= 8:
            word, start, end = words[index]
            if end - start >= .22 and len(word.strip(".,!?")) > 2:
                return index
    return None


def delivery_script(result, samples):
    """Only steer delivery. ZONOS keeps the character's own voice and vocal range."""
    filtered = sosfilt(butter(2, 1200, fs=SPEECH_RATE, output="sos"), samples)
    phrases = []
    for words in _phrases(result, len(samples) / SPEECH_RATE):
        first, last = words[0][1], words[-1][2]
        bounds = slice(round(first * SPEECH_RATE), round(last * SPEECH_RATE))
        level = active_db(samples[bounds])
        pitches = _pitches(filtered[bounds])
        pitch = float(np.median(pitches)) if len(pitches) >= 4 else None
        spread = float(np.ptp(np.percentile(pitches, [15, 85]))) if len(pitches) >= 7 else 0
        phrases.append((words, first, last, level, pitch, spread))
    if not phrases:
        raise ValueError("No speech detected. Try a clearer recording or type the line.")

    middle_db = np.median([p[3] for p in phrases if p[3] is not None] or [0])
    middle_pitch = np.median([p[4] for p in phrases if p[4] is not None] or [0])
    parts, previous, end = [], None, None
    for words, first, last, level, pitch, spread in phrases:
        raw = " ".join(w[0] for w in words)
        # Whisper can emit stage directions. Do not interpret them as ZONOS commands.
        text = re.sub(r"\[[^\]]*\]", "", raw).replace("[", "").replace("]", "").strip()
        if not text:
            continue
        if end is not None and first - end >= .32:
            parts.append(f"[pause {first - end:.1f}s]")
        end = last
        count = len(text.split())
        rate = count / (last - first) if count >= 3 and last - first >= .55 else 0
        style = _style(text, rate, level - middle_db if level is not None else 0,
                       pitch - middle_pitch if pitch is not None else 0, spread)
        emphasis = _emphasis(words, samples) if text == raw else None
        for i, word in enumerate([text] if emphasis is None else [w[0] for w in words]):
            cue = style
            if i == emphasis:
                cue = "emphasis=0.8" if style == "neutral" else style + ", emphasis=0.8"
            if cue != previous:
                parts.append(f"[{cue}]")
                previous = cue
            parts.append(word)
    if not previous:
        raise ValueError("No spoken words detected. Try a clearer recording or type the line.")
    script = " ".join(parts)
    if len(script) > 4000:
        raise ValueError("The voice script exceeds 4,000 characters. Try a shorter recording.")
    return script
