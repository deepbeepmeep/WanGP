# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The words of a message while the user says it."""
import threading
import time
import traceback

import numpy as np
from tqdm import tqdm

STEP = 0.4  # seconds of new sound between two readings,
GPU_SHARE = 0.2  # target share of the time for repeated readings of a long message or on a slow GPU
LONGEST = 180  # seconds: the words of a longer message stop there, and it is read from its recording


class LiveWords:
    """The page sends its microphone's sound from the moment a voice is found. Each reading takes the message from its start (0.07 s for a
    sentence), so its words are as accurate as those of a finished recording, only the last ones may still change. At a pause the page says
    where the message would end: it is read at once up to there, and its text is ready if the user has nothing to add. show(text) after
    each reading, on this object's thread."""

    def __init__(self, session, rate, show):
        self.session, self.ears, self.rate, self.show = session, session.service.ears, rate, show
        self.sound, self.changed = bytearray(), threading.Condition()
        self.end = None  # the samples of a message that may be over, to read next
        self.preview = self.candidate = None
        self.confirmed = None
        self.draft_timings = []
        self.finishing = False
        self.read, self.samples = 0, None  # length of the last reading and its mono 16 kHz sound
        self.words_at, self.text = 0, ""  # last nonempty reading of this message
        self.no_voice = False
        self.due, self.closed = 0.0, False
        threading.Thread(target=self._run, name="Soulmancer live words", daemon=True).start()

    @property
    def count(self):
        return len(self.sound) // 2

    def add(self, data):
        """More of the message: mono 16-bit samples at `rate`."""
        with self.changed:
            self.sound += data
            if self.preview is not None and self.count > self.preview[0]:
                self.resume()
            self.changed.notify_all()
        if self.count > LONGEST * self.rate:
            self.close()

    def pause(self, samples, preview=None, remaining_ms=0):
        """The message may be over after that many samples."""
        with self.changed:
            self.resume()
            if preview in ("", "adaptive") and samples == self.count:
                self.preview = samples, preview, time.monotonic() + min(1000, max(0, int(remaining_ms))) / 1000
            self.end = samples
            self.changed.notify_all()

    def resume(self):
        with self.changed:
            self.preview = None
            if self.candidate is not None:
                self.candidate.cancel()
                self.candidate = None

    def confirm(self, samples):
        with self.changed:
            if self.candidate is not None and self.preview[0] == samples == self.words_at:
                self.candidate.confirmed = True
                self.confirmed = self.candidate
                self.candidate = None

    def finish(self, samples):
        """The message ends after that many samples: (its text, "" without a voice; its mono 16 kHz sound), None when it was not all read here."""
        from shared.deepy.audio_inspection import SPEECH_FRAME, SPEECH_RATE, has_voice
        with self.changed:
            self.finishing = True
            if self.preview is not None and samples != self.preview[0]:
                self.resume()
            if not self.changed.wait_for(lambda: self.closed or self.count >= samples, 2):
                self.closed = True
            if self.read != samples:
                self.end = samples
                self.changed.notify_all()
                self.changed.wait_for(lambda: self.closed or self.read == samples)
            self.closed = True
            self.changed.notify_all()
            if not samples or self.read != samples:
                return None
            sound = self.samples.float().cpu().numpy()
            if not self.text:
                return "", sound
            if not has_voice(sound):
                self.no_voice = True  # don't offer a guessed word from a recording without speech
                return "", sound
            if self.words_at != samples:
                # The last reading can go blank just from adding the pause.
                # Never submit an old preview in place of further speech.
                if not 0 < samples - self.words_at <= STEP * self.rate:
                    return "", sound
                end = self.words_at * SPEECH_RATE // self.rate
                tail = sound[end:]
                # Even a single syllable can be shorter than has_voice's minimum.
                frames = np.pad(tail, (0, -len(tail) % SPEECH_FRAME)).reshape(-1, SPEECH_FRAME)
                if np.any(np.mean(frames ** 2, axis=1) > .006 ** 2) or has_voice(tail) or not has_voice(sound[:end]):
                    return "", sound
            return self.text, sound

    def close(self):
        with self.changed:
            if not self.finishing:
                self.resume()
            self.closed = True
            self.changed.notify_all()

    def _at_pause(self):
        return self.end is not None and self.end <= self.count

    def _wait_for_sound(self):
        with self.changed:
            while not self.closed:
                wait = self.due - time.perf_counter()
                if self._at_pause() or (wait <= 0 and self.count - self.read >= STEP * self.rate):
                    return True
                self.changed.wait(wait if wait > 0 else None)
            return False

    def _run(self):
        visiting = self.ears.stays is None  # (with the live video its VRAM is the avatar's between two messages)
        try:
            with self.ears.utterance():
                self._listen(visiting)
        except Exception:  # (the message is then read from its recording)
            tqdm.write("[Soulmancer] The words of a message could not be read while it was said:\n" + traceback.format_exc())
        finally:
            self.close()
            if visiting:
                self.ears.rest()

    def _listen(self, visiting):
        while self._wait_for_sound():
            with self.session.ears_turn():
                # More speech or the end of the message can arrive during a video step.
                with self.changed:
                    if self.closed:
                        return
                    count = self.end if self._at_pause() else self.count
                    sound = np.frombuffer(self.sound[:2 * count], dtype="<i2")
                began = time.perf_counter()
                if visiting:
                    self.ears.stay()
                text, samples = self.ears.read(sound, self.rate)
                spent = time.perf_counter() - began
            with self.changed:
                # The first read can include reloading the transcriber while Deepy
                # also loads. Allow the next step on time even if that took seconds.
                self.due = began + spent / GPU_SHARE
                if not self.read:
                    self.due = min(self.due, began + STEP)
                self.read, self.samples = count, samples
                if text:
                    self.words_at, self.text = count, text
                if self.end == count:
                    self.end = None
                preview = self.preview
                self.changed.notify_all()
            if text:
                self.show(text)
                if preview is not None and count == preview[0] and not self.finishing:
                    candidate = self.session.preview_voice(text, samples, preview[1], preview[2])
                    with self.changed:
                        if self.preview is preview and not self.closed:
                            self.candidate = candidate
                            if candidate is not None:
                                self.draft_timings.append(candidate.timing)
                        elif candidate is not None:
                            candidate.cancel()
