# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The spoken lines of an avatar run kept for replay: the stream's frames (its JPEGs as published, with their times) and the speech the page
plays, while a line is spoken. A line becomes a clip (the conversation's clips.jsonl) that clip_video turns into an MP4 when asked. The
frames of the LISTEN_SECONDS after a line are kept too: the avatar listening, which the conversation's exported video loops back and forth
while the user speaks (export.py), as the page does live; and the frames of the run's warmup (keep: its listening before its first line,
which the page replays for a character without a listening loop of its own: in a group, a character rests as soon as another speaks)."""
import json
import math
import os
import subprocess
import tempfile
import threading
import wave

import numpy as np

from shared import media_process

TAIL_SECONDS = 0.5  # kept after a line's last speech: its lips close
LISTEN_SECONDS = 2.0  # frames recorded after a line's clip (its tail, the avatar listening)


class Recorder:
    def __init__(self, folder, stream, rate, keep=None, *, seed=None):
        self.folder, self.rate = folder, rate
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "meta.json").write_text(json.dumps({"fps": stream.fps, "rate": rate, "seed": seed}), encoding="utf-8")
        self.fps = stream.fps
        self._written = -1.
        self._pending = []
        self.listen_window = (0., 0.)
        self.windows, self.lock = [], threading.Lock()  # a line: [first speech time, end of its speech so far, still open]
        self.keep = keep or (0.0, 0.0)  # (start, end) stream times always recorded
        self._audio, self._audio_index = open(folder / "audio.bin", "ab"), open(folder / "audio.idx", "a", encoding="utf-8")
        threading.Thread(target=self._record, args=(stream,), name="Soulmancer recorder", daemon=True).start()

    def speech(self, t, seconds, pcm):
        """Speech read at stream time t (int16 mono at rate): it opens a line's window, or extends the open one."""
        with self.lock:
            if self._audio.closed:  # the stream ended
                return
            if self.windows and self.windows[-1][2]:
                self.windows[-1][1] = t + seconds
            else:
                self.windows.append([t, t + seconds, True])
            offset = self._audio.tell()
            self._audio.write(pcm)
            self._audio.flush()
            self._audio_index.write(f"{t:.4f} {offset} {len(pcm)}\n")
            self._audio_index.flush()

    def speaking(self):
        """A line's window is open: its speech was read."""
        with self.lock:
            return bool(self.windows) and self.windows[-1][2]

    def close_line(self):
        """The line ended: (from, to) of its clip, None when it held no speech."""
        with self.lock:
            if not self.windows or not self.windows[-1][2]:
                return None
            window = self.windows[-1]
            window[1], window[2] = window[1] + TAIL_SECONDS, False
            return window[0], window[1]

    def listening(self, start, until):
        """Keep the actual idle video even when the line closes after the recorder has drained it."""
        with self.lock:
            self.listen_window = (start, until)

    def _wanted(self, t):
        if self.keep[0] <= t < self.keep[1]:
            return True
        with self.lock:
            return self.listen_window[0] <= t < self.listen_window[1] or any(
                start <= t < end + (1.0 if open_ else LISTEN_SECONDS) for start, end, open_ in self.windows[-3:])

    def after_clip(self, end, callback):
        """The clip ends just before end. Upscaling and JPEG encoding can still be finishing on other threads."""
        stamp = (math.ceil(end * self.fps - 1e-6) - 1) / self.fps
        with self.lock:
            if self._written + .0001 < stamp and not self._audio.closed:
                self._pending.append((stamp, callback))
                return
        callback(stamp)

    def _record(self, stream):
        still = offset = last = None
        with open(self.folder / "frames.bin", "ab") as frames, open(self.folder / "frames.idx", "a", encoding="utf-8") as index:
            for t, jpeg, _, _ in stream.frames(start=0):
                # A voice-only stream sends one picture for many times: it is written once and the times between two of them are indexed,
                # the clips and the exports read a picture per frame.
                if jpeg is not still:
                    still, offset, last = jpeg, None, t - 1 / self.fps
                times = [n / self.fps for n in range(round(last * self.fps) + 1, round(t * self.fps))] + [t]
                last = t
                if times := [time for time in times if self._wanted(time)]:
                    if offset is None:
                        offset = frames.tell()
                        frames.write(jpeg)
                        frames.flush()
                    index.writelines(f"{time:.4f} {offset} {len(jpeg)}\n" for time in times)
                    index.flush()
                    t = times[-1]
                    with self.lock:
                        self._written = t
                        if not self._pending or self._pending[0][0] > t + .0001:
                            continue
                        ready = []
                        while self._pending and self._pending[0][0] <= t + .0001:
                            ready.append(self._pending.pop(0))
                    # Never take a playback or gallery lock under the recorder lock.
                    for stamp, callback in ready:
                        callback(stamp)
        with self.lock:
            self._audio.close()
            self._audio_index.close()
            pending, self._pending = self._pending, []
        for stamp, callback in pending:
            callback(stamp)


def _entries(path, start, end):
    if not path.is_file():
        return []
    entries = [(float(t), int(offset), int(size)) for t, offset, size in (line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.count(" ") == 2)]
    return sorted(entry for entry in entries if start <= entry[0] < end)


def recorded_frame(folder, time):
    """The recorder and browser see the same JPEGs, indexed by stream time. Never use a later frame."""
    rows = _entries(folder / "frames.idx", max(0, time - .5), time + .0001)
    if not rows:
        return None
    _, offset, size = rows[-1]
    with open(folder / "frames.bin", "rb") as source:
        source.seek(offset)
        return source.read(size)


def clip_wav(folder, clip):
    """Return only the recorded speech, respecting the playback cut and omitting the listening tail."""
    import io
    import wave
    from .tts import AVATAR_RATE
    end = clip["to"] if clip.get("interrupted") else clip["to"] - TAIL_SECONDS
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setparams((1, 2, AVATAR_RATE, 0, "NONE", ""))
        target.writeframes(recorded_audio(folder, clip["from"], end, AVATAR_RATE).tobytes())
    return out.getvalue()


def recorded_audio(folder, first, end, rate):
    """Mono int16 from the same clock as the recorded pictures. The index stores four decimals."""
    first = round(first, 4)
    audio = np.zeros(max(0, round((end - first) * rate)), np.int16)
    with open(folder / "audio.bin", "rb") as source:
        for t, offset, size in _entries(folder / "audio.idx", first, end):
            source.seek(offset)
            samples = np.frombuffer(source.read(size), np.int16)
            position = int(round((t - first) * rate))
            samples = samples[:max(0, len(audio) - position)]
            audio[position:position + len(samples)] = samples
    return audio


def clip_video(folder, start, end, target, last_frame=None):
    """The MP4 of a run's frames and speech between stream times start and end (H.264 + AAC)."""
    from shared.utils.video_decode import resolve_media_binary
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    # The index has four decimal places. A cut can fall between a picture and its audio.
    frames = _entries(folder / "frames.idx", start - .0001, end if last_frame is None else last_frame + .0001)
    if not frames:
        raise ValueError("Nothing was recorded for this line.")
    rate, first = meta["rate"], frames[0][0]
    if last_frame is not None:
        frames.extend([frames[-1]] * max(0, round((end - first) * meta["fps"]) - len(frames)))
    audio = recorded_audio(folder, first, end, rate)
    if last_frame is not None:
        # The display clock may be slightly ahead of the audio output. Preserve that picture
        # through the cut without ever reading audio from the unheard remainder.
        extra = round(len(frames) * rate / meta["fps"]) - len(audio)
        if extra > 0:
            audio = np.pad(audio, (0, extra))
    handle, sound = tempfile.mkstemp(suffix=".wav")
    os.close(handle)
    try:
        with wave.open(sound, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(rate)
            writer.writeframes(audio.tobytes())
        partial = f"{target}.part.mp4"
        command = [resolve_media_binary("ffmpeg"), "-y", "-loglevel", "error", "-f", "mjpeg", "-framerate", f"{meta['fps']:g}", "-i", "-", "-i", sound,
                   "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", partial]
        process = media_process.popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        with open(folder / "frames.bin", "rb") as source:
            for _, offset, size in frames:
                source.seek(offset)
                process.stdin.write(source.read(size))
        _, error = process.communicate()
        if process.returncode:
            raise RuntimeError(f"The replay could not be made: {error.decode(errors='replace').strip()[:300]}")
        os.replace(partial, target)
    finally:
        os.remove(sound)
    return target
