# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The spoken lines of an avatar run kept for replay: the stream's frames (its JPEGs as published, with their times) and the speech the page
plays, while a line is spoken. A line becomes a clip (the conversation's clips.jsonl) that clip_video turns into an MP4 when asked. The
frames of the LISTEN_SECONDS after a line are kept too: the avatar listening, which the conversation's exported video loops back and forth
while the user speaks (export.py), as the page does live; and the frames of the run's warmup (keep: its listening before its first line,
which the page replays for a character without a listening loop of its own: in a group, a character rests as soon as another speaks)."""
import json
import os
import subprocess
import tempfile
import threading
import wave

import numpy as np

TAIL_SECONDS = 0.5  # kept after a line's last speech: its lips close
LISTEN_SECONDS = 2.0  # frames recorded after a line's clip (its tail, the avatar listening)


class Recorder:
    def __init__(self, folder, stream, rate, keep=None):
        self.folder, self.rate = folder, rate
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "meta.json").write_text(json.dumps({"fps": stream.fps, "rate": rate}), encoding="utf-8")
        self.windows, self.lock = [], threading.Lock()  # a line: [first speech time, end of its speech so far, still open]
        self.keep = keep or (0.0, 0.0)  # (start, end) stream times always recorded
        self._audio, self._audio_index = open(folder / "audio.bin", "ab"), open(folder / "audio.idx", "a", encoding="utf-8")
        threading.Thread(target=self._record, args=(stream,), name="Avatar recorder", daemon=True).start()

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

    def _wanted(self, t):
        if self.keep[0] <= t < self.keep[1]:
            return True
        with self.lock:
            return any(start <= t < end + (1.0 if open_ else LISTEN_SECONDS) for start, end, open_ in self.windows[-3:])

    def _record(self, stream):
        with open(self.folder / "frames.bin", "ab") as frames, open(self.folder / "frames.idx", "a", encoding="utf-8") as index:
            for t, jpeg, _, _ in stream.frames(start=0):
                if self._wanted(t):
                    offset = frames.tell()
                    frames.write(jpeg)
                    frames.flush()
                    index.write(f"{t:.4f} {offset} {len(jpeg)}\n")
                    index.flush()
        with self.lock:
            self._audio.close()
            self._audio_index.close()


def _entries(path, start, end):
    if not path.is_file():
        return []
    entries = [(float(t), int(offset), int(size)) for t, offset, size in (line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.count(" ") == 2)]
    return sorted(entry for entry in entries if start <= entry[0] < end)


def clip_video(folder, start, end, target):
    """The MP4 of a run's frames and speech between stream times start and end (H.264 + AAC)."""
    from shared.utils.video_decode import resolve_media_binary
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    frames = _entries(folder / "frames.idx", start, end)
    if not frames:
        raise ValueError("Nothing was recorded for this line.")
    rate, first = meta["rate"], frames[0][0]
    audio = np.zeros(int((end - first) * rate), np.int16)
    with open(folder / "audio.bin", "rb") as source:
        for t, offset, size in _entries(folder / "audio.idx", first, end):
            source.seek(offset)
            samples = np.frombuffer(source.read(size), np.int16)
            position = int(round((t - first) * rate))
            samples = samples[:max(0, len(audio) - position)]
            audio[position:position + len(samples)] = samples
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
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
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
