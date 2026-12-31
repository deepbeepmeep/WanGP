# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A conversation as a video (Export): the cast on the left (every character, the one speaking ringed in a group), the chat on the right, its
messages written as they are said. The characters' lines are their recordings (recorder.py), the gaps between turns cut. A character not
speaking listens: the tail of its last line (the frames recorded after it) going back and forth, as the page loops it live. The user's
requests play as they spoke them; typed ones are voiced (voice_lines: their voice from the conversation's recordings, else About You's)."""
import bisect
from collections import deque
import io
import zipfile
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from .presets import UNHEARD
from .recorder import LISTEN_SECONDS, TAIL_SECONDS

from shared import media_process

HEIGHT, WIDTH, CHAT_MIN, CHAT_GROUP = 1080, 1920, 760, 700  # the video; the chat's width: at least CHAT_MIN beside one character, CHAT_GROUP beside a group
MARGIN, SPACING, RADIUS, RING = 28, 18, 20, 4  # a group's tiles: around and between them, their corners, the speaker's ring
RATE = 48000
GAP, LEAD, END = 0.35, 0.5, 1.2  # seconds of listening between turns, before the first and after the last
FADE = 6  # frames over which a tile cross-fades when its picture's source changes
TAIL_AFTER = 0.25  # a line's tail starts this long after its last speech (its lips closed)
MIN_TAIL = 6  # frames: a shorter tail is not looped (the last longer one is)
READ_CHARS_PER_SECOND = 18  # a line without a recording stays on screen for its reading time
COLORS = {"bg": (10, 11, 16), "panel": (17, 20, 27), "line": (36, 40, 50), "text": (236, 238, 243), "muted": (125, 132, 150), "ring": (255, 61, 129),
          "bubble": (28, 33, 44), "bubble_line": (44, 49, 60), "user_line": (110, 40, 72), "user": ((44, 33, 34), (43, 27, 40), (35, 31, 54))}
BGR = lambda color: color[::-1]


def _font(size, bold=False):
    from PIL import ImageFont
    names = ("seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def _wrap(text, font, width):
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if font.getlength(candidate) <= width or not line:
            line = candidate
            while font.getlength(line) > width and len(line) > 1:  # a word longer than a line: cut
                cut = max(1, int(len(line) * width / font.getlength(line)))
                lines.append(line[:cut])
                line = line[cut:]
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


class Chat:
    """The chat panel: a header, then the messages from the bottom up, as the app's conversation panel shows them."""

    def __init__(self, width, height, title, portraits):
        from PIL import Image, ImageDraw
        self.width, self.height, self.title, self.portraits = width, height, title, portraits
        unit = height / 1080
        self.font, self.small, self.head = _font(round(29 * unit)), _font(round(22 * unit), True), _font(round(30 * unit), True)
        self.pad, self.gap, self.face, self.radius = round(36 * unit), round(22 * unit), round(52 * unit), round(22 * unit)
        self.inner_x, self.inner_y, self.line_height = round(20 * unit), round(14 * unit), round(29 * unit * 1.42)
        self.header = round(86 * unit)
        self.max_bubble = int((width - 2 * self.pad - self.face - self.gap) * 0.86)
        self.Image, self.ImageDraw = Image, ImageDraw
        self.masks, self.cache = {}, {}  # (a message drawn once: (entry id, words shown) -> image)

    def _gradient(self, width, height):
        colors = np.array(COLORS["user"], np.float32)
        x = np.linspace(0, 1, max(width, 2), dtype=np.float32)
        row = np.stack([np.interp(x, [0, 0.45, 1], colors[:, channel]) for channel in range(3)], -1)
        return self.Image.fromarray(np.repeat(row[None], height, 0).astype(np.uint8))

    def _circle(self, size):
        if size not in self.masks:
            mask = self.Image.new("L", (size * 4, size * 4), 0)
            self.ImageDraw.Draw(mask).ellipse((0, 0, size * 4 - 1, size * 4 - 1), fill=255)
            self.masks[size] = mask.resize((size, size), self.Image.LANCZOS)
        return self.masks[size]

    def _thumbnails(self, items):
        """Draw once per delivery, at its place in the chat. A missing file still gets a labelled card."""
        from shared.deepy.thumbnails import thumbnail
        from shared.utils.app_outputs import preview_path
        gap = self.gap // 2
        w = min(self.face * 6, (self.max_bubble - 2 * self.inner_x - (len(items) - 1) * gap) // len(items))
        h = w * 3 // 4
        strip = self.Image.new("RGB", (len(items) * (w + gap) - gap, h), COLORS["bubble"])
        draw = self.ImageDraw.Draw(strip)
        for i, item in enumerate(items):
            x = i * (w + gap)
            kind, path = item["kind"], item.get("path")
            draw.rectangle((x, 0, x + w - 1, h - 1), fill=COLORS["bg"])
            data = None
            if path and Path(path).is_file() and kind in ("image", "video", "app"):
                try:
                    poster = Path(preview_path(path)) if kind == "app" else None
                    data = thumbnail(poster if poster and poster.is_file() else path)
                    if data:
                        with self.Image.open(io.BytesIO(data)) as picture:
                            picture.thumbnail((w, h), self.Image.LANCZOS)
                            strip.paste(picture, (x + (w - picture.width) // 2, (h - picture.height) // 2))
                except (OSError, ValueError, RuntimeError, KeyError, zipfile.BadZipFile):
                    data = None
            if not data:
                label = _wrap(Path(item["name"]).stem, self.small, w - gap)[:2]
                for n, text in enumerate(label):
                    draw.text((x + w // 2, h // 3 + n * self.small.size), text, font=self.small, fill=COLORS["text"], anchor="mm")
            if kind in ("video", "app") and data:
                cx, cy, r = x + w // 2, h // 2, min(h // 5, self.face // 2)
                draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=COLORS["panel"])
                draw.polygon([(cx-r//3, cy-r//2), (cx-r//3, cy+r//2), (cx+r//2, cy)], fill=COLORS["text"])
            if not data or kind == "app":
                draw.text((x + w // 2, h - gap), kind.title(), font=self.small, fill=COLORS["muted"], anchor="mb")
        return strip

    def _message(self, message):
        """A message as an RGBA image: its name, then its bubble (a character's face at its left)."""
        avatar, user = message.get("avatar"), message.get("avatar") is None
        lines = _wrap(message["text"], self.font, self.max_bubble - 2 * self.inner_x) or [""]
        bubble_w = int(max(self.font.getlength(line) for line in lines)) + 2 * self.inner_x
        bubble_h = len(lines) * self.line_height + 2 * self.inner_y
        strip = self._thumbnails(message["items"]) if message.get("items") else None
        if strip is not None:
            bubble_w, bubble_h = strip.width + 2 * self.inner_x, strip.height + 2 * self.inner_y
            lines = []
        name_h, face = round(self.small.size * 1.5), 0 if user else self.face
        width, height = self.width - 2 * self.pad, name_h + bubble_h
        image = self.Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = self.ImageDraw.Draw(image)
        x = width - bubble_w if user else face + self.gap
        draw.text((x + bubble_w - self.small.getlength(message["name"]) if user else x, 0), message["name"], font=self.small, fill=COLORS["muted"])
        box = (x, name_h, x + bubble_w - 1, height - 1)
        if user:
            mask = self.Image.new("L", (bubble_w, bubble_h), 0)
            self.ImageDraw.Draw(mask).rounded_rectangle((0, 0, bubble_w - 1, bubble_h - 1), self.radius, fill=255)
            image.paste(self._gradient(bubble_w, bubble_h), (x, name_h), mask)
            draw.rounded_rectangle(box, self.radius, outline=COLORS["user_line"], width=2)
        else:
            draw.rounded_rectangle(box, self.radius, fill=COLORS["bubble"], outline=COLORS["bubble_line"], width=2)
            if avatar in self.portraits:
                image.paste(self.portraits[avatar], (0, height - face), self._circle(face))
        if strip is not None:
            image.paste(strip, (x + self.inner_x, name_h + self.inner_y))
        for index, line in enumerate(lines):
            draw.text((x + self.inner_x, name_h + self.inner_y + index * self.line_height), line, font=self.font, fill=COLORS["text"])
        return image

    def render(self, messages):
        """The panel showing these messages (the last ones that fit), as a BGR array."""
        panel = self.Image.new("RGB", (self.width, self.height), COLORS["panel"])
        y = self.height - self.pad
        if len(self.cache) > 400:
            self.cache.clear()
        for message in reversed(messages):
            image = self.cache.get(message["key"])
            if image is None:
                image = self.cache[message["key"]] = self._message(message)
            y -= image.height
            panel.paste(image, (self.pad, y), image)
            y -= self.gap
            if y < self.header:
                break
        draw = self.ImageDraw.Draw(panel)
        draw.rectangle((0, 0, self.width, self.header), fill=COLORS["panel"])
        draw.line((0, self.header, self.width, self.header), fill=COLORS["line"], width=2)
        draw.text((self.pad, self.header // 2), "Conversation", font=self.head, fill=COLORS["text"], anchor="lm")
        draw.text((self.width - self.pad, self.header // 2), self.title, font=self.small, fill=COLORS["muted"], anchor="rm")
        draw.line((0, 0, 0, self.height), fill=COLORS["line"], width=2)
        return np.ascontiguousarray(np.asarray(panel)[..., ::-1])


class _Run:
    """An avatar run's recordings: its frames and speech by stream time."""

    def __init__(self, folder):
        self.folder = folder
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.frames = self._index("frames.idx")
        self.times = [t for t, _, _ in self.frames]
        self.audio = self._index("audio.idx")
        self.data = None

    def _index(self, name):
        path = self.folder / name
        if not path.is_file():
            return []
        rows = (line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.count(" ") == 2)
        return sorted((float(t), int(offset), int(size)) for t, offset, size in rows)

    def frame_at(self, t):
        """The index of the frame shown at stream time t."""
        return max(0, bisect.bisect_right(self.times, t + 1e-4) - 1)

    def jpeg(self, index):
        if self.data is None:
            self.data = open(self.folder / "frames.bin", "rb")
        _, offset, size = self.frames[index]
        self.data.seek(offset)
        return self.data.read(size)

    def tail(self, speech_end, limit=math.inf):
        """The indexes of the frames after a line whose speech ended at speech_end, up to the run's next line (limit): the character listening
        (recorder.LISTEN_SECONDS of them; none when its next line followed at once: in a group a character rests as soon as another speaks)."""
        first = bisect.bisect_left(self.times, speech_end + TAIL_AFTER)
        last = bisect.bisect_left(self.times, min(speech_end + TAIL_SECONDS + LISTEN_SECONDS, limit))
        return list(range(first, last))

    def spare(self, first_line):
        """The indexes of the frames before the run's first line (stream time first_line): its warmup's listening (recorder keep), the
        character's loop when it has no tail of its own, as the page replays it."""
        return list(range(bisect.bisect_left(self.times, first_line - 1e-3)))

    def interrupted_idle(self, line):
        """Only reuse quiet setup frames from this run if the scene still matches the cut."""
        import cv2
        if line["from"] != self.first_line:
            return []
        frames = self.spare(self.first_line)[-round(self.meta["fps"] / 2):]
        if len(frames) < MIN_TAIL:
            return []

        def sample(i):
            image = cv2.imdecode(np.frombuffer(self.jpeg(i), np.uint8), cv2.IMREAD_REDUCED_COLOR_8)
            return cv2.resize(image, (16, 16), interpolation=cv2.INTER_AREA).astype(np.int16)

        current = sample(self.frame_at(min(line["last_frame"], line["end"])))
        previous, kept = None, []
        for i in reversed(frames):
            picture = sample(i)
            delta = np.abs(picture - current)
            if delta.mean() > 20 or delta.reshape(4, -1).mean(1).max() > 30 or max(delta[:, :3].mean(), delta[:, -3:].mean()) > 30:
                break
            if previous is not None and np.abs(picture - previous).mean() > 8:
                break
            kept.append(i)
            previous = picture
        return kept[::-1]

    def speech(self, start, end):
        """The speech between stream times start and end: [(time, int16 samples)]."""
        out = []
        with open(self.folder / "audio.bin", "rb") as source:
            for t, offset, size in self.audio:
                if start - .0001 <= t < end:
                    source.seek(offset)
                    out.append((t, np.frombuffer(source.read(size), np.int16)[:round((end - t) * self.meta["rate"])]))
        return out

    def close(self):
        if self.data is not None:
            self.data.close()


def _decode_audio(path, channels=1):
    """Decode voice recordings in mono and media inserts in stereo at RATE."""
    from shared.utils.video_decode import resolve_media_binary
    result = media_process.run([resolve_media_binary("ffmpeg"), "-v", "error", "-i", str(path), "-vn", "-ac", str(channels), "-ar", str(RATE), "-f", "f32le", "-"], capture_output=True)
    if result.returncode:
        raise ValueError(f"The recording {Path(path).name} could not be read.")
    audio = np.frombuffer(result.stdout, np.float32)
    return audio.reshape(-1, channels) if channels > 1 else audio.copy()


def _trim(audio, threshold=0.01):
    """The speech of a recording without its silence before and after (a push to talk starts and ends with some)."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    return audio[max(0, loud[0] - RATE // 10):loud[-1] + RATE // 5] if len(loud) else audio[:0]


def _level(audio, target):
    """audio at the loudness target (RMS of its speech), its peaks under 0.95."""
    loud = np.abs(audio) > 0.01
    rms = float(np.sqrt(np.mean(audio[loud] ** 2))) if loud.any() else 0.0
    return audio if rms <= 0 else audio * min(target / rms, 0.95 / max(float(np.abs(audio).max()), 1e-6))


def _write_wav(path, audio):
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1 if audio.ndim == 1 else audio.shape[1])
        writer.setsampwidth(2)
        writer.setframerate(RATE)
        writer.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


class _Inserts:
    """Pause conversation time after each handoff. Decode just the current picture or video."""
    def __init__(self, fps):
        self.fps = fps
        self.queue = deque()
        self.reader = self.picture = self.panel = None

    def add(self, items, when):
        from shared.utils.video_decode import picture_duration
        from tqdm import tqdm
        items = list(items)
        lead = 0 if items and items[0].get("cutaway") else .75
        first = frame = math.ceil((when + lead) * self.fps)
        for item in items:
            kind, path = item["kind"], item.get("path")
            if kind not in ("image", "video", "audio") or not path or not Path(path).is_file():
                if item.get("cutaway"):
                    raise ValueError(f"Missing stage media: {item['name']}")
                continue
            try:
                audio = None
                if kind == "image":
                    from PIL import Image
                    with Image.open(path) as image:
                        image.verify()
                    duration = item.get("seconds", 5.)
                elif kind == "video":
                    duration = picture_duration(path)
                    try:
                        audio = _decode_audio(path, 2)
                    except ValueError:  # no soundtrack
                        pass
                else:
                    audio = _decode_audio(path, 2)
                    duration = len(audio) / RATE
                if not duration or not math.isfinite(duration) or duration <= 0:
                    continue
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                if item.get("cutaway"):
                    raise ValueError(f"Could not read stage media: {item['name']}") from error
                tqdm.write(f"[Soulmancer] Export kept just the thumbnail for {Path(path).name}: {error}")
                continue
            end = frame + max(1, round(duration * self.fps))
            self.queue.append(dict(kind=kind, path=path, first=frame, end=end, audio=audio))
            frame = end
        return frame / self.fps - when if frame != first else 0.

    def mix(self, soundtrack):
        for insert in self.queue:
            samples = insert.pop("audio")
            if samples is None:
                continue
            start, end = [round(insert[k] * RATE / self.fps) for k in ("first", "end")]
            samples = samples[:end - start]
            soundtrack[start:start + len(samples)] = samples
            if insert["kind"] == "audio":
                insert["samples"] = soundtrack[start:end]

    def _music(self, canvas, clip, index):
        """A floating spectrum and playback clock, driven by the actual audio."""
        import cv2
        from PIL import Image, ImageDraw
        width, height = 620, 188
        x, y = (WIDTH - width) // 2, (HEIGHT - height) // 2
        if self.panel is None:
            panel = Image.new("RGBA", (width, height))
            draw = ImageDraw.Draw(panel)
            draw.rounded_rectangle((1, 1, width - 2, height - 2), 26, fill=(13, 16, 25, 230), outline=(110, 108, 131, 215), width=2)
            draw.text((30, 18), "Now playing", font=_font(23, True), fill=COLORS["text"])
            self.panel = np.asarray(panel)
        frame = canvas.copy()
        region = frame[y:y + height, x:x + width]
        alpha = self.panel[:, :, 3:] / 255.
        region[:] = region * (1 - alpha) + self.panel[:, :, 2::-1] * alpha
        delta, length = index - clip["first"], clip["end"] - clip["first"]
        start = round(delta * RATE / self.fps)
        samples = clip["samples"][start:start + 4096]
        spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))[:, None], n=4096, axis=0)).max(axis=1)
        edges = np.geomspace(4, 1250, 49).round().astype(int)
        for i, (a, b) in enumerate(zip(edges, edges[1:])):
            amplitude = min(36, 2 + round(7 * np.log1p(spectrum[a:max(b, a + 1)].max())))
            cx = 34 + round(i * (width - 68) / 47)
            cv2.line(region, (cx, 99 - amplitude), (cx, 99 + amplitude), (125 + 2*i, 77, 255 - i), 6, cv2.LINE_AA)
        def clock(frames):
            seconds = int(frames / self.fps)
            return f"{seconds // 60}:{seconds % 60:02}"
        counter = f"{clock(delta)} / {clock(length)}"
        cv2.putText(region, counter, (width - 30 - cv2.getTextSize(counter, 0, .56, 1)[0][0], 41), 0, .56, (216, 212, 221), 1, cv2.LINE_AA)
        cv2.line(region, (30, 157), (width - 30, 157), (74, 67, 68), 4, cv2.LINE_AA)
        cv2.line(region, (30, 157), (30 + round((width - 60) * (delta + 1) / length), 157), BGR(COLORS["ring"]), 4, cv2.LINE_AA)
        return frame

    def frame(self, index, canvas, width=WIDTH, height=HEIGHT):
        while self.queue and index >= self.queue[0]["end"]:
            self.close()
            self.queue.popleft()
        if not self.queue or index < self.queue[0]["first"]:
            return canvas
        clip = self.queue[0]
        if clip["kind"] == "audio":
            return self._music(canvas, clip, index)
        if clip["kind"] == "image":
            if self.picture is None:
                from PIL import Image, ImageOps
                with Image.open(clip["path"]) as image:
                    self.picture = _fit(np.asarray(ImageOps.exif_transpose(image).convert("RGB"))[..., ::-1], width, height)
            return self.picture
        if self.reader is None:
            from shared.utils.video_decode import resolve_media_binary
            filters = (f"fps={self.fps:g},scale={width}:{height}:force_original_aspect_ratio=decrease,"
                       f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=0x0a0b10")
            self.reader = media_process.popen([resolve_media_binary("ffmpeg"), "-nostdin", "-v", "error", "-i", clip["path"], "-an",
                                               "-vf", filters, "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
        data = self.reader.stdout.read(height * width * 3)
        if len(data) == height * width * 3:
            self.picture = np.frombuffer(data, np.uint8)
        elif self.picture is None or self.reader.wait():
            raise ValueError(f"Unable to decode video {Path(clip['path']).name}")
        return self.picture

    def close(self):
        if self.reader is not None:
            if self.reader.poll() is None:
                self.reader.kill()
            self.reader.stdout.close()
            self.reader.wait()
        self.reader = self.picture = None


def typed_speech(text):
    """Prepare a separate ZONOS script. Keep the user's words and leave the chat and recordings alone."""
    from models.TTS.zonos3.prompt import PAUSE_TAG_RE
    from .tts import voice_cues

    voiced, plain = voice_cues(text)
    if not plain:
        return ""
    if "[" in voiced:  # explicit direction, including pauses, takes precedence over automatic delivery
        # ZONOS expands long pauses into tokens before it enforces its 60-second limit.
        return PAUSE_TAG_RE.sub(lambda m: m[0] if float(m[1] or 0) <= 60 else " [pause 60s]", voiced)
    voiced = re.sub(r"\s+([,.!?])", r"\1", voiced)

    # Cues persist across sentences. Change them only at a change of delivery, in a single take.
    parts, previous = [], "neutral"
    for sentence in re.split(r"(?<=[.!?])\s+", voiced):
        if sentence[-1].isalnum():
            question = re.match(r"(?i)^(?:who|what|when|where|why|how|(?:can|could|would|will|do|did|are|have) you)\b", sentence)
            sentence += "?" if question else "."
        if sentence.split()[0].islower():
            sentence = sentence[0].upper() + sentence[1:]
        style = "neutral"
        if sentence.endswith("?"):
            style = "arousal=0.6, emphasis=0.5"
        elif sentence.endswith("!"):
            style = "excited 0.55"
        elif re.match(r"(?i)^(?:i['’]m|i am) (?:so |really )?sorry\b", sentence):
            style = "sad 0.5"
        if style != previous:
            parts.append(f"[{style}]")
            previous = style
        parts.append(sentence)
    return " ".join(parts)


def plan(store, conversation_id):
    """The conversation's segments in order, its runs and the user's typed requests: (segments, runs, typed segments)."""
    folder = store.conversation_dir(conversation_id)
    clips = {clip["id"]: clip for clip in store.clips(conversation_id)}
    runs, segments, typed = {}, [], []
    delivered = None
    for entry in store.transcript(conversation_id):
        if entry["role"] == "media":
            if delivered is None:
                delivered = {event["id"]: event["items"] for event in store.deliveries(conversation_id)}
            segments.append({"kind": "media", "entry": entry, "avatar": entry["avatar"], "items": delivered.get(entry["id"], entry["items"])})
        elif entry["role"] == "avatar":
            clip = clips.get(entry["id"])
            run_folder = folder / "recordings" / clip["run"] if clip else None
            if clip and (run_folder / "frames.idx").is_file():
                if clip["run"] not in runs:
                    runs[clip["run"]] = _Run(run_folder)
                run = runs[clip["run"]]
                if run.frames:
                    segments.append({"kind": "line", "entry": entry, "avatar": entry["avatar"], "run": run, "from": clip["from"], "to": clip["to"], "interrupted": clip.get("interrupted", False), "last_frame": clip.get("last_frame", math.inf),
                                     "full_body": clip.get("full_body", False)})
                    continue
            segments.append({"kind": "still", "entry": entry, "avatar": entry["avatar"]})
        elif entry["role"] == "user":
            voice = folder / entry["voice"] if entry.get("voice") else None
            segment = {"kind": "user", "entry": entry, "recording": voice if voice is not None and voice.is_file() else None}
            if segment["recording"] is None and entry["text"] != UNHEARD and not entry["text"].startswith("(shared "):
                segment["script"] = typed_speech(entry["text"])
                if segment["script"]:
                    typed.append(segment)
            segments.append(segment)
    # a line ends where its run's next line starts (a character resting between its lines goes on in its run's stream right away)
    for run in runs.values():
        own = sorted((segment for segment in segments if segment["kind"] == "line" and segment["run"] is run), key=lambda segment: segment["from"])
        for segment, following in zip(own, own[1:] + [None]):
            segment["next"] = following["from"] if following is not None else math.inf
            segment["end"] = min(segment["to"], segment["next"])
        run.first_line = own[0]["from"] if own else math.inf
    return segments, runs, typed


def your_voice(store, conversation_id, target):
    """The voice of the user's typed requests: their recordings of this conversation joined (up to 30 s) into target ("recorded"), else
    About You's sample ("sample"), else None (their stock voice). Returns (path or None, its kind)."""
    folder = store.conversation_dir(conversation_id)
    recordings = [folder / entry["voice"] for entry in store.transcript(conversation_id) if entry.get("voice") and (folder / entry["voice"]).is_file()]
    parts, seconds = [], 0.0
    for path in recordings:
        speech = _trim(_decode_audio(path))
        parts += [speech, np.zeros(RATE * 3 // 10, np.float32)]
        seconds += len(speech) / RATE
        if seconds >= 30:
            break
    if seconds >= 3:
        _write_wav(target, np.concatenate(parts))
        return target, "recorded"
    if store.config()["user_voice"] == "sample" and store.you_sample.is_file():
        return store.you_sample, "sample"
    return None, store.config()["user_voice"]


def _layout(aspects, clean=False):
    """The tiles of characters of these video shapes (width / height): (x, y, width, height) each, and the chat's width. One character fills
    the height; a group sits in a row at one height, each tile in its character's shape."""
    if clean:
        # Keep the encoder canvas and media inserts intact. Center the unadorned cast.
        height = min(HEIGHT, int(WIDTH / sum(aspects)))
        widths = [int(height * aspect) for aspect in aspects]
        x, tiles = (WIDTH - sum(widths)) // 2, []
        for width in widths:
            tiles.append((x, (HEIGHT - height) // 2, width, height))
            x += width
        return tiles, 0
    if len(aspects) == 1:
        width = min(WIDTH - CHAT_MIN, int(round(HEIGHT * aspects[0] / 2)) * 2)
        return [(0, 0, width, HEIGHT)], WIDTH - width
    stage = WIDTH - CHAT_GROUP
    height = int(min(HEIGHT - 2 * MARGIN, (stage - 2 * MARGIN - (len(aspects) - 1) * SPACING) / sum(aspects))) // 2 * 2
    widths = [int(height * aspect) // 2 * 2 for aspect in aspects]
    x, top, tiles = (stage - sum(widths) - (len(aspects) - 1) * SPACING) // 2, (HEIGHT - height) // 2, []
    for width in widths:
        tiles.append((x, top, width, height))
        x += width + SPACING
    return tiles, CHAT_GROUP


def _fit(image, width, height):
    """Fit the entire recorded frame. Resumed conversations can span different camera shapes."""
    import cv2
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    fitted_w, fitted_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (fitted_w, fitted_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    dx, dy = width - fitted_w, height - fitted_h
    if not dx and not dy:
        return resized
    return cv2.copyMakeBorder(resized, dy // 2, dy - dy // 2, dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT, value=BGR(COLORS["bg"]))


def _portrait_crop(close, wide):
    """Match the head and shoulders on small CPU images, once per change of distance."""
    import cv2
    w, h = 88, 120
    sample = cv2.resize(close, (w, h), interpolation=cv2.INTER_AREA)[12:93, 20:69]
    scene = cv2.resize(wide, (w, h), interpolation=cv2.INTER_AREA)
    best, crop = math.inf, None
    for size in range(14, 63, 2):
        scale = size / w
        head = cv2.resize(sample, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        error = cv2.matchTemplate(scene, head, cv2.TM_SQDIFF) / head.size
        y, x = np.ogrid[:error.shape[0], :error.shape[1]]
        x, y = x + 24 * scale, y + 36 * scale
        score = error + 3*(x-44)**2 + (y-28)**2 + .6*(size-27)**2
        score[(x < size/2) | (x > w-size/2) | (y < 48*scale) | (y > h-72*scale)] = np.inf
        loss, _, (left, top), _ = cv2.minMaxLoc(score)
        if loss < best:
            best, crop = loss, ((left - 20*scale)/w, (top - 12*scale)/h, scale)
    return crop


def _zoom_frame(close, wide, crop, p):
    """As in the live player, vary magnification smoothly and blend only at the close end."""
    import cv2
    if p <= 0:
        return close
    if p >= 1:
        return wide
    h, w = wide.shape[:2]
    left, top, size = crop
    scale = size ** (1 - p*p*(3 - 2*p))
    offset = (1 - scale) / (1 - size)
    matrix = np.array([[scale, 0, left*w*offset], [0, scale, top*h*offset]], dtype=np.float32)
    frame = cv2.warpAffine(wide, matrix, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if p < .2:
        q = p / .2
        alpha = q*q*(3 - 2*q)
        return cv2.addWeighted(close, 1 - alpha, frame, alpha, 0)
    return frame


def _move_card(frame, progress, mode, side):
    """Short offline card entrance. No additional video-model frames or change in timeline length."""
    import cv2
    if progress >= 1:
        return frame
    h, w = frame.shape[:2]
    manga = mode == "manga"
    t = 1 - max(0., progress)
    scale = 1 - .34*t*t + .15*math.sin(math.pi*t) if manga else 1 - .065*t
    transform = cv2.getRotationMatrix2D((w / 2, h / 2), side * 8*t*t if manga else 0, scale)
    transform[0, 2] += side * w * (.37 if manga else .13) * t*t
    return cv2.warpAffine(frame, transform, (w, h), borderValue=BGR(COLORS["bg"]))


def _stage_insert(inserts, index, canvas, visible, tiles, offset, stage_w, motion):
    """Borrow one seat for a cutaway. Decode at its fitted size and restore the intact stage afterwards."""
    import cv2
    count = min(2, len(visible))
    gap = SPACING
    width = ((stage_w - (count + 2) * gap) // (count + 2)) // 2 * 2
    height = min(HEIGHT - 2 * MARGIN, int(width * tiles[0][3] / tiles[0][2])) // 2 * 2
    panel = stage_w - (width + gap) * count - 2 * gap
    shot = inserts.frame(index, canvas, panel, height)
    if shot is canvas or inserts.queue[0]["kind"] == "audio":
        return shot
    clip = inserts.queue[0]
    elapsed = min(index - clip["first"], clip["end"] - index - 1) / inserts.fps
    output = canvas.copy()
    output[:, :stage_w] = BGR(COLORS["bg"])
    y = (HEIGHT - height) // 2
    row = output[y:y + height]
    left = gap
    for x, top, w, h in tiles[:count]:
        card = canvas[top:top+h, x+offset:x+offset+w]
        row[:, left:left+width] = cv2.resize(card, (width, height), interpolation=cv2.INTER_AREA)
        left += width + gap
    row[:, left:left+panel] = _move_card(shot.reshape(height, panel, 3), elapsed / .28, motion, 1)
    return output


def _pixels(draw_shape, size):
    """The (y, x) coordinates of the pixels a PIL drawing sets in a mask of size (width, height)."""
    from PIL import Image, ImageDraw
    mask = Image.new("L", size, 0)
    draw_shape(ImageDraw.Draw(mask))
    return np.nonzero(np.asarray(mask) > 127)


def subtitle_text(segments):
    """Split at word boundaries on the same timeline as the export's progressive transcript."""
    import textwrap

    def stamp(seconds):
        minutes, ms = divmod(round(seconds * 1000), 60000)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02}:{minutes:02}:{ms // 1000:02},{ms % 1000:03}"

    cues = []
    for segment in segments:
        words, entry = segment["words"], segment["entry"]
        if not words or (entry.get("recorded") and not entry["take"]["text"]):
            continue
        lines = textwrap.wrap(" ".join(words), width=38, break_on_hyphens=False, break_long_words=False)
        start = segment["start"]
        elapsed = 0
        for i in range(0, len(lines), 2):
            part = "\n".join(lines[i:i + 2])
            elapsed += len(part.split())
            end = segment["start"] + segment["speaking"] * elapsed / len(words)
            name = " ".join(entry["name"].split())
            cues.append(f"{len(cues)+1}\n{stamp(start)} --> {stamp(end)}\n{name}: {part}\n")
            start = end
    return "\n".join(cues)


def build(store, conversation_id, target, voice_lines, encode_args, audio_args, progress=lambda fraction, text: None, cancelled=lambda: False, bytes_per_second=2.5e6,
          *, clean=False, subtitles=False, render=None):
    """Writes the conversation's video to target. voice_lines(texts) -> [mono float32 at RATE]: the user's typed requests voiced. encode_args /
    audio_args: ffmpeg's encoder arguments of the picture and the sound (WanGP's output settings); bytes_per_second: about what they write, for
    the free space checked first. Returns its facts for the metadata, None if cancelled."""
    import cv2
    from PIL import Image, ImageDraw, ImageOps
    from shared.utils.video_decode import resolve_media_binary
    segments, runs, typed = plan(store, conversation_id)
    if not runs:
        raise ValueError("Nothing of this conversation was recorded: only the conversations held with this version of Soulmancer can be exported.")
    temp = None
    try:
        if render is not None:
            temp = tempfile.TemporaryDirectory(dir=Path(target).parent, prefix="render-")
            render(segments, temp.name)
            if cancelled():
                return None
        progress(0.0, "Preparing")
        if typed:
            progress(0.01, "Voicing your typed requests")
            for segment, audio in zip(typed, voice_lines([segment["script"] for segment in typed])):
                segment["audio"] = audio
        if cancelled():
            return None
        # the user's requests at the characters' speech level
        levels = []
        for segment in segments:
            if segment["kind"] == "line":
                parts = [samples for _, samples in segment["run"].speech(segment["from"], segment["end"])]
                speech = np.concatenate(parts).astype(np.float32) / 32768 if parts else np.zeros(1, np.float32)
                loud = np.abs(speech) > 0.01
                if loud.any():
                    levels.append(float(np.sqrt(np.mean(speech[loud] ** 2))))
        level = float(np.median(levels)) if levels else 0.1
        for segment in segments:
            if segment["kind"] == "user":
                # Preserve even quiet starts, endings and pauses. Only the reference for typed speech is trimmed.
                audio = _decode_audio(segment["recording"]) if segment["recording"] is not None else segment.get("audio")
                segment["audio"] = _level(audio, level) if audio is not None and len(audio) else None
        # the timeline: each segment's start, duration and speaking time; each line's tail (the character listening after it)
        fps = next(iter(runs.values())).meta["fps"]
        inserts = _Inserts(fps)
        t = LEAD
        handed = {}
        for index, segment in enumerate(segments):
            if segment["kind"] == "media":
                # Several speakers can put the same file on their tables together.
                # Show every thumbnail, then play each distinct file once for this handoff.
                for item in segment["items"]:
                    if item.get("path"):
                        handed[item["path"]] = item
                more = (not segment["entry"].get("cutaway") and index + 1 < len(segments)
                        and segments[index + 1]["kind"] == "media" and not segments[index + 1]["entry"].get("cutaway"))
                duration = 0 if more else inserts.add(handed.values(), t)
                if not more:
                    handed.clear()
                segment.update(start=t, words=[], speaking=0, duration=duration)
                if duration:
                    t += duration + GAP
                continue
            if segment["kind"] == "line":
                speech_end = segment["to"] if segment["interrupted"] else segment["to"] - TAIL_SECONDS
                segment["duration"] = segment["end"] - segment["from"]
                if math.isfinite(segment["last_frame"]):
                    segment["duration"] = max(segment["duration"], segment["last_frame"] - segment["from"] + 1 / fps)
                segment["speaking"] = max(0.1, min(segment["end"], speech_end) - segment["from"])
                tail = segment["run"].interrupted_idle(segment) if segment["interrupted"] else segment["run"].tail(speech_end, segment["next"])
                segment["tail"] = tail if len(tail) >= MIN_TAIL else None
            elif segment["kind"] == "user":
                segment["speaking"] = len(segment["audio"]) / RATE if segment.get("audio") is not None else 1.0
                segment["duration"] = segment["speaking"] + GAP
            else:
                segment["speaking"] = segment["duration"] = min(8.0, max(1.5, len(segment["entry"]["text"]) / READ_CHARS_PER_SECOND))
            segment["start"], segment["words"] = t, segment["entry"]["text"].split()
            t += segment["duration"] + GAP
        total = t - GAP + END
        frame_count = int(math.ceil(total * fps))
        free, needed = shutil.disk_usage(Path(target).parent).free, total * bytes_per_second
        if free < needed:
            raise ValueError(f"Not enough free space for the video: about {needed / 2**20:.0f} MB needed, {free / 2**20:.0f} MB free on the drive of "
                             f"{Path(target).parent}. Free some space (or choose a lighter video codec in Configuration > Outputs) and export again.")
        # the soundtrack
        stereo = any(item["audio"] is not None for item in inserts.queue)
        soundtrack = np.zeros((int(total * RATE) + RATE, 2 if stereo else 1), np.float32)
        inserts.mix(soundtrack)
        for segment in segments:
            if segment["kind"] == "line":
                for when, samples in segment["run"].speech(segment["from"], segment["end"]):
                    position = int(round((segment["start"] + when - segment["from"]) * RATE))
                    part = samples.astype(np.float32)[:max(0, len(soundtrack) - position)] / 32768
                    soundtrack[position:position + len(part)] += part[:, None]
            elif segment["kind"] == "user" and segment.get("audio") is not None:
                position = int(segment["start"] * RATE)
                part = segment["audio"][:max(0, len(soundtrack) - position)]
                soundtrack[position:position + len(part)] += part[:, None]
        # the cast, in the order it first speaks; each character's lines and tails (a tail listens from its line's end)
        cast = list(dict.fromkeys(segment["avatar"] for segment in segments if segment.get("avatar")))
        entrances = [(segment["start"], segment["entry"]["stage"]) for segment in segments if segment["entry"].get("stage")]
        avatars = store.play_cast(conversation_id) if entrances else {avatar["id"]: avatar for avatar in store.avatars()}
        if entrances:
            cast = list(dict.fromkeys([*cast, *(aid for _, stage in entrances for aid in stage)]))
        visible = entrances[0][1] if entrances else cast
        motion = (store.play_request(conversation_id) or {}).get("card_motion", "off") if entrances and not clean else "off"
        arriving = {}
        lines = {avatar_id: [segment for segment in segments if segment["kind"] == "line" and segment["avatar"] == avatar_id] for avatar_id in cast}
        # Use the gap before the line. Never consume part of a performance or move the soundtrack.
        zooms = {aid: [] for aid in cast}
        for aid, turns in lines.items():
            for previous, turn in zip(turns, turns[1:]):
                if turn["full_body"] != previous["full_body"]:
                    start = max(previous["start"] + previous["duration"], turn["start"] - .5)
                    if turn["start"] - start >= 2 / fps:
                        zooms[aid].append((start, turn))
        # its loops: each line's tail (from the line's end), and its warmup's listening (a run's spare: for a character without a tail)
        loops = {avatar_id: [{"key": ("tail", segment["entry"]["id"]), "run": segment["run"], "frames": segment["tail"], "line": segment} for segment in lines[avatar_id] if segment["tail"]]
                 for avatar_id in cast}
        spares = {}
        for avatar_id in cast:
            for segment in lines[avatar_id]:
                frames = segment["run"].spare(segment["run"].first_line)
                if len(frames) >= MIN_TAIL and avatar_id not in spares:
                    spares[avatar_id] = {"key": ("spare", segment["run"].folder.name), "run": segment["run"], "frames": frames, "line": None}
        aspects = []  # use the most recent recording's shape, else the portrait's
        for avatar_id in cast:
            line = next(reversed(lines[avatar_id]), None)
            path = avatars.get(avatar_id, {}).get("portrait")
            if line is not None:
                frame = cv2.imdecode(np.frombuffer(line["run"].jpeg(line["run"].frame_at(line["from"])), np.uint8), cv2.IMREAD_COLOR)
                aspects.append(frame.shape[1] / frame.shape[0])
            else:
                aspects.append(Image.open(path).width / Image.open(path).height if path and os.path.isfile(path) else 9 / 16)
        capacity = max((len(seats) for _, seats in entrances), default=len(cast))
        tiles, chat_w = _layout([aspects[0]] * capacity if entrances else aspects, clean)
        group, stage_w = capacity > 1 and not clean, WIDTH - chat_w
        face = round(52 * HEIGHT / 1080)
        portraits, stills = {}, {}
        for i, avatar_id in enumerate(cast):
            _, _, tile_w, tile_h = tiles[i % len(tiles)]
            path = avatars.get(avatar_id, {}).get("portrait")
            if path and os.path.isfile(path):
                portrait = Image.open(path).convert("RGB")
                portraits[avatar_id] = ImageOps.fit(portrait, (face, face), Image.LANCZOS, centering=(0.5, 0.3))
                stills[avatar_id] = _fit(np.asarray(portrait)[..., ::-1], tile_w, tile_h)  # (a character with no recording: its portrait)
        names = [avatars[avatar_id]["name"] if avatar_id in avatars else avatar_id for avatar_id in cast]
        chat = None if clean else Chat(chat_w, HEIGHT, " · ".join(names), portraits)
        canvas = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        canvas[:] = BGR(COLORS["bg"])
        corners, rings, tags = [], [], {}
        if group:  # rounded corners (the pixels outside them painted back), the speaker's ring, the characters' names
            name_font = _font(round(24 * HEIGHT / 1080), True)
            for x, y, tile_w, tile_h in tiles:
                inside = _pixels(lambda draw: draw.rounded_rectangle((0, 0, tile_w - 1, tile_h - 1), RADIUS, fill=255), (tile_w, tile_h))
                outside = np.ones((tile_h, tile_w), bool)
                outside[inside] = False
                corners.append(np.nonzero(outside))
                size = (tile_w + 2 * RING + 2, tile_h + 2 * RING + 2)
                ring = _pixels(lambda draw: draw.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), RADIUS + RING, outline=255, width=RING), size)
                rings.append((ring[0] + y - RING - 1, ring[1] + x - RING - 1))
            for avatar_id in cast:
                name = avatars.get(avatar_id, {}).get("name", avatar_id)
                tag = Image.new("RGBA", (int(name_font.getlength(name)) + 32, 44), (0, 0, 0, 0))
                ImageDraw.Draw(tag).rounded_rectangle((0, 0, tag.width - 1, 43), 14, fill=(0, 0, 0, 140))
                ImageDraw.Draw(tag).text((16, 22), name, font=name_font, fill=(255, 255, 255, 255), anchor="lm")
                tag = np.asarray(tag).astype(np.float32)
                tags[avatar_id] = (tag[..., 2::-1], tag[..., 3:] / 255)  # (BGR, alpha)
        handle, sound = tempfile.mkstemp(suffix=".wav")
        os.close(handle)
        _write_wav(sound, soundtrack[:int(total * RATE)])
        target = Path(target)
        partial = target.with_name(target.stem + ".part" + target.suffix)
        command = [resolve_media_binary("ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-framerate", f"{fps:g}",
                   "-i", "-", "-i", sound, *encode_args, *audio_args, "-shortest", *(["-movflags", "+faststart"] if target.suffix.lower() in (".mp4", ".mov") else []), str(partial)]
        process = media_process.popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        cache = {}  # (run folder, frame index, tile) -> the frame at its tile's size (tails are shown many times)

        def picture(run, index, tile_index):
            key = (run.folder, index, tile_index)
            image = cache.get(key)
            if image is None:
                _, _, tile_w, tile_h = tiles[tile_index]
                image = _fit(cv2.imdecode(np.frombuffer(run.jpeg(index), np.uint8), cv2.IMREAD_COLOR), tile_w, tile_h)
                if len(cache) > 300:
                    cache.clear()
                cache[key] = image
            return image

        # A seat can change occupants. A fade must never blend two different faces.
        states = {aid: {"source": None, "anchor": None, "shown": None, "fade": 0, "from": None} for aid in cast}
        shown_chat, ringed, chat_cursor, entrance, offset = None, None, 0, 0, 0
        try:
            for index in range(frame_count):
                if cancelled():
                    return None
                now = index / fps
                speaker = None
                while entrance < len(entrances) and entrances[entrance][0] <= now:
                    incoming = entrances[entrance][1]
                    if motion != "off" and incoming != visible:
                        arriving = {aid: index for pos, aid in enumerate(incoming) if visible[pos:pos+1] != [aid]}
                    visible = incoming
                    if not entrance or visible != entrances[entrance - 1][1]:
                        canvas[:, :stage_w] = BGR(COLORS["bg"])
                        ringed = None
                        offset = (capacity - len(visible)) * (tiles[0][2] + (0 if clean else SPACING)) // 2
                    entrance += 1
                for tile_index, avatar_id in enumerate(visible):
                    state = states[avatar_id]
                    line = next((segment for segment in lines[avatar_id] if segment["start"] <= now < segment["start"] + segment["duration"]), None)
                    zoom = next(((start, turn) for start, turn in zooms[avatar_id] if start <= now < turn["start"]), None)
                    if zoom and state["shown"] is not None:
                        start, turn = zoom
                        source = ("zoom", turn["entry"]["id"])
                        if source != state["source"]:
                            run = turn["run"]
                            target_frame = picture(run, run.frame_at(turn["from"] - 1 / fps), tile_index)
                            close, wide = (state["shown"], target_frame) if turn["full_body"] else (target_frame, state["shown"])
                            state["zoom"] = close, wide, _portrait_crop(close, wide)
                        progress_zoom = (now - start) / (turn["start"] - start)
                        frame = _zoom_frame(*state["zoom"], progress_zoom if turn["full_body"] else 1 - progress_zoom)
                    elif line is not None:  # speaking: its line's recording
                        speaker, run = tile_index, line["run"]
                        source, frame_index = ("line", line["entry"]["id"]), run.frame_at(min(line["last_frame"], line["from"] + now - line["start"]))
                    else:  # listening: the latest tail it made back and forth, else its warmup's, else its first tail; else its line's end held
                        done = [loop for loop in loops[avatar_id] if loop["line"]["start"] + loop["line"]["duration"] <= now]
                        loop = done[-1] if done else spares.get(avatar_id) or next(iter(loops[avatar_id]), None)
                        past = [segment for segment in lines[avatar_id] if segment["start"] + segment["duration"] <= now]
                        if past and loop and loop["run"] is not past[-1]["run"]:
                            loop = None  # never jump to a stale pose, setting or camera distance
                        if loop is not None:
                            source, run, frames = loop["key"], loop["run"], loop["frames"]
                            if state["anchor"] is None or state["anchor"][0] != source:
                                # its own line just ended: the tail goes on from where the line stopped (no fade), else from its start
                                just_ended = loop["line"] is not None and state["source"] == ("line", loop["line"]["entry"]["id"])
                                start = max(0, min(len(frames) - 1, run.frame_at(loop["line"]["end"]) - frames[0])) if just_ended else 0
                                state["anchor"] = (source, index, start)
                            _, anchor, start = state["anchor"]
                            period = 2 * (len(frames) - 1)
                            position = (start + index - anchor) % period
                            frame_index = frames[position if position < len(frames) else period - position]
                        elif past or lines[avatar_id]:  # (a conversation recorded without them: the end of its last line held, or its first frame)
                            line = past[-1] if past else lines[avatar_id][0]
                            source, run = ("hold", line["entry"]["id"]), line["run"]
                            final = line["last_frame"] if math.isfinite(line["last_frame"]) else line["end"] - 0.05
                            frame_index = run.frame_at(final if past else line["from"])
                        else:
                            source = ("still",)
                    if source != state["source"]:
                        continuous = source[0] in ("tail", "hold") and state["source"] == ("line", source[1])
                        if source[0] == "zoom" or "zoom" in state:
                            state["fade"], state["from"] = 0, None
                        elif state["shown"] is not None and not continuous:
                            state["fade"], state["from"] = FADE, state["shown"]
                        if source[0] != "tail":
                            state["anchor"] = None
                        state["source"] = source
                    if source[0] != "zoom":
                        state.pop("zoom", None)
                        frame = stills.get(avatar_id) if source == ("still",) else picture(run, frame_index, tile_index)
                    if frame is None:
                        continue
                    if state["fade"]:
                        alpha = (FADE - state["fade"] + 1) / (FADE + 1)
                        frame = cv2.addWeighted(state["from"], 1 - alpha, frame, alpha, 0)
                        state["fade"] -= 1
                    state["shown"] = frame
                    x, y, tile_w, tile_h = tiles[tile_index]
                    x += offset
                    region = canvas[y:y + tile_h, x:x + tile_w]
                    region[:] = frame
                    if group:
                        region[corners[tile_index]] = BGR(COLORS["bg"])
                        tag_bgr, tag_alpha = tags[avatar_id]
                        tag_h, tag_w = tag_alpha.shape[0], min(tag_alpha.shape[1], tile_w - 28)  # (a long name cut at the tile's edge)
                        spot = region[tile_h - tag_h - 14:tile_h - 14, 14:14 + tag_w]
                        spot[:] = (spot * (1 - tag_alpha[:, :tag_w]) + tag_bgr[:, :tag_w] * tag_alpha[:, :tag_w]).astype(np.uint8)
                if group and speaker != ringed:  # the speaker's ring
                    if ringed is not None:
                        y, x = rings[ringed]
                        canvas[y, x + offset] = BGR(COLORS["bg"])
                    if speaker is not None:
                        y, x = rings[speaker]
                        canvas[y, x + offset] = BGR(COLORS["ring"])
                    ringed = speaker
                # the chat: the messages said so far, the current one's words as they are said
                if chat is not None:
                    while chat_cursor < len(segments) and segments[chat_cursor]["start"] <= now:
                        chat_cursor += 1
                    messages = []
                    for segment in segments[:chat_cursor]:
                        if segment["entry"].get("cutaway"):
                            continue  # shown full screen, never a message from a character or the user
                        entry, words = segment["entry"], segment["words"]
                        shown = len(words) if now >= segment["start"] + segment["speaking"] else max(1, int(len(words) * (now - segment["start"]) / segment["speaking"]) + 1)
                        messages.append({"name": entry["name"], "items": segment.get("items"), "avatar": None if segment["kind"] == "user" else segment["avatar"], "text": " ".join(words[:shown]), "key": (entry["id"], shown)})
                    chat_key = tuple(message["key"] for message in messages)
                    if chat_key != shown_chat:
                        canvas[:, stage_w:] = chat.render(messages)
                        shown_chat = chat_key
                if motion != "off" and inserts.queue:
                    output = _stage_insert(inserts, index, canvas, visible, tiles, offset, stage_w, motion)
                else:
                    output = inserts.frame(index, canvas)
                if arriving and output is canvas:
                    output = canvas.copy()
                    for seat, aid in enumerate(visible):
                        if aid not in arriving:
                            continue
                        fraction = (index - arriving[aid]) / (fps * .34)
                        if fraction >= 1:
                            del arriving[aid]
                            continue
                        x, y, w, h = tiles[seat]
                        region = output[y:y+h, x+offset:x+offset+w]
                        region[:] = _move_card(region, fraction, motion, -1 if seat == 0 else 1)
                try:
                    process.stdin.write(output.data)
                except OSError:  # ffmpeg stopped (a full drive, a refused encoder): its own message says why
                    process.wait()
                    raise RuntimeError(f"The video could not be made: {process.stderr.read().decode(errors='replace').strip()[-300:] or 'ffmpeg stopped'}") from None
                if index % fps == 0:
                    progress(0.05 + 0.95 * index / frame_count, "Making the video")
            process.stdin.close()
            error = process.stderr.read()
            if process.wait():
                raise RuntimeError(f"The video could not be made: {error.decode(errors='replace').strip()[:300]}")
            os.replace(partial, target)
            if subtitles:
                caption = Path(target).with_suffix(".srt")
                text = subtitle_text(segments)
                if text:
                    caption.write_text(text, encoding="utf-8")
                else:
                    caption.unlink(missing_ok=True)
        finally:
            inserts.close()
            if process.poll() is None:
                process.kill()
                process.wait()
            if partial.exists():
                partial.unlink()
            os.remove(sound)
        return {"duration": round(total, 2), "fps": fps, "frames": frame_count, "size": f"{WIDTH}x{HEIGHT}", "cast": cast,
                "lines": sum(segment["kind"] in ("line", "still") for segment in segments), "spoken_requests": sum(segment["kind"] == "user" and segment["recording"] is not None for segment in segments),
                "typed_requests": len(typed)}
    finally:
        for run in runs.values():
            run.close()
        if temp is not None:
            temp.cleanup()
