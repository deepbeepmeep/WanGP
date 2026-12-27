# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Match the browser's playback cursor to generated lines and their recorded frames."""
import collections
import threading
import time

from .cast_photos import CastPhotos
from .recorder import recorded_frame


SPEECH_RATE = 14.0  # characters per second until the voice has been measured


def _heard(line, played, seconds):
    """Prefer Zonos token positions. Screen text can lead the audio, especially during a pause."""
    seconds = line["entry"].get("speech_seconds", seconds)
    if seconds == 0:
        return ""
    for at, text, chars in reversed(line["readings"]):
        if at <= played:
            return " ".join(text[:chars].split())
    if line["readings"]:  # still before the first aligned token
        return ""
    text = line["entry"]["text"]
    chars = int(played * (len(text) / seconds if seconds else line["rate"]))
    if chars < len(text) and not text[chars].isspace():
        # A partial word can give away a name or number that hasn't been spoken yet.
        while chars and not text[chars - 1].isspace():
            chars -= 1
    return text[:chars].strip()


class Playback:
    def __init__(self, session, last_number=0):
        self.session = session
        self.lock = threading.RLock()
        self.lines = collections.OrderedDict()
        self.photos = CastPhotos(session)
        self.latest = {}  # avatar -> recording reference, including a line whose JPEGs are still draining
        self.ready = threading.Condition(self.lock)
        self.interruptions = 0
        self.restarts = {}
        self.feedback = []
        self.viewers = set()
        self.queued = {}
        self.last_number = last_number
        self.last_completed = 0

    def reserve(self, count):
        """One sequence across the cast. Include lines still waiting for synthesis when a cut arrives."""
        with self.lock:
            first = self.last_number + 1
            self.last_number += count
            return range(first, first + count)

    def viewing(self, viewer, active, queued=0):
        """A socket holds the group silence timer only while its page has queued speech."""
        with self.lock:
            if active:
                self.viewers.add(viewer)
                self.queued[viewer] = queued if type(queued) is int and queued > 0 else 0
            elif viewer in self.viewers:
                self.viewers.remove(viewer)
                self.queued.pop(viewer, None)
                if not self.viewers:
                    self.session.user_typing()

    def buffer_full(self):
        # Check only at exchange boundaries, with the GPU released. Leave
        # several lines in reserve instead of draining the last audible one.
        with self.lock:
            return max(self.queued.values(), default=0) >= 8

    def register(self, run, entry, rate=SPEECH_RATE):
        aid = entry["avatar"]
        refs = [run.reference_files[i] for i in self.session.refs.get(aid, ()) if i in run.reference_files]
        readings = []
        # Keep offsets, never JPEGs or a linked history of earlier turns. For several queued
        # lines by one speaker the first discarded line identifies the exact rollback point.
        photo = dict(entry=entry, run=run.run_id, references=refs, look=self.session.looks.get(aid),
                     body=getattr(run, "avatar", {}).get("framing") == "body")
        if getattr(run, "avatar", {}).get("setup"):
            photo["setup"] = True
        if getattr(run, "reframe", False) and run.initial_look == photo["look"]:
            photo["settled"] = run.present_from - 1 / run.recorder.fps
        self.lines[entry["id"]] = dict(**photo, readings=readings, stream=run.stream_id, rate=rate,
                                       photo=photo, previous=self.latest.get(aid))
        self.latest[aid] = photo
        while len(self.lines) > self.session.transcript.maxlen:
            self.lines.popitem(last=False)
        return lambda seconds, text, chars: readings.append((seconds, text, chars))

    def silent(self, key):
        """A missing or empty voice result has no clip and will never get a recorder callback."""
        with self.ready:
            line = self.lines.get(key)
            if line and "cut" not in line:
                aid = line["entry"]["avatar"]
                if self.latest.get(aid) is line["photo"]:
                    self._revert(aid, line)
                    self.ready.notify_all()

    def _revert(self, aid, line):
        if line["previous"] is None:
            self.latest.pop(aid, None)
        else:
            self.latest[aid] = line["previous"]

    def generated(self, key, recorder, end):
        """Publish the last frame of the completed clip, independently of any connected page."""
        with self.lock:
            line = self.lines.get(key)
            if not line or "cut" in line:
                return
            photo = line["photo"]
            aid = line["entry"]["avatar"]

        def recorded(stamp):
            with self.ready:
                if "cut" in line:
                    return
                photo["stamp"] = stamp
                if self.latest.get(aid) is photo:
                    self.photos.update(photo, stamp)
                self.ready.notify_all()

        recorder.after_clip(end, recorded)

    def reference_photos(self, avatars, voices_only=False):
        """Wait only for the server recorder, never for speech playback."""
        session = self.session
        with self.ready:
            turn, cuts = session.user_turn, self.interruptions
            deadline = time.monotonic() + 3
            while True:
                if session.stopping.is_set() or session.user_turn != turn or self.interruptions != cuts:
                    return {"status": "interrupted", "note": "The scene was interrupted. Check the user's latest request before generating."}
                frames = [self.latest.get(avatar["id"]) for avatar in avatars]
                pending = next((p for p in frames if p and "stamp" not in p), None)
                if pending is None:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {"status": "error", "error": f"The latest frame of {pending['entry']['name']} is not recorded yet. Do not substitute an old photo."}
                self.ready.wait(min(remaining, .1))
            if voices_only:
                return self.photos.references(avatars, voices_only=True)
            for photo in frames:
                if photo and not self.photos.update(photo, photo["stamp"]):
                    return {"status": "error", "error": f"The latest frame of {photo['entry']['name']} is unavailable. Do not substitute an old photo."}
            return self.photos.references(avatars)

    def cancelled(self, key):
        return "cut" in self.lines.get(key, {})

    def trim(self, clip):
        """A clip can close on either side of the interrupt, on the generation thread."""
        line = self.lines.get(clip["id"])
        if not line or "cut" not in line:
            return True
        if not line["cut"]:
            return False
        if line.get("last_frame") is not None:
            clip["last_frame"] = min(clip["to"], line["last_frame"])
        clip.update(text=line["entry"]["text"], to=clip["from"] + line["cut"], interrupted=True)
        return True

    def take_feedback(self):
        with self.lock:
            reports, self.feedback = self.feedback, []
            return reports[0] if len(reports) == 1 else reports

    def partial(self, entry, played):
        line = self.lines[entry["id"]]
        return {"partial_line": entry["line_number"], "speaker": entry["name"],
                "heard": _heard(line, played, self.session.line_seconds.get(entry["id"]))}

    def take_restart(self, avatar):
        with self.lock:
            return self.restarts.pop(avatar, None)

    def matching_frame(self, avatar, look):
        """Return to the latest completed picture at this distance, only within the current look."""
        body = avatar.get("framing") == "body"
        with self.lock:
            for line in reversed(self.lines.values()):
                if line["entry"]["avatar"] != avatar["id"] or "cut" in line:
                    continue
                photo = line["photo"]
                if (photo["look"] or {}) != look:
                    return None
                if photo["body"] != body or "stamp" not in photo or photo.get("setup"):
                    continue
                # A wink, turn or costume transition can end mid-pose. Prefer the
                # quiet picture from setup or an ordinary reply in the same look.
                if "settled" in photo:
                    stamp = photo["settled"]
                    break
                if not photo["entry"].get("animation") and (line.get("previous") or {}).get("look") == photo["look"]:
                    stamp = photo["stamp"]
                    break
            else:
                return None
        return recorded_frame(self.session.session_dir / "recordings" / photo["run"], stamp)

    def interrupt(self, cursor):
        """The page supplies offsets only. Text, directions, recording paths and references come from this session."""
        session = self.session
        with self.ready:
            first = self.lines.get(cursor.line)
            if (not first or cursor.conversation != session.conversation_id or "cut" in first
                    or first["entry"]["line_number"] <= self.last_completed):
                return
            self.interruptions += 1
            self.ready.notify_all()
            if not session._speech_done.is_set():
                session._interrupt.set()
            report = {"discard_through": self.last_number}
            cutting = False
            streams = {}
            removed = []
            for key, line in self.lines.items():
                if "cut" in line:
                    continue
                entry = line["entry"]
                aid = entry["avatar"]
                cutting |= key == cursor.line
                if not cutting:
                    if session.line_seconds.get(key):
                        self.last_completed = entry["line_number"]
                    continue
                # All lines following the interrupted line were still queued, even on other speakers.
                active = key == cursor.line
                seconds = session.line_seconds.get(key)
                played = min(cursor.played, seconds if seconds is not None else cursor.played) if active else 0
                complete = played and seconds and played >= seconds
                frame = cursor.frames.get(aid)
                start = line.get("start")
                valid = (frame is not None and frame.stream == line["stream"]
                         and (start is None or seconds is None or frame.time <= start + seconds + .5))
                seen = active and valid and start is not None and frame.time >= start - .001
                if aid not in streams:
                    streams[aid] = line["stream"]
                    if seen:
                        self.latest[aid] = dict(line["photo"], stamp=frame.time)
                    elif complete:
                        self.latest[aid] = line["photo"]
                    else:
                        self._revert(aid, line)
                    run = session.runs.get(aid)
                    if run is not None:  # also one started since this line: the page has left the stream it was showing
                        run.feed.clear()
                        run.feed.rest()
                        folder = session.session_dir / "recordings" / line["run"]
                        # A queued speaker's next line has not been shown. If its canvas
                        # has no cursor, use the same previous clip as the gallery.
                        visible = self.latest.get(aid)
                        jpeg = recorded_frame(folder, frame.time) if valid and (seen or start is None or frame.time < start) else None
                        if jpeg is None and visible and "stamp" in visible:
                            jpeg = recorded_frame(session.session_dir / "recordings" / visible["run"], visible["stamp"])
                        refs = visible["references"] if visible else run.look
                        self.restarts[aid] = {"frame": jpeg, "references": refs}
                        look = visible["look"] if visible else run.initial_look
                        if look != session.looks.get(aid):
                            if look is None:
                                session.looks.pop(aid, None)
                            else:
                                session.looks[aid] = look
                            session.store.save_looks(session.conversation_id, session.looks)
                if seen:
                    line["last_frame"] = frame.time
                    report["video_seconds"] = round(max(0., frame.time - start), 3)
                if complete:
                    self.last_completed = entry["line_number"]
                    continue
                shown = entry["text"][:cursor.chars] if active else ""
                if played:
                    report.update(self.partial(entry, played), audio_seconds=round(played, 3))
                    entry["heard"] = report["heard"]
                line["cut"] = played
                removed.append(key)
                session.cut_line(entry, (shown.rstrip() or "…") if played else "")
                if played:
                    session.line_seconds[key] = played
                else:
                    session.line_seconds.pop(key, None)
                clip = next((clip for clip in session.clips if clip["id"] == key), None)
                if clip:
                    if not self.trim(clip):
                        session.clips.remove(clip)
                        clip = None
                    session.store.update_entry(session.conversation_id, "clips.jsonl", key, clip)
            # A cut can follow generation by several seconds. Supersede even a newer
            # gallery entry and invalidate any still-pending recorder callback above.
            for aid in streams:
                photo = self.latest.get(aid)
                if photo is None:
                    self.photos.reset(aid)
                elif "stamp" in photo:
                    self.photos.update(photo, photo["stamp"])
            report["last_completed_line"] = self.last_completed
            start = first["entry"]["line_number"] + int(bool(cursor.played))
            if start <= self.last_number:
                report["discard_from"] = start
            self.feedback.append(report)
            session.service.publish({"type": "playback_cut", "streams": streams, "lines": removed,
                                     "clips": session.clips[-200:]})
