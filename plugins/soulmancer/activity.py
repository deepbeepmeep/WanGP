# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Presentation of plugin activity. Keep model names, tool arguments and replies out of the stage."""
import re
import time

_ACTIONS = {
    "gen_image": "Generating an image", "edit_image": "Editing an image",
    "gen_video": "Generating a video", "edit_video": "Editing a video",
    "gen_song": "Creating music", "gen_speech": "Generating speech",
    "gen_speech_from_description": "Creating a voice", "gen_audio": "Generating audio",
    "web_search": "Searching the internet", "web_read": "Reading a web page",
    "transcribe": "Transcribing audio", "postprocess": "Processing media",
    "soulmancer_show": "Changing the scene", "soulmancer_photos": "Looking at pictures",
    "soulmancer_say": "", "soulmancer_listen": "", "soulmancer_table": "",
}


def action(tool):
    name = tool.get("name", "").removeprefix("wangp_")
    if name == "generate":
        name = tool.get("task") or ""
        if name not in _ACTIONS:
            match = re.match(r"Generate (Image|Video|Audio|Speech|Music)\b", tool.get("label", ""), re.I)
            if match:
                name = "gen_" + match[1].lower().replace("music", "song")
    if name.startswith("gen_video_"):
        name = "gen_video"
    if name == "gen_speech_from_sample":
        name = "gen_speech"
    return _ACTIONS.get(name, "Working")


def percent(value):
    if isinstance(value, dict):
        value = 100 * value.get("done", 0) / value["total"] if value.get("total") else None
    if isinstance(value, (int, float)):
        return max(0, min(100, round(value)))


class Activity:
    """One listener per request, including held jobs and Theater turns."""
    def __init__(self, session, task=""):
        self.session = session
        self.task = task
        self.tools = {}
        self.meter = None
        self.due = 0

    def __call__(self, event):
        kind, data = event.kind, event.data
        if kind in ("done", "cancelled", "error", "turn"):
            self.tools.clear()
            self.meter = None
            self.session.deepy_status()
            if self.session.show_deepy_tab:
                self.session.service.publish({"type": "deepy_finished", "conversation": self.session.conversation_id})
        elif kind in ("queued", "started"):
            self.session.deepy_status("Waiting" if kind == "queued" else "Getting ready")
        elif kind == "tool":
            # Deepy repeats the running tool on each status update. The generation
            # callback owns its meter until the tool changes or completes.
            previous = next(reversed(self.tools), None)
            if data["status"] == "running":
                self.tools[data["id"]] = action(data)
            else:
                self.tools.pop(data["id"], None)
            if previous != next(reversed(self.tools), None):
                self.meter = None
                self.due = 0
                self.session.deepy_status(next(reversed(self.tools.values()), ""))
        elif kind == "stats" and data and data.get("text"):
            self.session.live_stats = data["text"]
            self.session.service.publish({"type": "deepy_stats", "text": self.session.live_stats})
        elif kind == "progress":
            self.on_progress(data)
        elif kind == "status":
            phase = data.get("kind")
            label = {"thinking": "Thinking", "loading": "Loading", "starting": "Getting ready",
                     "generating": "Writing"}.get(phase, "Working")
            if self.tools and self.meter is not None:
                return
            self.session.deepy_status(next(reversed(self.tools.values()), label), percent(data.get("progress")))

    def on_progress(self, update):
        # Use the same denominator for the step label, the percentage and the fill.
        # update.progress is a whole-job estimate, even for an uncounted phase.
        progress = percent({"done": update.current_step or 0, "total": update.total_steps})
        now = time.monotonic()
        if self.meter == update.phase and (progress is None or now < self.due and progress != 100):
            # A status-only event can follow a counted step in the same phase.
            return
        self.meter = update.phase
        self.due = now + .34
        label = self.task or next(reversed(self.tools.values()), "Working")
        step = f"{update.current_step or 0}/{update.total_steps}" if update.total_steps else ""
        phase = {"loading_model": "Loading", "encoding_text": "Encoding", "decoding": "Decoding",
                 "saving": "Saving"}.get(update.phase, "")
        self.session.deepy_status(label, progress, " · ".join(filter(None, (phase, step))))


def chat_history(store, conversation, writer="", after=0):
    from shared.deepy.plugin_jobs import read_chat_updates
    folder = store.conversation_dir(conversation)
    if not (folder / "conversation.json").is_file():
        raise ValueError("This conversation is unavailable.")
    choices = []
    directory = store.deepy_dir(conversation)
    if (folder / "writing").is_dir():
        # Legacy performances kept one journal per step. Preserve access to those archives.
        root = folder / "writing"
        choices = sorted((p.name for p in root.iterdir() if p.is_dir()), reverse=True) if root.exists() else []
        if writer and writer not in choices:
            raise ValueError("This writing step is unavailable.")
        if not (directory / "session.json").is_file() and choices:
            writer = writer or choices[0]
        if writer:
            directory = root / writer
    updates = read_chat_updates(directory, max(0, after), download_roots=[folder, store.media])
    return dict(updates, writer=writer, choices=choices)
