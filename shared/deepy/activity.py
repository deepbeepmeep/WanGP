# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""What a Deepy request is doing, for the activity bar of an app (shared/gradio/activity_bar.js)."""
import re
import time

ACTIONS = {
    "gen_image": "Generating an image", "edit_image": "Editing an image",
    "gen_video": "Generating a video", "edit_video": "Editing a video",
    "gen_song": "Creating music", "gen_speech": "Generating speech",
    "gen_speech_from_description": "Creating a voice", "gen_audio": "Generating audio",
    "web_search": "Searching the internet", "web_read": "Reading a web page",
    "transcribe": "Transcribing audio", "postprocess": "Processing media",
}
ENDED = ("done", "cancelled", "error", "turn")


def action(tool, names=ACTIONS, other="Working"):
    name = tool.get("name", "").removeprefix("wangp_")
    if name == "generate":
        name = tool.get("task") or ""
        if name not in names:
            match = re.match(r"Generate (Image|Video|Audio|Speech|Music)\b", tool.get("label", ""), re.I)
            if match:
                name = "gen_" + match[1].lower().replace("music", "song")
    if name.startswith("gen_video_"):
        name = "gen_video"
    if name == "gen_speech_from_sample":
        name = "gen_speech"
    return names.get(name, other)


def percent(value):
    if isinstance(value, dict):
        value = 100 * value.get("done", 0) / value["total"] if value.get("total") else None
    if isinstance(value, (int, float)):
        return max(0, min(100, round(value)))


class Activity:
    """The on_activity callback of one request. It calls show(text, progress, detail) when what it is doing changes; progress is a percentage, None when unknown."""
    def __init__(self, show, task=""):
        self.show = show
        self.task = task
        self.tools = {}
        self.meter = None
        self.due = 0

    def action(self, tool):
        return action(tool, other=tool.get("label") or "Working")

    def __call__(self, event):
        kind, data = event.kind, event.data
        if kind in ENDED:
            self.tools.clear()
            self.meter = None
            self.show("", None, "")
        elif kind in ("queued", "started"):
            self.show("Waiting" if kind == "queued" else "Getting ready", None, "")
        elif kind == "tool":
            # Deepy repeats the running tool on each status update. The generation
            # callback owns its meter until the tool changes or completes.
            previous = next(reversed(self.tools), None)
            if data["status"] == "running":
                self.tools[data["id"]] = self.action(data)
            else:
                self.tools.pop(data["id"], None)
            if previous != next(reversed(self.tools), None):
                self.meter = None
                self.due = 0
                self.show(next(reversed(self.tools.values()), ""), None, "")
        elif kind == "progress":
            self.on_progress(data)
        elif kind == "status":
            phase = data.get("kind")
            label = {"thinking": "Thinking", "loading": "Loading", "starting": "Getting ready",
                     "generating": "Writing"}.get(phase, "Working")
            if self.tools and self.meter is not None:
                return
            self.show(next(reversed(self.tools.values()), label), percent(data.get("progress")), "")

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
        self.show(label, progress, " · ".join(filter(None, (phase, step))))
