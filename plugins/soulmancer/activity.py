# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Presentation of plugin activity. Keep model names, tool arguments and replies out of the stage."""
from shared.deepy import activity

_ACTIONS = {**activity.ACTIONS, "soulmancer_show": "Changing the scene", "soulmancer_photos": "Looking at pictures",
            "soulmancer_say": "", "soulmancer_listen": "", "soulmancer_table": ""}


def action(tool):
    return activity.action(tool, _ACTIONS)


class Activity(activity.Activity):
    """One listener per request, including held jobs and Theater turns."""
    def __init__(self, session, task=""):
        super().__init__(session.deepy_status, task)
        self.session = session

    def action(self, tool):
        return action(tool)

    def __call__(self, event):
        super().__call__(event)
        if event.kind in activity.ENDED and self.session.show_deepy_tab:
            self.session.service.publish({"type": "deepy_finished", "conversation": self.session.conversation_id})
        elif event.kind == "stats" and event.data and event.data.get("text"):
            self.session.live_stats = event.data["text"]
            self.session.service.publish({"type": "deepy_stats", "text": self.session.live_stats})


def writing_steps(folder):
    """Legacy performances saved a separate conversation for each writing step."""
    root = folder / "writing"
    return sorted((p.name for p in root.iterdir() if p.is_dir()), reverse=True) if root.is_dir() else []


def chat_history(store, conversation, writer="", after=0):
    from shared.deepy.plugin_jobs import read_chat_updates
    folder = store.conversation_dir(conversation)
    if not (folder / "conversation.json").is_file():
        raise ValueError("This conversation is unavailable.")
    choices = writing_steps(folder)
    directory = store.deepy_dir(conversation)
    if writer and writer not in choices:
        raise ValueError("This writing step is unavailable.")
    if not (directory / "session.json").is_file() and choices:
        writer = writer or choices[0]
    if writer:
        directory = folder / "writing" / writer
    updates = read_chat_updates(directory, max(0, after), download_roots=[folder, store.media])
    return dict(updates, writer=writer, choices=choices)
