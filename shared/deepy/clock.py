# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The date and time Deepy Prime is told. Never in the system prompt: a prefix that changes is read again whole."""
from datetime import datetime
from zoneinfo import ZoneInfo

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
NOTE_INTERVAL = 3600  # seconds


def now(zone=""):
    return datetime.now(ZoneInfo(zone)) if zone else datetime.now().astimezone()


def text(when):
    offset = when.strftime("%z")
    return f"{DAYS[when.weekday()]} {when.day} {MONTHS[when.month - 1]} {when.year}, {when:%H:%M} (UTC{offset[:3]}:{offset[3:5]})"


def _enabled(session):  # the user's own chat, and the plugin jobs that ask for it: run(local_time=...)
    return session.prime_toolbox is not None and (not session.plugin_agent_id or bool(session.plugin_local_time))


def _session_now(session):
    return now(session.plugin_local_time if isinstance(session.plugin_local_time, str) else "")


def note(session):
    """The line that goes with a request: at the start, on resuming, for a summon or event, and when the last one is old."""
    if not _enabled(session):
        return ""
    when, last, turn = _session_now(session), session.clock_note_at, session.current_turn or {}
    if last is not None and not (turn.get("generation_notification") or turn.get("event_report")) and when.date() == last.date() and (when - last).total_seconds() < NOTE_INTERVAL:
        return ""
    session.clock_note_at = when
    return f"Local time: {text(when)}."


def compaction_line(session):
    return f"\n\nLocal time at this summary: {text(_session_now(session))}." if _enabled(session) else ""
