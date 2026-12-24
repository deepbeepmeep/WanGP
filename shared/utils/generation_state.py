# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Notify the shared UI stream after generation control state changes."""
from contextlib import contextmanager
import threading
import time


_clock_lock = threading.Lock()


def generation_clock(gen):
    """Monotonic seconds of active media work. Only differences within one gen are meaningful."""
    excluded, frozen, _ = gen.get("_media_clock", (0.0, None, 0))
    return (time.monotonic() if frozen is None else frozen) - excluded


def generation_clock_paused(gen):
    return gen.get("_media_clock", (0.0, None, 0))[2] > 0


@contextmanager
def paused_generation_clock(gen):
    # A pause can pass through several GPU owners. Count overlapping holds once,
    # including the transfers needed to hand off and restore the media worker.
    with _clock_lock:
        excluded, frozen, depth = gen.get("_media_clock", (0.0, None, 0))
        gen["_media_clock"] = (excluded, time.monotonic() if frozen is None else frozen, depth + 1)
    try:
        yield
    finally:
        with _clock_lock:
            excluded, frozen, depth = gen["_media_clock"]
            if depth == 1:
                excluded += time.monotonic() - frozen
                frozen = None
            gen["_media_clock"] = (excluded, frozen, depth - 1)


def generation_state_changed(gen):
    callback = gen.get('state_change_callback')
    if callback is not None:
        callback()


def set_generation_state(gen, **values):
    changed = any(gen.get(key) != value for key, value in values.items())
    gen.update(values)
    if changed:
        generation_state_changed(gen)


def pause_state(gen):
    status = gen.get('process_status') or ''
    return (status == 'request:pause' or status.startswith('request:deepy_pause_'),
            status == 'process:pause' or status.startswith('process:deepy_pause_'))
