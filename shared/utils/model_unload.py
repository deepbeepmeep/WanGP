# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import threading
from contextlib import contextmanager


_lock = threading.RLock()
_held = threading.local()


@contextmanager
def model_unload_guard():
    with _lock:
        _held.depth = getattr(_held, "depth", 0) + 1
        try:
            yield
        finally:
            _held.depth -= 1


def guard_held():
    """Whether this thread loads or unloads models (inside model_unload_guard): it must not pause there for another GPU user (Deepy), which
    would wait for the guard to load its own model."""
    return getattr(_held, "depth", 0) > 0


def wait_for_model_unload():
    with _lock:
        pass
