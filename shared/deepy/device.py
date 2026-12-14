# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The CUDA device of the local Deepy / Prompt Enhancer model.

WanGP normally runs its local LLM on the process' current CUDA device, which is the media GPU. ``--deepy-gpu`` moves only the
local assistant's work to another visible card: the Deepy worker thread, Prompt Enhancer loading/inference and agent visual queries
enter a device context, so the many ``torch.cuda.current_device()`` calls in the LM engine resolve to that card while media
generation keeps its own GPU.
"""
from __future__ import annotations

import contextlib
import functools

import torch

_index: int | None = None


def normalize(value) -> int | None:
    """Parse ``--deepy-gpu``: ``""``/``-1``/``none``/``auto`` mean the current device, or ``0``, ``cuda:1``..."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text in ("-1", "none", "auto"):
        return None
    if text.startswith("cuda:"):
        text = text.split(":", 1)[1]
    if not text.isdigit():
        raise ValueError(f"--deepy-gpu expects a CUDA device index (for example 1 or cuda:1), got {value!r}")
    return int(text)


def configure(value=None) -> int | None:
    """Select the local Deepy device for this process. Returns its index, or None for the process' current device."""
    global _index
    index = normalize(value)
    if index is None:
        _index = None
        return None
    if not torch.cuda.is_available():
        raise ValueError("--deepy-gpu requires CUDA")
    count = torch.cuda.device_count()
    if index >= count:
        raise ValueError(f"--deepy-gpu {index} is not visible: this process sees {count} CUDA device(s) (0..{count - 1})")
    _index = index
    print(f"[Deepy] Local Deepy / Prompt Enhancer model on cuda:{index}")
    return index


def index() -> int | None:
    return _index


def cuda_index(default: int | None = None) -> int | None:
    """The selected Deepy card, or ``default`` when Deepy uses the process' current device."""
    return default if _index is None else _index


def set_current() -> None:
    """Make the selected device current for this thread (and its future work), e.g. the dedicated Deepy worker thread."""
    if _index is not None and torch.cuda.is_available():
        torch.cuda.set_device(_index)


@contextlib.contextmanager
def context():
    """Run a call on the selected device and restore the caller's device on exit."""
    if _index is None or not torch.cuda.is_available():
        yield
        return
    previous = torch.cuda.current_device()
    if previous != _index:
        torch.cuda.set_device(_index)
    try:
        yield
    finally:
        if previous != _index:
            torch.cuda.set_device(previous)


def on_device(fn):
    """Decorator for the local assistant entry points: the call runs on the selected device, then the caller's device is restored."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with context():
            return fn(*args, **kwargs)

    return wrapper
