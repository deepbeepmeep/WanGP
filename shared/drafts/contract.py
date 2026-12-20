# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Public data only. Never expose checkpoint paths, settings or tensors here."""
from dataclasses import dataclass
from enum import Enum
import re


class DraftError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(f"{code}: {message}")


def error_code(error):
    match = re.search(r"\b(draft_[a-z_]+):", str(error))
    return match.group(1) if match else None


@dataclass(frozen=True)
class DraftInfo:
    id: str
    status: str
    model_type: str
    preview_resolution: str
    target_resolution: str
    created_at: float
    expires_at: float | None
    cache_bytes: int
    pinned: bool
    can_finalize: bool
    preview_path: str | None = None
    final_paths: tuple = ()
    code: str | None = None


class Mode(str, Enum):
    SINGLE = "one_phase"
    TWO = "two_phases"
    CREATE = "create"
    FINALIZE = "finalize"
    PREVIEW = "preview"


@dataclass(frozen=True)
class Plan:
    mode: Mode
    model_type: str
    target_resolution: str
    preview_resolution: str
    frames: int
    fps: float
    eligible: bool = True
    reason: str = ""
