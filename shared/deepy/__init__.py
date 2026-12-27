# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from __future__ import annotations

import re
from pathlib import Path

from . import debug_bootstrap as _debug_bootstrap


_debug_bootstrap.bootstrap_deepy_debug()


_DEEPY_DIR = Path(__file__).resolve().parent
ZERO_SYSTEM_PROMPT_PATH = _DEEPY_DIR / "zero_system_prompt.txt"
PRIME_SYSTEM_PROMPT_PATH = _DEEPY_DIR / "prime_system_prompt.txt"
DEFAULT_COMPACTION_PROMPT_PATH = _DEEPY_DIR / "default_compaction_prompt.txt"


def load_zero_system_prompt() -> str:
    try:
        return ZERO_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Deepy Zero system prompt file not found: {ZERO_SYSTEM_PROMPT_PATH}") from exc


ZERO_SYSTEM_PROMPT = load_zero_system_prompt()


# Paragraphs of the Prime system prompt tagged with this prefix are Prime's own; the others are WanGP's agent instructions, shared with external MCP clients.
_PRIME_ONLY = "[Prime only] "


def _prime_sections() -> list[str]:
    try:
        text = PRIME_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Deepy Prime system prompt file not found: {PRIME_SYSTEM_PROMPT_PATH}") from exc
    # Even sections are always present. Odd sections move to the skill only when requested.
    sections = re.split(r"\[Generation\](.*?)\[/Generation\]", text, flags=re.DOTALL)
    if any("[Generation]" in s or "[/Generation]" in s for s in sections):
        raise ValueError(f"Unpaired generation instructions in {PRIME_SYSTEM_PROMPT_PATH}")
    return sections


def _read_prime_system_prompt() -> str:
    return "".join(_prime_sections())


def load_prime_system_prompt() -> str:
    return _read_prime_system_prompt().replace(_PRIME_ONLY, "")


def load_agent_instructions() -> str:
    """WanGP's tool-calling and model choice rules for external MCP agents: the Prime system prompt without its Prime-only paragraphs."""
    return "\n\n".join(paragraph for paragraph in _read_prime_system_prompt().split("\n\n") if not paragraph.startswith(_PRIME_ONLY))


_sections = _prime_sections()
PRIME_SYSTEM_PROMPT = "".join(_sections).replace(_PRIME_ONLY, "")
GENERATION_SKILL_URI = "wangp://skills/media-generation"
PRIME_GENERATION_GUIDE = "\n\n".join(s.strip().replace(_PRIME_ONLY, "") for s in _sections[1::2])
PRIME_CHAT_PROMPT = re.sub(r"\n{3,}", "\n\n", "".join(_sections[::2]).replace(_PRIME_ONLY, "")).strip() + (
    f'\n\nBefore writing or enhancing a media prompt, choosing a model or template, generating, editing or postprocessing media, call mcp_resource(uri="{GENERATION_SKILL_URI}") '
    'alone unless already in context. Wait for its result and follow next_call until complete. '
    'For a prompt alone, read prompt_infos for the selected model before drafting. '
    'Call the listed functions such as wangp_templates and wangp_generate directly, never as wangp_toolbox actions. '
    "Ordinary chat and the plugin's own live controls need no skill."
)


def load_default_compaction_prompt() -> str:
    try:
        return DEFAULT_COMPACTION_PROMPT_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Deepy default compaction prompt file not found: {DEFAULT_COMPACTION_PROMPT_PATH}") from exc


DEFAULT_COMPACTION_PROMPT = load_default_compaction_prompt()


def __getattr__(name: str):
    if name in {"DEBUG_DEEPY_ENABLED", "DEBUG_DEEPY_LOG_PATH"}:
        return getattr(_debug_bootstrap, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEBUG_DEEPY_ENABLED",
    "DEBUG_DEEPY_LOG_PATH",
    "DEFAULT_COMPACTION_PROMPT",
    "DEFAULT_COMPACTION_PROMPT_PATH",
    "ZERO_SYSTEM_PROMPT",
    "ZERO_SYSTEM_PROMPT_PATH",
    "PRIME_SYSTEM_PROMPT",
    "PRIME_CHAT_PROMPT",
    "PRIME_GENERATION_GUIDE",
    "GENERATION_SKILL_URI",
    "PRIME_SYSTEM_PROMPT_PATH",
    "load_default_compaction_prompt",
    "load_zero_system_prompt",
    "load_prime_system_prompt",
]
