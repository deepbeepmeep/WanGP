# Adapted from ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash, Apache-2.0, see LICENSE-APACHE-2.0.txt).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Composition sources, score validation and optional transcription assets."""
from pathlib import Path
import json
import re

SOURCES = {"0": "Generate ABC Score", "2": "Direct Generation", "1": "Use ABC Score", "A": "Use Score from Audio"}


def score_assets():
    from ..yue2.yue2_handler import REPO_ID, SCORING_CHECKPOINT
    return {"repoId": REPO_ID, "sourceFolderList": ["sheetsage2"], "fileList": [[SCORING_CHECKPOINT]]}


def resolve_source(flags):
    source = str(flags or "0").replace("N", "").replace("V", "") or "0"
    if source not in SOURCES:
        raise ValueError("Choose one composition source.")
    return source


def plan_fields(style, mode, settings, maximum):
    """Values written into the LM's plan. Unspecified fields remain model choices."""
    if mode not in (0, 1):
        raise ValueError("Choose Refine Music Style or Keep Music Style.")
    fields = {}
    if mode == 1:
        # A quoted YAML scalar preserves punctuation, line breaks and literal numbers.
        fields["caption"] = json.dumps(style, ensure_ascii=False)
    settings = settings or {}
    for key, title, low, high in (("bpm", "BPM", .08, 300), ("target_duration", "Target Duration", .08, 600)):
        raw = settings.get(key)
        if raw is None or not str(raw).strip():
            continue
        try:
            number = float(raw)
        except (ValueError, TypeError):
            raise ValueError(f"{title} must be a number.") from None
        if not low <= number <= high:
            raise ValueError(f"Choose {title} between {low} and {high}, or leave it blank for automatic planning.")
        if key == "target_duration":
            fields["duration"] = format(min(number, maximum), ".15g")
        else:
            fields[key] = format(number, ".15g")
    key = str(settings.get("keyscale") or "").strip()
    if key:
        from ..ace_step_handler import _normalize_keyscale_value
        normalized, error = _normalize_keyscale_value(key)
        if error:
            raise ValueError(error)
        if normalized:
            fields["keyscale"] = normalized.replace("b", "♭")
    meter = str(settings.get("timesignature") or "").strip()
    if meter:
        match = re.fullmatch(r"([1-9]\d?)(?:/(?:1|2|4|8|16|32))?", meter)
        if not match:
            raise ValueError("Enter the meter as a numerator or time signature, for example 3 or 6/8.")
        fields["timesignature"] = match[1]
    return fields


def validate_request(source, lyrics, style, duration, steps, path, audio):
    if not style.strip():
        raise ValueError("Enter a musical description in Music Style.")
    if len(lyrics) + len(style) > 4096:
        raise ValueError("Keep Lyrics and Music Style within 4096 characters combined.")
    if not 1 <= duration <= 600:
        raise ValueError("Choose a maximum duration between 1 and 600 seconds.")
    if steps < 2:
        raise ValueError("ACE Music needs at least two acoustic steps.")
    if source == "1" and not path:
        raise ValueError("Select an ABC score.")
    if source == "A" and not audio:
        raise ValueError("Select source audio to transcribe.")


def completed_abc_prefix(text):
    """Recover only through the last emitted measure separator."""
    header = re.search(r"^K:[^\n]*\n", text, re.M)
    if header is None:
        return ""
    body = text[header.end() :]
    # Comments and quoted chord names can contain bar characters.
    excluded = re.compile(r'^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*', re.M)
    notation = excluded.sub(lambda match: " " * len(match[0]), body)
    boundary = None
    for match in re.finditer(r"\|(?:\||\]|:)?|:\|", notation):
        boundary = match.end()
    if boundary is None or not re.search(r"[A-Ga-gzZ]", notation[:boundary]):
        return ""
    return text[: header.end() + boundary]


def read_score(path):
    path = Path(path)
    if path.suffix.lower() != ".abc":
        raise ValueError("Select a UTF-8 .abc file.")
    try:
        text = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as exc:
        raise ValueError("Could not read the ABC score as UTF-8.") from exc
    complete = completed_abc_prefix(text)
    if not complete:
        raise ValueError("The ABC score needs a K: key header and at least one complete measure.")
    return complete
