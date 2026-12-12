# Adapted from ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash, Apache-2.0, see LICENSE-APACHE-2.0.txt).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Byte-stable prompt format and music-token handoff of the language model."""

from __future__ import annotations

import math
import re
from typing import Any

import yaml
import torch
from tokenizers import Tokenizer
from tqdm import tqdm
from shared.utils.phase_progress import GenerationAborted, PhaseProgress, set_phase_status
from .conditions import Condition
from .lm import CONTEXT
from .sources import completed_abc_prefix


def usable_caption(value: Any) -> str | None:
    """Accept text conditions only; missing CoT captions are optional metadata."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text if text and text.casefold() not in {"n/a", "none", "null"} else None


SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
MUSIC_TOKEN_RATE_HZ = 25
# Initial estimates only. LMGP can grow the cache for denser notation.
ABC_HEADER_TOKENS = 64
ABC_TOKENS_PER_SECOND = 10
ABC_TOKENS_PER_BEAT = 4
MUSIC_TOKEN_VOCAB = 32_768
MIN_AUTOMATIC_DURATION_SECONDS = 30
MAX_DURATION_SECONDS = 600
COT_RETRY_SEED_STRIDE = 1_000_003


def abc_cache_tokens(duration, bpm):
    """Allow for faster scores without raising the reservation for slower songs."""
    rate = ABC_TOKENS_PER_SECOND
    try:
        tempo = float(bpm)
    except (TypeError, ValueError, OverflowError):
        tempo = 0
    if 0 < tempo <= 300:
        rate = max(rate, tempo * ABC_TOKENS_PER_BEAT / 60)
    return ABC_HEADER_TOKENS + math.ceil(duration * rate)


def is_instrumental_lyric(value: Any) -> bool:
    text = str(value or "")
    if not text.strip():
        return True
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.fullmatch(r"\[\s*\*\s*\]", stripped):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", stripped):
            continue
        return False
    return True


def prepare_user_prompt(caption: str, lyrics: str) -> str:
    caption = caption.strip()
    if not caption:
        raise ValueError("LM caption cannot be empty")
    normalized_lyrics = lyrics.replace("\r\n", "\n").replace("\r", "\n")
    normalized_lyrics = "\n".join(line.strip() for line in normalized_lyrics.splitlines())
    if is_instrumental_lyric(normalized_lyrics):
        normalized_lyrics = "[Instrumental]"
    return f"# Caption\n{caption}\n\n# Lyric\n{normalized_lyrics}\n"[:4096]


def build_chat_prompt(user_prompt: str, *, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Serialize without the tokenizer's default completed empty think block.

    The training template (Swift qwen3_5) strips trailing whitespace from the system message, so the
    trained prompt reads "...conditions:<|im_end|>"; the system prompt is stripped here the same way.
    """

    return (
        f"<|im_start|>system\n{system_prompt.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def extract_cot(text: str) -> tuple[str, bool]:
    marker = "</think>"
    if marker in text:
        return text.split(marker, 1)[0] + marker, True
    return text, False


def parse_cot_metadata(cot_text: str) -> dict[str, Any]:
    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    try:
        parsed = yaml.safe_load(body)
    except Exception as error:
        raise ValueError(f"CoT is not valid YAML: {error}") from error
    if not isinstance(parsed, dict):
        raise TypeError(f"CoT YAML must be a mapping, got {type(parsed).__name__}")
    result: dict[str, Any] = {}
    for key in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        value = parsed.get(key)
        if key == "caption":
            value = usable_caption(value)
        if value in (None, "", "N/A"):
            continue
        if key == "timesignature":
            value = str(value)
        result[key] = value
    return result


def replace_cot_field(cot_text: str, key: str, value: str) -> str:
    """Change only one YAML value of the plan, or add the field when the plan has none.

    Preserve caption wrapping, key order, whitespace, and the trained think boundary.
    """

    start = cot_text.index("<think>") + len("<think>")
    end = cot_text.index("</think>", start)
    body = cot_text[start:end]
    node = yaml.compose(body)
    if not isinstance(node, yaml.MappingNode):
        raise TypeError("CoT YAML must be a mapping")
    matches = [v for k, v in node.value if k.value == key]
    if len(matches) > 1:
        raise ValueError(f"CoT YAML has duplicate {key} fields")
    if matches:
        field = matches[0]
        return cot_text[: start + field.start_mark.index] + value + cot_text[start + field.end_mark.index :]
    return cot_text[:end].rstrip() + f"\n{key}: {value}\n" + cot_text[end:]


PLAN_FIELDS = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")


def given_plan_prefix(text, given):
    """Where the plan written so far departs from the given field values.

    ``text`` is the plan as written (``<think>`` onwards), ``given`` maps plan fields to the
    text of their given value. Returns the plan cut at the first given field that is missing
    or written differently, with that field written as given, for the model to go on from;
    None when every given field reads as given.
    """
    fields = [(m.start(), m.group(1), m.group(2).strip()) for m in re.finditer(r"(?m)^([a-z_]+):(.*)$", text)]
    for key in PLAN_FIELDS:
        if key not in given:
            continue
        written = next((f for f in fields if f[1] == key), None)
        if written is not None and written[2] == given[key]:
            continue
        if written is not None:
            cut = written[0]
        else:
            # A missing field goes before the first field that follows it in the plan.
            later = [f[0] for f in fields if f[1] in PLAN_FIELDS and PLAN_FIELDS.index(f[1]) > PLAN_FIELDS.index(key)]
            cut = min(later) if later else text.index("</think>")
        return text[:cut] + f"{key}: {given[key]}\n"
    return None


def score_metas(abc: str) -> dict:
    """Key, metre and tempo of an ABC score, written the way the plan writes them.

    The plan spells keys as "B♭ major" or "F# minor", gives the metre as its numerator and the
    tempo in quarter notes per minute. A header the plan has no spelling for is left out.
    """
    metas = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo and int(tempo[2]):
        bpm = float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2])
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas



EOS, IM_END, PLAN_END, MUSIC_START = 248044, 248046, 248069, 248077


class Tokens:
    eos_token_id = EOS

    def __init__(self, path):
        self.tokenizer = Tokenizer.from_file(str(path))

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def filter_logits(logits, history, stage, temperature, top_k, top_p, penalty, window):
    scores = logits.to(dtype=torch.float32, copy=True)
    if stage == "abc":
        scores[:, EOS:] = -torch.inf
    elif stage == "music":
        scores[:, :EOS] = -torch.inf
        scores[:, EOS + 1] = -torch.inf
        scores[:, IM_END + 1:MUSIC_START] = -torch.inf
        scores[:, MUSIC_START + MUSIC_TOKEN_VOCAB:] = -torch.inf
    if history and window and penalty != 1:
        counts = {}
        for token in history[-window:]:
            counts[token] = counts.get(token, 0) + 1
        ids = torch.tensor(list(counts), device=scores.device)
        factors = torch.tensor([penalty ** n for n in counts.values()], device=scores.device, dtype=torch.float32)
        values = scores.index_select(1, ids)
        scores.index_copy_(1, ids, torch.where(values < 0, values * factors, values / factors))
    scores.div_(max(float(temperature), 1e-5))
    k = min(int(top_k), scores.size(-1)) if top_k > 0 else scores.size(-1)
    values, indices = scores.topk(k)
    if 0 < top_p < 1:
        probs = values.softmax(-1)
        values.masked_fill_(probs.cumsum(-1) - probs >= top_p, -torch.inf)
    scores.fill_(-torch.inf).scatter_(1, indices, values)
    if stage == "music":
        # The shared engine has a single EOS. Merge the two stop probabilities after truncation.
        scores[:, EOS] = torch.logaddexp(scores[:, EOS], scores[:, IM_END])
        scores[:, IM_END] = -torch.inf
    return scores


class Composer:
    def __init__(self, engine, tokenizer, abort, early_stop):
        self.engine = engine
        self.tokens = tokenizer
        self.abort = abort
        self.early_stop = early_stop

    def sample(self, stage, text, limit, seed, recipe, *, initial_tokens=512):
        prefix = self.tokens.encode(text)
        if len(prefix) + limit > CONTEXT:
            raise ValueError("ACE Music context exceeded. Shorten the score, lyrics or maximum duration.")
        title = {"plan": "Planning Song", "abc": "Composing ABC Score", "music": "Generating Audio Tokens"}[stage]
        end = PLAN_END if stage == "plan" else EOS
        set_phase_status(title)

        def process(logits, history):
            if stage == "abc" and "</abc>" in self.tokens.decode(history[-10:]):
                result = torch.full_like(logits, -torch.inf)
                result[:, end] = 0
                return result
            return filter_logits(logits, history, stage, *recipe)

        with PhaseProgress(limit, title, "tokens") as progress:
            try:
                # LMGP adds the actual prefix and rounds to pages. The generation
                # limit stays independent of the estimate used to avoid live copies.
                return self.engine.generate_tokens(
                    prefix, end_token=end, max_tokens=limit, seed=seed, logits_processor=process,
                    callback=lambda **_: progress.advance(), abort_fn=self.abort, progress_label=title,
                    stop_fn=self.early_stop if stage == "music" else None, stop_min_tokens=2,
                    initial_cache_tokens=min(limit, initial_tokens))
            except InterruptedError:
                if self.abort():
                    raise GenerationAborted
                raise

    def plan(self, chat, score, maximum, seed, fields):
        given = {k: str(v) for k, v in score_metas(score).items()}
        given.update(fields)
        prefix = ""
        for key in PLAN_FIELDS:
            if key not in given:
                break
            prefix += f"{key}: {given[key]}\n"
        for attempt in range(5):
            forced = "<think>\n" + prefix if prefix else ""
            for _ in range(len(given) + 1):
                ids, truncated = self.sample("plan", chat + forced, 1024, seed + COT_RETRY_SEED_STRIDE * attempt, (1, 30, .9, 1, 0))
                if truncated:
                    break
                plan = forced + self.tokens.decode(ids) + "</think>"
                try:
                    forced = given_plan_prefix(plan, given)
                    if forced is not None:
                        continue
                    meta = parse_cot_metadata(plan)
                    estimated = float(meta["duration"])
                    if not math.isfinite(estimated) or "<think>" not in plan:
                        break
                    duration = estimated if "duration" in given else min(maximum, max(MIN_AUTOMATIC_DURATION_SECONDS, estimated))
                    if duration != estimated:
                        plan = replace_cot_field(plan, "duration", format(duration, ".15g"))
                    return plan, meta, duration
                except (ValueError, KeyError, TypeError, yaml.YAMLError):
                    break
        raise ValueError("ACE Music could not generate a complete song plan after five attempts.")

    def compose(self, style, lyrics, score, use_abc, maximum, seed, temperature, top_k, top_p, fields=None):
        user = prepare_user_prompt(style, lyrics)

        def chat_for(enabled):
            return build_chat_prompt(user + f"\n\n# Reference\nnone\nuse_abc: {str(enabled).lower()}")

        chat = chat_for(use_abc)
        fields = fields or {}
        plan, meta, duration = self.plan(chat, score, maximum, seed, fields)
        condition = Condition(meta.get("caption") or style, lyrics, duration, meta.get("bpm"),
                              meta.get("timesignature"), meta.get("keyscale"), meta.get("language"))
        tqdm.write(f"[ACE Music] {condition.caption}\n"
                   f"{condition.bpm or 'Auto'} BPM, {condition.keyscale or 'auto key'}, "
                   f"meter {condition.timesignature or 'auto'}, planned duration {duration:g} s")
        if use_abc and not score:
            ids, _ = self.sample("abc", chat + plan + "\n<abc>\n", 8192, seed, (.7, 30, .9, 1.005, 100),
                                 initial_tokens=abc_cache_tokens(duration, condition.bpm))
            body, closed, _ = self.tokens.decode(ids).partition("</abc>")
            score = body.rstrip() if closed else completed_abc_prefix(body)
            if not score:
                chat = chat_for(False)
        prefix = chat + plan + ("\n<abc>\n" + score.rstrip() + "\n</abc>" if score else "") + "\n\n"
        budget = duration if "duration" in fields else maximum
        ids, _ = self.sample("music", prefix, math.floor(budget * MUSIC_TOKEN_RATE_HZ), seed + 1,
                             (temperature, top_k, top_p, 1.2, 50),
                             initial_tokens=math.ceil(duration * MUSIC_TOKEN_RATE_HZ))
        if not ids or any(not MUSIC_START <= code < MUSIC_START + MUSIC_TOKEN_VOCAB for code in ids):
            raise ValueError("ACE Music returned no usable music codes.")
        return [code - MUSIC_START for code in ids], condition, score
