# Copyright (c) 2026 SandAI. All Rights Reserved.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#
# MAGI-2's text conditioning (inference/model/qwen35.py): JSON captions flattened to compact markdown, the Qwen3.5 tokenizer with
# CJK characters isolated, the raw prompt (no chat template) through the Qwen3.5-27B text model, its hidden_states[-3] (upstream's
# skip_layer=2: the raw output of layer 62 of 64, what the model was trained on, not the final normed state).
# Adapted for WanGP: the text model is WanGP's Qwen3.5 text tower (models/moss_image/text_encoder.py), managed by MMGP.
import json
from collections.abc import Iterable
from typing import Any

import torch
from tokenizers import Regex, pre_tokenizers
from transformers import AutoTokenizer

from mmgp import runtime
from shared.utils.phase_progress import text_encoding_progress

MAX_TOKENS = 7000
SKIP_LAYERS = 2  # upstream initialize_text_encoder(skip_layer=2)
def strip_empty(obj):
    if isinstance(obj, dict):
        return {
            key: value
            for key, value in ((key, strip_empty(value)) for key, value in obj.items())
            if value is not None and value != [] and value != {}
        }
    if isinstance(obj, list):
        return [strip_empty(value) for value in obj if value is not None]
    return obj


def _one_line(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return " ".join(value.split())


def _as_dict(value: Any) :
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _pick(values: dict, keys: Iterable[str]) :
    return [
        (key, values[key])
        for key in keys
        if key in values and values[key] not in (None, [], {})
    ]


def json_to_compact_markdown(raw_json) -> str:
    if isinstance(raw_json, str):
        obj = json.loads(raw_json.strip())
    else:
        obj = raw_json

    obj = strip_empty(obj)
    if not isinstance(obj, dict) or "global_layer" not in obj:
        return (
            raw_json
            if isinstance(raw_json, str)
            else json.dumps(raw_json, ensure_ascii=False)
        )

    global_layer = _as_dict(obj.get("global_layer"))
    dynamic_layer = _as_dict(obj.get("dynamic_layer"))
    reference_layer = obj.get("reference_layer", [])

    lines: list[str] = []
    context = _one_line(global_layer.get("context"))
    description = _one_line(global_layer.get("description"))
    if context or description:
        lines.append(f"context: {context}" if context else "context")
        if description:
            lines.append(description)

    aesthetics = _as_dict(global_layer.get("aesthetics"))
    aesthetic_parts = []
    for label, key in (
        ("style", "style"),
        ("mood", "mood_atmosphere"),
        ("color", "color_scheme"),
    ):
        value = _one_line(aesthetics.get(key))
        if value:
            aesthetic_parts.append(f"{label}={value}")
    if aesthetic_parts:
        lines.append("aesthetics: " + "; ".join(aesthetic_parts))

    audio = _as_dict(global_layer.get("audio_baseline"))
    dialogue = _as_dict(audio.get("dialogue"))
    audio_parts = []
    language = _one_line(dialogue.get("language"))
    speakers = _as_list(dialogue.get("speaker_tags"))
    ambience = _one_line(audio.get("ambience"))
    if language:
        audio_parts.append(f"language={language}")
    if speakers:
        audio_parts.append("speakers=" + ",".join(map(_one_line, speakers)))
    if ambience:
        audio_parts.append(f"ambience={ambience}")
    if audio_parts:
        lines.append("audio: " + "; ".join(audio_parts))

    subjects = global_layer.get("alive_subjects_static")
    if isinstance(subjects, list) and subjects:
        lines.append("subjects:")
        for subject in subjects:
            if not isinstance(subject, dict):
                continue
            sid = _one_line(subject.get("subject_id"))
            desc = _one_line(subject.get("description"))
            position = _one_line(subject.get("position"))
            orientation = _one_line(subject.get("orientation"))
            attrs = []
            for key, value in _pick(
                _as_dict(subject.get("visual_attributes")),
                ["gender", "age_group", "ethnicity", "clothing", "appearance_details"],
            ):
                value = _one_line(value)
                if value:
                    attrs.append(f"{key}={value}")
            row = " - " + " | ".join([part for part in [sid, desc] if part])
            extra = "; ".join([part for part in [position, orientation] if part])
            if extra:
                row += f" ({extra})"
            if attrs:
                row += " :: " + "; ".join(attrs)
            lines.append(row)

    objects = global_layer.get("objects_static")
    if isinstance(objects, list) and objects:
        lines.append("objects:")
        for obj_item in objects:
            if not isinstance(obj_item, dict):
                continue
            oid = _one_line(obj_item.get("object_id"))
            desc = _one_line(obj_item.get("description"))
            shape = _one_line(obj_item.get("shape_and_color"))
            position = _one_line(obj_item.get("position"))
            row = " - " + " | ".join([part for part in [oid, desc] if part])
            details = "; ".join([part for part in [shape, position] if part])
            if details:
                row += " :: " + details
            lines.append(row)

    segments = dynamic_layer.get("timeline_segments")
    if isinstance(segments, list) and segments:
        lines.append("timeline:")
        for segment in segments:
            if not isinstance(segment, dict):
                continue
            basic = _as_dict(segment.get("segment_basic_info"))
            timestamp = _one_line(basic.get("timestamp_range"))
            desc = _one_line(basic.get("segment_description"))
            head = f" - {timestamp}" if timestamp else " -"
            if desc:
                head += f" {desc}"
            lines.append(head.rstrip())

            segment_audio = _as_dict(segment.get("audio"))
            for dialogue_line in segment_audio.get("dialogue_lines", []) or []:
                if not isinstance(dialogue_line, dict):
                    continue
                speaker = _one_line(dialogue_line.get("speaker"))
                text = _one_line(dialogue_line.get("text"))
                timestamp = _one_line(dialogue_line.get("timestamp"))
                if text:
                    prefix = (
                        f"   - dialogue {speaker}: " if speaker else "   - dialogue: "
                    )
                    line = prefix + text
                    if timestamp:
                        line += f" ({timestamp})"
                    lines.append(line)

            for alive in segment.get("alive_subjects", []) or []:
                if not isinstance(alive, dict):
                    continue
                sid = _one_line(alive.get("subject_id"))
                action = _as_dict(alive.get("action"))
                parts = [
                    _one_line(action.get("primary_action")),
                    _one_line(action.get("interaction")),
                    _one_line(action.get("facial_expression")),
                ]
                parts = [part for part in parts if part]
                if parts:
                    lines.append(f"   - action {sid}: " + "; ".join(parts))

            for obj_item in segment.get("objects", []) or []:
                if not isinstance(obj_item, dict):
                    continue
                oid = _one_line(obj_item.get("object_id"))
                state = _as_dict(obj_item.get("dynamic_state"))
                parts = [
                    _one_line(state.get("state_change")),
                    _one_line(state.get("motion_detail")),
                ]
                parts = [part for part in parts if part]
                if parts:
                    lines.append(f"   - objects {oid}: " + "; ".join(parts))

    if isinstance(reference_layer, list):
        lines.extend(str(line) for line in reference_layer if str(line).strip())

    return "\n".join(line for line in lines if line.strip())



ENTRY_PREFIXES = ("- dialogue", "- action ", "- objects ")


def canonical_compact(prompt):
    """A compact caption (the compact renderer's layout, written by hand or by the prompt enhancer) with the renderer's exact indentation,
    which the prompt templates and the enhancers' clean-up strip: one space before the subject, object and segment rows, three before a
    segment's dialogue, action and object entries. Other prompts are returned as they are."""
    lines = [line.strip() for line in prompt.split("\n")]
    if "timeline:" not in lines:
        return prompt
    section, out, entries = None, [], []

    def flush():  # a segment's entries in the renderer's order: its dialogue lines, then actions, then objects
        out.extend(sorted(entries, key=lambda entry: next(i for i, prefix in enumerate(ENTRY_PREFIXES) if entry.lstrip().startswith(prefix))))
        entries.clear()

    for line in lines:
        if section == "timeline:" and line.startswith(ENTRY_PREFIXES):
            entries.append("   " + line)
            continue
        flush()
        if line in ("subjects:", "objects:", "timeline:"):
            section = line
        elif line.startswith("-") and section is not None:
            line = " " + line
        elif section is not None and line:
            section = None  # a line of another kind ends the section (reference_layer, free text)
        out.append(line)
    flush()
    return "\n".join(line for line in out if line.strip())


def normalize_prompt(prompt):
    """A T2V JSON caption (global_layer / dynamic_layer) to the compact renderer's text (upstream's text encoder); the other JSON
    captions (the I2V schema of SandAI's enhancer) to the Markdown its prompt enhancement renders (upstream's pipeline); plain text as is."""
    try:
        parsed = json.loads(prompt)
    except (json.JSONDecodeError, TypeError):
        return canonical_compact(prompt)
    if isinstance(parsed, dict) and "global_layer" not in parsed:
        from .pe_markdown import render_markdown
        return render_markdown(data=parsed, drop_empty=True, keep_empty_string=False, omit_section_leaf_keys=False, quote_strings=False, collapse_string_whitespace=False)
    return json_to_compact_markdown(prompt) if isinstance(parsed, (dict, list)) else prompt


def load_tokenizer(folder):
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side="right", local_files_only=True)
    cjk = pre_tokenizers.Split(pattern=Regex(r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"), behavior="isolated")
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([cjk, tokenizer.backend_tokenizer.pre_tokenizer])
    return tokenizer


def encode(encoder, tokenizer, prompts):
    """[tokens, 5120] bf16 features of each prompt."""
    ids = [tokenizer([normalize_prompt(prompt)], max_length=MAX_TOKENS, truncation=True).input_ids for prompt in prompts]
    ids = [torch.tensor(prompt_ids, device=runtime.execution_device(encoder), dtype=torch.long) for prompt_ids in ids]
    with text_encoding_progress(encoder.layers[:len(encoder.layers) - SKIP_LAYERS], prompt_count=len(ids), calls=len(ids)):
        return [features[0] for features in encoder(ids, skip_layers=SKIP_LAYERS)]


def special_token(tokenizer, prompt, target, features):
    """Mean of the features over the tokens of `target` (a "<Figure N>" mention) in the prompt, zeros when it does not occur."""
    prompt = normalize_prompt(prompt)
    start = prompt.find(target)
    if start < 0:
        return features.new_zeros(features.shape[-1])
    end = start + len(target)
    offsets = tokenizer([prompt], return_offsets_mapping=True, max_length=MAX_TOKENS, truncation=True)["offset_mapping"][0]
    indices = [i for i, (first, last) in enumerate(offsets) if not (first == 0 and last == 0 and i != 0) and max(first, start) < min(last, end)]
    if not indices:
        return features.new_zeros(features.shape[-1])
    return features[indices].mean(dim=0)
