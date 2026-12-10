# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Ideogram 4.6 prompts: the JSON caption schemas the model was trained on (a text-to-image caption, or an instruction caption for
edits), in the form its text encoder reads them: comment lines dropped, the planning keys of the magic prompts removed (aspect_ratio,
target_canvas), keys in the schema's order and the JSON compact (separators "," and ":", no ASCII escapes). Plain text prompts are read
as they are."""

import json
import re

STYLE_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
STYLE_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
ELEMENT_KEYS = ("type", "bbox", "text", "desc", "color_palette")
INSTRUCTION_KEYS = ("high_level_instruction", "content_change_instructions", "content_that_stay_the_same", "style_change_instructions", "style_that_stay_the_same")
PLANNING_KEYS = ("aspect_ratio", "target_canvas")
_HEX = re.compile(r"#[0-9a-fA-F]{6}")


def strip_comments(prompt):
    return "\n".join(line for line in prompt.splitlines() if not line.lstrip().startswith("#")).strip()


def _ordered(source, keys):
    return {**{key: source[key] for key in keys if key in source}, **{key: value for key, value in source.items() if key not in keys}}


def _palette(colors):
    return [color.upper() if isinstance(color, str) and _HEX.fullmatch(color) else color for color in colors] if isinstance(colors, list) else colors


def _with_palette(source, keys):
    source = _ordered(source, keys)
    if "color_palette" in source:
        source["color_palette"] = _palette(source["color_palette"])
    return source


def _missing_closers(text):
    """The brackets a JSON text leaves open at its end, outside any string ("" when none, None when it closes one it never opened)."""
    stack, in_string, escaped = [], False, False
    for char in text:
        if in_string:
            in_string, escaped = (in_string, False) if escaped else (char != '"', char == "\\")
        elif char == '"':
            in_string = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if not stack or stack.pop() != char:
                return None
    return None if in_string else "".join(reversed(stack))


def parse(prompt, notes=None):
    """The JSON object of a prompt, None for a plain text prompt. Raises ValueError for a prompt that opens a JSON object but is not one.
    A JSON object whose only fault is closing brackets missing at its end (a frequent slip of local prompt enhancers) is read with them
    added, and the repair is described in notes."""
    text = strip_comments(prompt)
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        closers = _missing_closers(text)
        try:
            data = json.loads(text + closers) if closers else None
        except json.JSONDecodeError:
            data = None
        if data is None:
            raise ValueError(f"The prompt is not valid JSON ({error}).") from None
        if notes is not None:
            notes.append(f"its JSON missed {len(closers)} closing bracket{'s' if len(closers) > 1 else ''} at the end ('{closers}'), added")
    if not isinstance(data, dict):
        raise ValueError("The prompt must be one JSON object.")
    return data


def normalize(data):
    data = {key: value for key, value in data.items() if key not in PLANNING_KEYS}
    if isinstance(data.get("instruction_caption"), dict):
        caption = _ordered(data["instruction_caption"], INSTRUCTION_KEYS)
        for key in INSTRUCTION_KEYS[1:]:
            if isinstance(caption.get(key), list):
                caption[key] = [_ordered(entry, ("type", "desc")) if isinstance(entry, dict) else entry for entry in caption[key]]
        return {**data, "instruction_caption": caption}
    data = _ordered(data, ("high_level_description", "style_description", "compositional_deconstruction"))
    style = data.get("style_description")
    if isinstance(style, dict):
        data["style_description"] = _with_palette(style, STYLE_PHOTO if "photo" in style else STYLE_ART)
    composition = data.get("compositional_deconstruction")
    if isinstance(composition, dict):
        composition = _ordered(composition, ("background", "elements"))
        if isinstance(composition.get("elements"), list):
            composition["elements"] = [_with_palette(item, ELEMENT_KEYS) if isinstance(item, dict) else item for item in composition["elements"]]
        data["compositional_deconstruction"] = composition
    return data


def encoder_prompt(prompt, notes=None):
    data = parse(prompt, notes)
    return strip_comments(prompt) if data is None else json.dumps(normalize(data), ensure_ascii=False, separators=(",", ":"))


def issues(prompt, reference_images=False):
    """What keeps a JSON prompt from the schemas (empty for a plain text prompt); key order is not checked: encoder_prompt restores it."""
    try:
        data = parse(prompt)
    except ValueError as error:
        return [str(error)]
    if data is None:
        return []
    data = normalize(data)
    if "instruction_caption" in data:
        caption = data["instruction_caption"]
        if not isinstance(caption, dict):
            return ["instruction_caption must be an object."]
        found = [f"instruction_caption is missing '{key}'." for key in INSTRUCTION_KEYS if key not in caption]
        found += [f"instruction_caption.{key} must be a list of {{\"type\", \"desc\"}} entries." for key in INSTRUCTION_KEYS[1:] if key in caption and not (isinstance(caption[key], list) and all(isinstance(entry, dict) and isinstance(entry.get("type"), str) and isinstance(entry.get("desc"), str) for entry in caption[key]))]
        if not reference_images:
            found.append("An instruction caption describes an edit of reference images: add at least one Reference Image, or write a text-to-image caption.")
        return found
    composition = data.get("compositional_deconstruction")
    if not isinstance(composition, dict):
        return ["A JSON caption needs a 'compositional_deconstruction' object (with 'background' and 'elements'), or an 'instruction_caption' object for an edit."]
    found = [f"compositional_deconstruction is missing '{key}'." for key in ("background", "elements") if key not in composition]
    if isinstance(composition.get("elements"), list):
        for index, element in enumerate(composition["elements"]):
            if not isinstance(element, dict) or element.get("type") not in ("obj", "text"):
                found.append(f"elements[{index}] must be an object whose 'type' is \"obj\" or \"text\".")
            elif "bbox" in element and not (isinstance(element["bbox"], list) and len(element["bbox"]) == 4 and all(isinstance(value, int) and 0 <= value <= 1000 for value in element["bbox"])):
                found.append(f"elements[{index}].bbox must be four integers [y_min, x_min, y_max, x_max] from 0 to 1000.")
    elif "elements" in composition:
        found.append("compositional_deconstruction.elements must be a list.")
    style = data.get("style_description")
    if isinstance(style, dict) and ("photo" in style) == ("art_style" in style):
        found.append("style_description needs exactly one of 'photo' (photographs) or 'art_style' (anything else).")
    return found
