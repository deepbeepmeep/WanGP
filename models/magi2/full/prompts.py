# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WanGP instructions for the caption formats in SandAI's MAGI-2 inference/prompt_enhancement.

Full renders both JSON formats to Markdown. Its reference pipeline takes prose directly.
"""
import json
import re
from functools import lru_cache
from pathlib import Path


_CAPTION = """Write one MAGI-2 video caption for {{duration_seconds}} seconds at {{aspect_ratio}}.
Return a single valid JSON object matching the structure below. Keep all field names and types.
Fill the example entries with this scene's details. Repeat entries as needed. Use [] for absent
events or entities and "" for inapplicable strings. Return only JSON, without a code fence.

Use concise English descriptions of visible action and audible sound in the present tense.
Preserve the user's order of events, ending, style, camera directions and exact spoken words.
Keep speech and visible writing in their original languages. Assign each line to its speaker,
allow time to speak it, and synchronize sounds with their causes. Add no unsolicited dialogue,
subtitles, signs or new plot. Keep identities, positions, screen direction and lighting continuous.
"""

_TEXT = """
Build the scene in global_layer. Give the setting, a short account of the whole clip, the light,
framing, camera and sustained ambience. Register people and animals as <subject 1>, <subject 2>
and props as <object 1>, <object 2> in appearance order. Reserve objects_static for props that
take part in the action. Keep background architecture and scenery in background_setting.
For every prop, put size alone in relative_size, screen location in position and facing direction
in orientation. Include all three keys in every entry. Reuse its ID in the timeline.
List speaking subjects in speaker_tags. Put their words in audio.dialogue_lines[].text.

In dynamic_layer.timeline_segments, use one continuous segment for a single action. Use separate
segments for distinct beats or requested cuts. Start at 00:00.0, end at {{duration_seconds}} seconds
and leave no gaps or overlaps. Write ranges as MM:SS.s-MM:SS.s and individual sound cues as MM:SS.s.
Keep each event inside its segment. Describe the starting pose, motion, contact and visible result.
"""

_IMAGE = """
Use the supplied start image as the exact first frame. Preserve its subject identities, clothing,
pose, composition, background, texture, lighting and readable lettering. Describe what moves next.
Give important subjects, objects and settings stable reference_identifier values such as ref_actor
and ref_room. Link the shots, sounds and visible text to these entries. Use only visible evidence.

Use a continuous take unless the request calls for cuts. Begin with the original framing and explain
how the camera and subjects reach the final composition. Describe physical contact, weight shifts
and movement of the surroundings. Give each shot and audio event a unique ID. Link sounds by ID
to the shots in which they occur. Use numeric [start, end] pairs in seconds for every time_range_seconds.
Cover the full clip with consecutive shots. Narrow each sound and text interval to when it occurs.

{
  "global_caption": {
    "core_caption": "", "format_and_structure": "", "narrative_and_emotional_design": "",
    "visual_design": "", "audio_design": "", "continuity_requirements": [""]
  },
  "reference_bank": [{
    "reference_identifier": "", "reference_type": "", "label": "", "role": "",
    "description": "", "appearance_or_design": ""
  }],
  "shot_timeline": [{
    "shot_identifier": "shot_1", "time_range_seconds": [0, {{duration_seconds}}],
    "scene_reference_identifier": "", "shot_caption": "", "camera_lighting_and_composition": "",
    "motion_and_physical_logic": "", "reference_identifiers": [""], "audio_event_identifiers": [""]
  }],
  "audio_event_timeline": [{
    "audio_event_identifier": "audio_1", "event_type": "", "time_range_seconds": [0, {{duration_seconds}}],
    "source_reference_identifier": "", "audio_caption": "", "spoken_text": "", "synchronization_note": ""
  }],
  "visible_text": [{
    "visible_text_identifier": "text_1", "text": "", "time_range_seconds": [0, {{duration_seconds}}],
    "position_and_role": "", "source_reference_identifier": ""
  }],
  "generation_requirements": [""]
}
"""

_PROSE = """Write one natural prose paragraph for a {{duration_seconds}}-second MAGI-2 video at {{aspect_ratio}}.
Return only the plain text prompt. Omit JSON, headings, lists and commentary.
Describe the scene in the present tense. Follow the requested actions in order, from the opening
composition to the final frame. Keep the subjects, lighting and screen direction consistent.
Include camera movement, background ambience and sounds synchronized with visible actions.
Keep dialogue verbatim in quotation marks, name each speaker and allow time for each line.
Preserve the original language of dialogue and visible writing. Add no new speech or text."""

_PROSE_START = """
The supplied start image is the exact first frame. Preserve its subjects, clothing, setting
and framing. Focus on what moves or changes from that starting pose."""

_REFERENCE = """Write a MAGI-2 reference-to-video prompt for {{duration_seconds}} seconds.
Return only one natural prose paragraph. Use plain ref_N identifiers exactly as listed below.
Keep each supplied number and its assigned role, even when the user mentions them out of order.
Replace aliases such as <Picture 1> with their listed ref_N. Never invent or renumber references.
Leave literal dialogue and writing unchanged. Do not output JSON, a list of inputs or a title.

Describe the opening composition, actions in order, camera, ending and synchronized sound.
Weave each identifier into the sentence where its influence matters. Assign appearance, setting,
motion, voice or ambience to the correct source. Keep a character's appearance separate from
another source's performance. Use the user's cues for videos and audio, which you cannot inspect.
Use video as guidance without copying its entire timeline. Keep dialogue verbatim in quotation
marks, identify its speaker and voice, and add no new speech. Only a start image fixes frame zero.
"""


@lru_cache(maxsize=1)
def _text_instructions():
    # Full and Preview ship the same T2V schema. Use the bundled schema without
    # SandAI's fixed ten-second instructions and examples for the Preview release.
    source = (Path(__file__).parents[1] / "prompts" / "t2v.md").read_text(encoding="utf-8")
    schema, _ = json.JSONDecoder().raw_decode(source, source.index('{\n  "global_layer"'))
    schema["global_layer"]["video_metadata"] = {"duration": "{{duration_seconds}}", "aspect_ratio": "{{aspect_ratio}}"}
    example = json.dumps(schema, indent=2).replace('"{{duration_seconds}}"', "{{duration_seconds}}")
    return _CAPTION + _TEXT + "\n" + example.replace("00:00.0-00:10.0", "MM:SS.s-MM:SS.s")


def _reference_instructions(inputs):
    from .references import reference_inputs

    video = inputs.get("video_prompt_type") or ""
    info = inputs.get("caption_input_info") or {}
    # Only the slot count and selection flags are needed. No media or paths go into the instructions.
    count = info.get("reference_count", 0)
    refs = reference_inputs(inputs, range(count))
    lines = [_REFERENCE]
    if "S" in (inputs.get("image_prompt_type") or ""):
        lines.append("The start image fixes the opening frame. It has no reference number.")
    if not refs:
        raise ValueError("Select an image, video or audio reference for MAGI-2 Reference to Video.")
    for kind, slots in refs.slots().items():
        for index, slot in enumerate(slots, 1):
            label = f"<{kind.title()} {index}>"
            if kind == "picture":
                label += " (Main Ref. Image)" if index == 1 and "K" in video else f" (Image reference no {index})"
            if kind == "audio" and refs.parents[index - 1] >= 0:
                label += " (the video's own soundtrack)"
            lines.append(f"{label} = ref_{slot}")
    return "\n".join(lines)


def instructions(mode, inputs):
    if "1" in mode:
        return _reference_instructions(inputs), 1024
    if "2" in mode:
        return _PROSE + (_PROSE_START if "I" in mode else ""), 1024
    if "I" in mode:
        return _CAPTION + _IMAGE, 4096
    return _text_instructions(), 6144


def render_caption(prompt):
    """Only convert SandAI captions. Preserve prose, reference numbers and unrelated JSON."""
    if not prompt.lstrip().startswith(("{", "```")):
        return prompt
    fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", prompt, re.I | re.S)
    try:
        data = json.loads(fence[1] if fence else prompt)
    except ValueError:
        return prompt
    if not isinstance(data, dict) or not ({"global_layer", "dynamic_layer"} <= data.keys()
                                        or {"global_caption", "shot_timeline"} <= data.keys()):
        return prompt
    from ..pe_markdown import render_markdown
    return render_markdown(data, omit_section_leaf_keys=False)
