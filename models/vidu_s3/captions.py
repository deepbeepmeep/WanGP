# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 captions. Editing: the model reads a six-section Markdown caption ("# Multimodal Input Description", ...). WanGP prompt lines
starting with # are comments, so the sections are written as their names alone on a line (a trailing colon allowed) and become headings
here; a prompt without sections (a plain edit instruction) is placed in a generic caption of the six sections."""
import json
import math
import re

from shared.utils.frame_scheduler import SLASH_BLOCK_RE, parse_refs, prompt_segments

HEADINGS = ("Multimodal Input Description", "Visual Style", "Static Description", "Retention Analysis", "Shot Overview", "Frame Overlays")
STYLE_PRESERVATION = "Preserve the source video's overall visual style and scene lighting outside the declared edits."
SUMMARY_PRESERVATION = "Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing."
OVERLAYS = "Preserve existing screen overlays outside the declared edit scope."
_HEADING = re.compile(r"^\s*(?:#\s*)?(" + "|".join(map(re.escape, HEADINGS)) + r")\s*:?\s*$", re.IGNORECASE)


def build_caption(prompt, reference_count=0):
    lines = prompt.replace("\r", "").strip().split("\n")
    if any(_HEADING.match(line) for line in lines):
        canonical = {name.lower(): name for name in HEADINGS}
        return "\n".join(f"# {canonical[match.group(1).lower()]}" if (match := _HEADING.match(line)) else line for line in lines)
    instruction = " ".join(line.strip() for line in lines if line.strip())
    images = [f"<Image{i}>: Reference image {i}, used as the instruction describes." for i in range(1, reference_count + 1)]
    transfers = [f"<Image{i}>: attribute_transfer only for what the instruction takes from reference image {i}; not its background, pose or camera view." for i in range(1, reference_count + 1)]
    return "\n".join(["# Multimodal Input Description", "<Video1>: The reference source video.", *images, "",
                      "# Visual Style", STYLE_PRESERVATION, "",
                      "# Static Description", f"<Subject1>: The edited subject in <Video1>: {instruction}", "<Scene1>: The existing scene in <Video1>.", "",
                      "# Retention Analysis", *transfers, f"<Subject1>: {instruction}", "<Scene1>: Preserve the original setting and layout outside the declared edits.",
                      "<Video1>: fully_preserved for source identities outside the edit, source motion, camera movement, framing, action order and timing.", "",
                      "# Shot Overview", f"{instruction} {SUMMARY_PRESERVATION}", "",
                      "# Frame Overlays", OVERLAYS])


# ---------------------------------------------------------------------------------------------------------------- Avatar

AVATAR_HEADINGS = ("Multimodal Input Description", "Visual Style", "Static Description", "Retention Analysis", "Shot Overview", "Dynamic Description", "Frame Overlays")
_AVATAR_HEADING = re.compile(r"^\s*(?:#\s*)?(" + "|".join(map(re.escape, AVATAR_HEADINGS)) + r")\s*:?\s*$", re.IGNORECASE)
_AVATAR_FRAMING = re.compile(r"\b(?:close[- ]?up|zoom\w*|camera (?:pulls|moves|pans|tracks|stays)|(?:wide|medium|tight) shot|full[- ]body|waist[- ]up)\b", re.I)


def frame_avatar_outfit(direction):
    """The transition belongs to the wardrobe change alone. Leave explicit camera directions in charge."""
    if _AVATAR_FRAMING.search(direction):
        return direction
    return f"The camera pulls back to a waist-up medium shot of <Subject1>, revealing both shoulders and the chest. {direction}"


def _close_up_direction(direction):
    """Keep live actions visible within the portrait while preserving the original gesture."""
    # A close-only character has no wide identity reference. Keep the gesture,
    # discard camera commands that would contradict the session's framing.
    direction = re.sub(r"\b(?:the )?camera (?:slowly |smoothly )?(?:widens|pulls back|zooms out|moves back)"
                       r"(?: in close as| to (?:show|reveal))?\b[,.: ]*", "", direction, flags=re.I)
    direction = re.sub(r"\b(?:(?:in |to )?(?:a )?(?:full[- ](?:body|length)|wide|waist[- ]up)(?: view| shot)|"
                       r"(?:from )?head[- ]to[- ](?:toe|feet|shoes)|(?:whole|full)[- ]body(?=[,.:]|$|\s+from\b))\b[,.: ]*", "", direction, flags=re.I)
    direction = re.sub(r"<Subject1> steps back as ", "", direction, flags=re.I)
    direction = re.sub(r"<Subject1> steps back and ", "<Subject1> ", direction, flags=re.I)
    return direction


def build_avatar_caption(prompt, reference_count=0, seconds=None, continuing=False, references=None, listening=False, outfit="", backdrop="", portrait_clothes="", background="", motion="", full_body=False, identity="", close_up=False):
    """An Avatar segment's seven-section caption: its sections restored as headings (written bare in WanGP prompts, whose # lines are
    comments), or a plain direction placed in a generic caption of the seven sections: the person and setting of the first frame, or for a
    part that continues the video (continuing: a live instruction) as they are now (a "first frame" caption brings back a setting changed since).
    references: each <ImageN> describes a physical prop, moving subject, literal picture, garment or background. Bind the appearance to
    its reference and take the action from the direction. outfit: the speaker's finished clothing, including on idle frames.
    portrait_clothes and background: separate continuity hints for a live character, without reframing the portrait.
    backdrop: optional plain portrait background to retain while there is no replacement scene.
    listening: the person is silent (listening, idle): the caption
    says it does not speak instead of describing speech. motion: a timed performance, silent or with speech."""
    lines = prompt.replace("\r", "").strip().split("\n")
    if any(_AVATAR_HEADING.match(line) for line in lines):
        canonical = {name.lower(): name for name in AVATAR_HEADINGS}
        return "\n".join(f"# {canonical[match.group(1).lower()]}" if (match := _AVATAR_HEADING.match(line)) else line for line in lines)
    direction = " ".join(line.strip() for line in lines if line.strip())
    if full_body and listening:
        direction = direction.replace("listens silently to the person in front of the camera", "listens silently, alone in frame")
    if close_up and not full_body:
        direction = _close_up_direction(direction)
    timing = f"At 0.0-{seconds:.1f} seconds, " if seconds else ""
    source = "the video so far" if continuing else "the first frame"
    subjects, scenes = [f"<Subject1>: The person {'in' if continuing else 'from'} {source}, with the same identity, face, hair and clothing as now."], [f"<Scene1>: The current setting of {source}, which stays in place."]
    camera = "the camera stays fixed in the current framing."
    if continuing and not listening:
        subjects[0] = "<Subject1>: The speaker in the video so far, with the same identity and face. Keep the current appearance except for directed changes."
        scenes[0] = "<Scene1>: The current setting, unchanged except as directed."
        camera = "keep the current framing unless directed otherwise."
    setting = "<Scene1>"
    clothes = []
    if references:
        labels, images, retention = {}, [], []
        for number, reference in enumerate(references, 1):
            description = reference["description"].strip().rstrip(".")
            if reference["use"] == "garment":
                # A lookbook image can contain a model or a mannequin. Giving the whole
                # image a second subject and preserving it can replace the speaker.
                image = labels[number] = f"<Image{number}>"
                images.append(f"{image}: Clothing reference for <Subject1>: {description}.")
                clothes.append(f"{description} from {image}")
                retention.append(f"{image}: attribute_transfer of clothing only to <Subject1>. Discard the wearer, pose and setting.")
                continue
            entities = scenes if reference["use"] == "background" else subjects
            label = f"<{'Scene' if entities is scenes else 'Subject'}{len(entities) + 1}>"
            if reference["use"] == "picture":
                description = f"a flat print showing {description}"
            labels[number] = label
            entities.append(f"{label}: {description[:1].upper()}{description[1:]}, as in <Image{number}>.")
            images.append(f"<Image{number}>: {description}.")
            if reference["use"] in ("prop", "subject"):
                role = "a physical object" if reference["use"] == "prop" else "an independently moving subject"
                retention.append(f"{label}: <Image{number}> fully_preserved for the appearance of {description}. It is {role} in the scene. Position and motion follow the action.")
            else:
                retention.append(f"{label}: <Image{number}> fully_preserved - {description}")
        direction = re.sub(r"<Image(\d+)>", lambda match: labels.get(int(match.group(1)), match.group(0)), direction)
        scene_ref = next((labels[i] for i, ref in enumerate(references, 1) if ref["use"] == "background" and labels[i] in direction), None)
        if scene_ref:
            setting = scene_ref
            scenes[0] = f"<Scene1>: The setting of {source}, which {setting} replaces behind <Subject1>."
    else:
        images = [f"<Image{i}>: Reference image {i}, used as the direction describes." for i in range(1, reference_count + 1)] or ["None"]
        retention = [f"<Image{i}>: partially_preserved, only for what the direction takes from reference image {i}." for i in range(1, reference_count + 1)]
    if setting == "<Scene1>" and not any(ref["use"] == "background" for ref in references or ()):
        if background:
            scenes[0] = f"<Scene1>: {background}. This setting fills the frame behind <Subject1>."
            retention.append("<Scene1>: Keep this setting visible behind <Subject1> during speech, gestures and pauses.")
        elif backdrop:
            scenes[0] = f"<Scene1>: {backdrop.capitalize()} fills the space behind <Subject1> throughout the shot."
            retention.append("<Scene1>: fully_preserved. Keep the backdrop, its color and the lighting constant in one continuous shot.")
    if portrait_clothes and not (outfit or clothes):
        subjects[0] = f"<Subject1>: The same person from {source}, wearing {portrait_clothes}."
        retention.insert(0, "<Subject1>: fully_preserved. Keep the face, hair and every layer and color of the clothing identical throughout the shot.")
    if outfit or clothes:
        clothing = " and ".join(clothes) or outfit
        subjects[0] = f"<Subject1>: The same speaker from {source}, wearing {clothing}."
        retention.insert(0, f"<Subject1>: Preserve the original face, hair and identity from {source}.")
        if not full_body and not _AVATAR_FRAMING.search(direction):
            camera = "a steady waist-up medium shot shows the speaker's face, shoulders and chest clearly."
        else:
            camera = "follow the directed framing."
    overview = f"In {setting}, <Subject1> {'listens silently without speaking' if listening else 'speaks to the camera'}. {direction}".strip()
    mouth = ("<Subject1> does not speak: the lips stay closed and still and the jaw relaxed, while the head, eyes and body move naturally."
             if listening else "While speaking, <Subject1>'s mouth and jaw articulate naturally and fluidly with the speech; when silent, the lips relax closed, while the body and hands stay free to move.")
    if motion:
        overview = f"In {setting}, <Subject1> performs a continuous movement. {direction.split(' At ', 1)[0]}"
        camera = ("the movement continues in one shot." if _AVATAR_FRAMING.search(direction)
                  else "a medium shot keeps the moving arms, hands and torso of <Subject1> in view.")
        # Movement changes the pose. Keep the wardrobe, setting and any reference bindings.
        if not (outfit or clothes or portrait_clothes):
            subjects[0] = f"<Subject1>: The same person from {source}, with unchanged hair, clothing, sleeves and accessories."
            if close_up and continuing:
                retention.append("<Subject1>: Preserve the face and the exact colors, fabric and neckline of the current clothing throughout the motion.")
        if outfit or clothes:
            retention.append("<Subject1>: Keep the described clothing, its layers and colors throughout the movement.")
        if motion == "silent":
            mouth = "<Subject1> remains silent with relaxed, closed lips throughout the movement."
        else:
            mouth = "The lips articulate only the audible words, closing softly as the voice falls silent. The movement continues through the silence."
    if full_body:
        camera = "a steady full-length shot keeps <Subject1> fully visible from head to feet, filling the height of the frame."
    elif close_up and motion:
        camera = "a steady medium close-up keeps the head, moving arms, hands and upper torso of <Subject1> in view."
    elif close_up:
        camera = "the camera stays fixed in a close-up of <Subject1>'s face and shoulders throughout."
    if identity:
        clothing = " and ".join(clothes) or outfit or portrait_clothes
        attire = f"wearing {clothing}" if clothing else "with the same appearance except for directed changes"
        subjects[0] = f"<Subject1>: {identity.capitalize()} from {source}, {attire}."
        retention = [item.replace("face, hair and identity", "face, features and identity") if item.startswith("<Subject1>:") else item for item in retention]
    return "\n".join(["# Multimodal Input Description", *images, "",
                      "# Visual Style", f"A photorealistic video keeping the look, lighting and atmosphere of {source}.", "",
                      "# Static Description", *subjects, *scenes, "",
                      "# Retention Analysis", *(retention or ["None"]), "",
                      "# Shot Overview", overview, "",
                      "# Dynamic Description", f"{timing}{camera} {direction} {mouth}".replace("  ", " "), "",
                      "# Frame Overlays", "The frame is clean, with no subtitles, watermarks or graphic overlays."])


def _refs(value, index):
    """A JSON item's "refs": positions (1-based) as a list, or the [/refs=...] syntax as a string."""
    if isinstance(value, str):
        refs, error = parse_refs(value)
        if error is not None:
            raise ValueError(f"Prompt timeline item {index + 1}: {error}")
        return refs
    if not isinstance(value, list) or not all(isinstance(ref, int) and ref >= 1 for ref in value):
        raise ValueError(f"Prompt timeline item {index + 1}: refs must be reference image positions from 1, e.g. [1, 3] or '1-3'")
    return value


def parse_timeline(prompt, duration, fps=24):
    """An Avatar prompt as segments [(start, end, text, refs), ...] covering [0, duration) seconds, refs the 1-based positions of the
    segment's reference images (None: all of them):
    - [/duration=...] and [/refs=...] commands opening segments (shared.utils.frame_scheduler.prompt_segments: a line starting with them opens
      one; durations in frames, Ns in seconds or N%; segments without a duration share the rest of the video);
    - a JSON timeline as released ([{"time_range": [start, end], "prompt": ..., "refs": [1, 2]}, ...], [{"start", "end", "prompt"}, ...],
      [[start, end, text], ...] or one such object): chronological, not overlapping, from 0; the last segment extends to duration;
    - else one segment of the whole text."""
    text = prompt.strip()
    if text.startswith("```") and text.endswith("```"):  # a timeline in a Markdown code block (as language models often write it)
        text = text[3:-3].strip()
        text = text[4:].lstrip() if text.lower().startswith("json") else text
    if not text.startswith(("[{", "[[", "{")) and SLASH_BLOCK_RE.search(text):
        frames = round(duration * fps)
        segments, error = prompt_segments(text, fps=fps, total_frames=frames)
        if error is not None:
            raise ValueError(error)
        return [(segment["start_frame"] / fps, (segment["start_frame"] + segment["frames"]) / fps if index + 1 < len(segments) else float(duration), segment["text"], segment["refs"])
                for index, segment in enumerate(segments) if segment["start_frame"] < frames]
    data = text
    if text.startswith(("[", "{")):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"The prompt looks like a JSON timeline but is not valid JSON: {error}") from None
    if isinstance(data, str):
        return [(0.0, float(duration), data, None)]
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        raise ValueError("A prompt timeline must be a non-empty JSON list")
    segments = []
    for index, item in enumerate(data):
        refs = None
        if isinstance(item, dict) and {"start", "end", "prompt"} <= item.keys():
            start, end, value = item["start"], item["end"], item["prompt"]
            refs = _refs(item["refs"], index) if "refs" in item else None
        elif isinstance(item, dict) and "time_range" in item:
            item = dict(item)
            start, end = item.pop("time_range")
            refs = _refs(item.pop("refs"), index) if "refs" in item else None
            value = item["prompt"] if set(item) == {"prompt"} else json.dumps(item, ensure_ascii=False)
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            start, end, value = item
        else:
            raise ValueError(f"Prompt timeline item {index + 1} needs start / end / prompt or time_range and prompt: {json.dumps(item, ensure_ascii=False)[:300]}")
        start, end = float(start), float(end)
        if not (math.isfinite(start) and math.isfinite(end)) or start < 0 or end <= start:
            raise ValueError(f"Prompt timeline item {index + 1} has an invalid time range [{start}, {end}]")
        if segments and start < segments[-1][1] - 1e-6:
            raise ValueError(f"Prompt timeline item {index + 1} overlaps the previous one")
        segments.append((start, end, str(value), refs))
    if segments[0][0] > 1e-6:
        raise ValueError("A prompt timeline must start at 0 seconds")
    segments = [segment for segment in segments if segment[0] < duration]
    start, _, value, refs = segments[-1]
    segments[-1] = (start, max(float(duration), segments[-1][1]), value, refs)
    return segments
