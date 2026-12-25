# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""H3's dialogue and voice references for shots planned by a director or written by hand."""
import re

from .pika import PIKA_SOLVER


VOICE_MODES = ("", "A", "AB", "ABD")
VOICE_INPUTS = ("audio_guide", "audio_guide2", "audio_guide3")
WORD_S, SPARE_S = 0.4, 2.0
LIP_SYNC_WORDS = re.compile(r"\s+with natural lip[- ]movements?(?:\s+synchronized)?", re.I)
QUOTED_CLAUSE = re.compile(r"""[^.;!?]*(?<!\w)['"\u201c\u2018\u00ab][^'"\u201d\u2019\u00bb\n]{2,}?['"\u201d\u2019\u00bb](?!\w)[^.;!?]*[.;!?]?""")


def _voice_limit(inputs):
    """Only independent visual references count towards standard Ref2VA's audio limit."""
    if "K" in (inputs.get("audio_prompt_type") or ""):
        return 0  # keep the requested video soundtrack
    video = inputs.get("video_prompt_type") or ""
    pictures = len(inputs.get("image_refs") or []) if "I" in video else 0
    if "F" in video:
        pictures -= sum(pos.upper() != "X" for pos in (inputs.get("frames_positions") or "").replace(",", " ").split())
    clips = 1 + ("+" in video) + ("*" in video) if "V" in video and "G" not in video and "2" not in video else 0
    visuals = pictures + clips
    available = min(len(VOICE_INPUTS), max(0, 12 - visuals))  # H3 accepts twelve reference files in total
    return available if inputs.get("sample_solver") == PIKA_SOLVER else min(available, visuals)


def _defined_slots(prompt, dialogue, limit):
    """In a completed Ref2VA prompt, the first speaker can use any audio slot. Honor a complete one-to-one assignment."""
    if not limit or "<Audio " not in prompt:
        return {}
    definitions = prompt.partition("subject_definitions:")[2].partition("summary:")[0]
    pairs = re.findall(r"^[ \t]*<Audio (\d)>[^\n]*?\((S\d+)\)", definitions, re.M)
    voices = {line["speaker"]: line["voice"] for line in dialogue}
    sampled = [f"S{n}" for n, voice in enumerate(voices.values(), 1) if voice][:limit]
    slots = {speaker: int(slot) for slot, speaker in pairs}
    if len(pairs) == len(sampled) and slots.keys() == set(sampled) and sorted(slots.values()) == list(range(1, len(sampled) + 1)):
        return slots
    return {}


def _with_voices(prompt, definitions, retention):
    """A plain prompt gets the voice definitions with the lines. A structured one gets them in its existing sections."""
    for header, additions in (("subject_definitions:", definitions), ("retention_analysis:", retention)):
        before, marker, after = prompt.partition(header)
        if marker:
            prompt = before + marker + "\n" + "\n".join(additions) + "\n" + after.lstrip()
    return re.sub(r"(summary:\s*\[)([^\]\n]+)\]", lambda match: match[0] if "audio reference" in match[2] else f"{match[1]}{match[2]} + audio reference]", prompt, count=1)


def _with_lines(prompt, parts):
    if not parts:
        return prompt
    description, header, sound = prompt.partition("overall_soundscape:")
    description = description.rstrip()
    if description and description[-1] not in ".!?:;":
        description += "."
    return " ".join(filter(None, (description, *parts))) + (f"\n{header}{sound}" if header else "")


class SpokenPrompt:
    """A template's H3 prompt rules. Only Ref2VA can condition new speech on samples."""

    def __init__(self, reference, preset):
        self.reference = reference
        self.defaults = {key: preset.get(key) for key in ("sample_solver", "video_prompt_type", "audio_prompt_type", "frames_positions")}
        mode = preset.get("audio_prompt_type") or ""
        self.speaks = not mode or (reference and mode in VOICE_MODES)

    @staticmethod
    def description(text):
        return QUOTED_CLAUSE.sub("", text).strip(" ;,")

    @staticmethod
    def lip_sync(name):
        return f"{name} is speaking with natural lip movements synchronized"

    def settings(self, settings, dialogue, *, language, user_prompt, start, end):
        """Number speakers by first speech and allocate samples unless the prompt already assigns them."""
        inputs = {**self.defaults, **settings}
        limit = _voice_limit(inputs) if self.reference else 0
        prompt = settings["prompt"] if user_prompt else LIP_SYNC_WORDS.sub("", settings["prompt"])
        defined = _defined_slots(prompt, dialogue, limit)
        ids, slots, result = {}, {}, {}
        definitions, retention, voices, lines = [], [], [], []
        for line in dialogue:
            speaker, name = line["speaker"], line["name"] or "A voice"
            first = speaker not in ids
            identity = ids.setdefault(speaker, f"S{len(ids) + 1}")
            if first and line["voice"] and len(slots) < limit:
                slot = defined.get(identity, len(slots) + 1)
                slots[speaker] = slot
                result[VOICE_INPUTS[slot - 1]] = line["voice"]
                picture = f" from <Picture {start + end + line['picture']}>" if line["picture"] else ""
                definition = f"<Audio {slot}> supplies the voice of {name} ({identity}){picture}. Use only its timbre, with new words and delivery."
                if not defined and definition not in prompt:
                    definitions.append(definition)
                    retention.append(f"<Audio {slot}>: reference - voice timbre only.")
            if line["in_prompt"]:
                continue
            slot = slots.get(speaker)
            if first:
                card = self.description(line["description"]).rstrip(".")
                if card and line["shown"] and not re.search(rf"\b{re.escape(name)}\b", prompt, re.I):
                    voices.append(f"{name}: {card}.")
                if not slot and (description := line["voice_description"].strip().rstrip(".")):
                    voices.append(f"{name}'s voice: {description}.")
            manner = f"in the voice referenced from <Audio {slot}>" if slot else ""
            note = ", ".join(filter(None, (manner, line["note"])))
            who = name if line["shown"] else f"Off screen, {name}"
            lines.append(f"{who}{f', {note},' if note else ''} says ({identity}) <d>[{language}] {line['line']}</d>")
        if self.reference and (slots or inputs["audio_prompt_type"] in VOICE_MODES[1:]):
            result["audio_prompt_type"] = VOICE_MODES[len(slots)]
            if slots and not settings.get("image_refs") and inputs["video_prompt_type"] in ("I", "KI"):
                result["video_prompt_type"] = ""
        if definitions:
            if "subject_definitions:" not in prompt:
                voices.extend(definitions)
            prompt = _with_voices(prompt, definitions, retention)
        result["prompt"] = _with_lines(prompt, [*voices, *lines])
        return result

    def warnings(self, prompt, *, voiced, words, duration, check_length):
        if not voiced:
            return (["writes its spoken words in the prompt (<d>). Speak the lines with `speak` and leave their words out of the prompt so the lips follow the recordings."]
                    if "<d>" in prompt else [])
        warnings = []
        if check_length and duration - words * WORD_S > SPARE_S:
            warnings.append(f"gives {words} words {duration:g} s. With time left, its model adds words of its own. Make it about {words * WORD_S + 1:.0f} s, as near as its model's lengths allow, or give it more to say.")
        prose = re.sub(r"<d>.*?</d>", " ", prompt, flags=re.S)
        if self.description(prose) != prose.strip(" ;,"):
            warnings.append("quotes words outside the dialogue. H3 may say them. Describe them instead.")
        return warnings
