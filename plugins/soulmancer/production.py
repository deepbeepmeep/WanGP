# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Studio's private production notes. Approved story and performed lines remain authoritative."""
from __future__ import annotations

import json
import re
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


STYLES = {
    "natural": "Everyday conversation. Use contractions and ordinary words. Connect thoughts with and, but, because. "
               "Let a joke come from the situation. Let people ask, hesitate and respond to each other. "
               "Break up a confession with another person's question. Avoid poetic morals and clipped lists. "
               "Say 'I told her I'd come, but I never showed up' instead of 'I promised. I failed. I ran.'",
    "cinematic": "Economical, vivid film dialogue. Use subtext, pauses and tension. Let the action do some of the talking.",
    "theatrical": "Heightened, expressive stage dialogue. Vary rhythm and intensity, building to decisive confrontations.",
    "literary": "Lyrical, character-specific language. Ground imagery in things the speakers can see or remember.",
}


def style(play):
    return STYLES.get(play.dialogue_style, play.custom_style.strip()) or STYLES["natural"]


Note = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class Beat(BaseModel):
    setup: Note
    action: Note
    outcome: Note
    withhold: str = Field(default="", max_length=300)
    setting: str = Field(default="", max_length=400)
    wardrobe: str = Field(default="", max_length=300)
    reveal: list[int] = Field(default_factory=list, max_length=10)
    plant: str = Field(default="", max_length=300)
    cover: str = Field(default="", max_length=300)


class Production(BaseModel):
    facts: list[str]
    actors: list[Note] = Field(min_length=1, max_length=8)
    beats: list[Beat] = Field(min_length=1, max_length=12)

    @classmethod
    def checked(cls, raw, draft):
        if not isinstance(raw, dict):
            raise ValueError("Missing production notes.")
        facts = passages(draft)
        # Some writers return the quoted passage itself. Resolve it locally instead of
        # making another model pass. Never use a paraphrase as a source of facts.
        index = {sentence.rstrip(".!?。！？"): i for i, sentence in enumerate(facts, 1)}
        beats = []
        for beat in raw.get("beats") or ():
            if not isinstance(beat, dict):
                raise ValueError("Expected one beat object per chapter.")
            refs = beat.get("reveal") or []
            refs = refs if isinstance(refs, list) else [refs]
            numbers = []
            for ref in refs:
                text = str(ref).strip()
                number = int(text) if text.isdecimal() and len(text) <= 4 else index.get(text.rstrip(".!?。！？"), 0)
                if 1 <= number <= len(facts) and number not in numbers:
                    numbers.append(number)
            beats.append(dict(beat, reveal=numbers))
        notes = cls.model_validate(dict(raw, facts=facts, beats=beats))
        if len(notes.actors) != len(draft.cast) or len(notes.beats) != len(draft.chapters):
            raise ValueError("Give one acting note per actor and one beat per chapter, in approved order.")
        return notes

    def for_writer(self, draft):
        return dict(actors={r.character: note for r, note in zip(draft.cast, self.actors)},
                    beats=[beat.model_dump(exclude_defaults=True) for beat in self.beats])

    def reveal(self, chapter):
        return [self.facts[i-1] for i in self.beats[chapter-1].reveal]


def passages(draft):
    # Never ask the writer to rephrase the source of a secret or family relationship.
    return re.split(r"(?<=[.!?。！？])\s+|\n+", draft.story.strip())


def preparation(play, draft):
    approved = dict(brief=play.brief, style=style(play), seconds=play.seconds, story=dict(enumerate(passages(draft), 1)),
                    chapters=draft.chapters, cast=[r.model_dump(exclude={"sample_text"}) for r in draft.cast],
                    references=[r.label for r in play.references])
    return f"""Prepare private continuity notes for the approved production below. No dialogue or media.
Keep the approved story, names, relationships and ending. Check causality, contradictions, who knows each
secret, how they learn it, why loyalties change and how promises are paid off on stage. Resolve gaps in
chapter summaries using the approved story. Pick only events that fit the time.
Call wangp_plugins directly, exactly once. No discovery, listing or contract request.
The entire wangp_plugins call has this shape. No title, story, chapters or status arguments.
{{"plugin":"soulmancer","action":"production","arguments":{{
"actors":["want, private motive, who knows what, distinct speech habits and emotional progression"],
"beats":[{{"setup":"prerequisite or relationship at entry","action":"concrete event to perform onstage",
"outcome":"earned change or disclosure","withhold":"secret to protect until later",
"cover":"specific false claim, who makes it and who hears it",
"plant":"what must happen here to support the next chapter","reveal":[2],
"setting":"required opening background in English","wardrobe":"essential costume change and wearer"}}]}}}}
Give exactly {len(draft.cast)} short actor strings in cast order and {len(draft.chapters)} beats in chapter order.
Keep each field to one short phrase. Only setup, action and outcome are required in each beat.
For each secret or confession set reveal on its disclosure beat to the integer numbers of the original story
sentences containing the hidden facts. Do not paraphrase the secret. Preserve who did what to whom.
Work backwards. If a later accusation or loss requires a promise, boast, lie or friendship, plant it earlier.
Preserve the order of discoveries in the brief, even within a chapter. Use withhold to specify WHO cannot
learn WHICH fact until WHAT event happens. Keep the event and the discovery separate.
For deception, choose the actual cover story now. A false identity needs a distinct invented name. Plan
when the truth comes out, and how the others learn it. Omit cover where nobody lies.
Include setting for the opening and necessary changes of location or conditions only, e.g. after a storm.
Omit unchanged scenery and clothes. Do not generate any images, voices, props or dialogue. No commentary.
Approved production:
{json.dumps(approved, ensure_ascii=False)}"""


def continuity(entries, heard):
    """Derive facts from the same prefix as dialogue. A cut line never proves its outcome."""
    return [e["story_change"] for e in entries if e.get("story_change") and "heard" not in e
            and e.get("line_number") not in heard]


WRITING = """Private production notes describe intentions. Only performed events and the director establish history.
Use the beat matching current_chapter. A cover is the specific lie to tell. Speaker IDs are private.
Use the alias in speech until the real identity is disclosed. A character's real name cannot be a false name.
Never hint at a protected fact to its intended recipient before its trigger. Show the trigger first, then
let the recipient discover the fact and react. Check the setup against what actually happened. Earn any missing trust
or accusation before relying on it. Act out the action and outcome. Preserve exact relationships and secrets.
Perform play_now in the present, including its physical action in the speaker's action field. Never open
with it already finished. Earn set_up_next before leaving this exchange. Use reveal_source as exact evidence for the disclosure, preserving
who owns every relationship, object and obligation. Never leak a later revelation, repeat a discovery
or treat a future event as past. If finish_these_events is
false, develop the setup and leave the outcome for later. For a required setting or wardrobe change use the
visual fields. A director's change overrides the plan. Follow changes through to their consequences.
Mark at most two key changes per exchange. Add "change" inside the one lines item which proves a lasting
discovery, promise, relationship shift or completed action. Record only what a witness could verify from
that line. Keep it under ten words. Omit on ordinary lines. Never copy a planned outcome into history."""
