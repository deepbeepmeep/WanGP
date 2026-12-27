# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Studio stage, manual performances and optional Deepy direction."""
from __future__ import annotations

import io
import json
import math
import queue
import re
import secrets
import shutil
import threading
import time
import uuid
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, Field

from shared.deepy.model_downloads import template_models

from .activity import Activity, action
from .playback import Playback
from .performance import StageTake, VoiceScript
from .presets import GESTURE_GUIDANCE, GROUP_BATCH, PERSONALITY_CHARS, SPEECH_GUIDANCE, character_brief
from . import production
from .recorder import TAIL_SECONDS
from .store import MAX_GROUP

MAX_ACTORS = 8
STRENGTH = ("None", "Low", "Medium", "High", "Very high")

SOLO = "A steady solo close-up. <Subject1> is the only person in the frame throughout."
_NUMBER = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[ivx]+)"
_CHAPTER = re.compile(rf"\b(?:{_NUMBER}\s+chapters?\s+(?:left|remain\w*|to go)|chapter\s+{_NUMBER}|"
                      r"(?:next|last|final|this|current|previous|first|second|third)\s+chapter|"
                      r"end of (?:the )?chapter|chapters? (?:left|remaining))\b", re.I)
_ENSEMBLE = re.compile(r"\b(?:subject\s*[2-9]|both|couple|together|embraces?|hugs?|kisses?|"
                       r"each other|someone|another|people|crowd|figures?|men|women|man|woman|girl|boy)\b", re.I)


_COUNTS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_ROUNDS = re.compile(r"\b(\d{1,2}|" + "|".join(_COUNTS[1:]) + r")\s+(?:(?:more|extra|additional|further|final|last|short)\s+)*(?:rounds?|exchanges?)\b", re.I)


def requested_rounds(text):
    matches = _ROUNDS.findall(text.lower())
    if not matches:
        return 0
    count = matches[-1]
    return int(count) if count.isdecimal() else _COUNTS.index(count)


class Reference(BaseModel):
    kind: Literal["background", "garment", "kept_prop"]
    label: str = Field(max_length=100)
    suggestion: int = Field(default=0, ge=0, le=4)


class ReviewReference(Reference):
    source: int = Field(default=0, ge=0, le=6)


class StageImages(BaseModel):
    references: list[ReviewReference] = Field(max_length=6)


class Casting(BaseModel):
    name: str = Field(default="", max_length=60)
    description: str = Field(default="", max_length=400)


class Play(BaseModel):
    free_stage: bool = False
    brief: str = Field(min_length=1, max_length=4000)
    dialogue_style: Literal["natural", "cinematic", "theatrical", "literary", "custom"] = "natural"
    custom_style: str = Field(default="", max_length=500)
    prepare_notes: bool = True
    seconds: int = Field(ge=30, le=300)
    cast: list[str] = Field(min_length=1, max_length=MAX_ACTORS)
    casting: list[Casting] = Field(default_factory=list, max_length=MAX_ACTORS)
    backgrounds: int = Field(ge=0, le=4)
    costumes: int = Field(ge=0, le=4)
    draft_video: bool = False
    cutaways: bool = False
    card_motion: Literal["off", "cinematic", "manga"] = "cinematic"
    references: list[Reference] = Field(default_factory=list, max_length=6)

    def casting_for(self, index):
        return self.casting[index] if index < len(self.casting) else Casting()


_VOICE_AGE = re.compile(r"\b(?:\d{1,3}[- ]years?[- ]old|(?:early |mid[- ]|late )?(?:teens|twenties|thirties|forties|"
                        r"fifties|sixties|seventies|eighties|nineties|[1-9]0s)|middle[- ]aged|young adult|young|elderly|"
                        r"older|mature|teenage[r]?)\b", re.I)


class Role(BaseModel):
    character: str = Field(min_length=1, max_length=60)
    personality: str = Field(min_length=1, max_length=PERSONALITY_CHARS)
    portrait: str = Field(min_length=1, max_length=1200)
    voice: str = "design"
    voice_description: str = Field(default="", max_length=800)
    sample_text: str = Field(default="", max_length=500)

    def propose_voice(self):
        # The speech template receives this field alone. Make an unambiguous casting cue
        # explicit in the proposed text, before review. Never rewrite a director's edits.
        description = self.voice_description.strip()
        if not description:
            description = f"An expressive, distinctive voice for {self.character}. {self.personality}"
        # A writer may supply only a register ("baritone") or a neutral accent.
        # Preserve deliberate casting choices and fill in missing, explicit cues.
        speaker = ""
        if not re.search(r"\b(?:androgynous|non[- ]?binary|genderless|gender[- ]neutral|neutral voice)\b", description, re.I):
            words = set(re.findall(r"[a-z]+", self.portrait.casefold()))
            male = bool(words & {"man", "male", "boy", "his", "he", "god", "king", "father", "bearded", "beard"})
            female = bool(words & {"woman", "female", "girl", "her", "she", "goddess", "queen", "mother"})
            if male != female:
                # A mixed direction ("Male ... presenting as female") makes voice
                # design follow its first word. Resolve it before the first audition.
                gender = "Male" if male else "Female"
                opposite = r"\b(?:female|feminine|woman|girl)\b" if male else r"\b(?:male|masculine|man|boy)\b"
                if re.search(opposite, description, re.I):
                    description = re.sub(r"\s+presenting as (?:fe)?male(?: voice)?", "", description, flags=re.I)
                    description = re.sub(opposite, gender.lower(), description, flags=re.I)
                description = re.sub(r"^(?:an? )?(?:fe)?male\b(?: (?:speaker|voice))?\s*[,.:;-]?\s*", "", description, flags=re.I)
                speaker = gender + " voice"
        age = _VOICE_AGE.search(self.portrait)
        if age and not _VOICE_AGE.search(description):
            speaker = f"{speaker or 'Speaker'}, {age.group().lower()}"
        if speaker:
            separator = ", " if _VOICE_AGE.match(description) else ". "
            description = f"{speaker}{separator}{description}"
        self.voice_description = description[:800]


class Prop(BaseModel):
    label: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=800)


class Draft(BaseModel):
    props: list[Prop] = Field(default_factory=list, max_length=4)
    title: str = Field(min_length=1, max_length=150)
    story: str = Field(min_length=1, max_length=3000)
    chapters: list[str] = Field(min_length=1, max_length=12)
    cast: list[Role] = Field(min_length=1, max_length=MAX_ACTORS)

    def assign_names(self, names):
        # Apply simultaneous renames, including swaps, when recasting a saved outline.
        changed = {r.character: name for r, name in zip(self.cast, names) if name and r.character != name}
        if not changed:
            return
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(changed, key=len, reverse=True))) + r")(?!\w)")

        def rename(text):
            return pattern.sub(lambda m: changed[m.group()], text)

        self.title, self.story = rename(self.title), rename(self.story)
        self.chapters = [rename(part) for part in self.chapters]
        for role, name in zip(self.cast, names):
            role.character = name or role.character
            role.personality = rename(role.personality)
            role.sample_text = rename(role.sample_text)


class ReviewRole(Role):
    """Unfinished fields are allowed on Save draft only. Approval still validates a full Draft."""
    character: str = Field(max_length=60)
    personality: str = Field(max_length=PERSONALITY_CHARS)
    portrait: str = Field(max_length=1200)


class ReviewOutline(Draft):
    title: str = Field(max_length=150)
    story: str = Field(max_length=3000)
    chapters: list[str] = Field(max_length=12)
    cast: list[ReviewRole] = Field(min_length=1, max_length=MAX_ACTORS)


class Change(BaseModel):
    # Slot zero is the whole play. All other slots are one-based as in the cast list.
    slot: int = Field(ge=0, le=MAX_ACTORS)
    item: Literal["story", "portrait", "voice", "personality", "prop"]
    comment: str = Field(default="", max_length=1000)


class Revisions(BaseModel):
    feedback: str = Field(default="", max_length=3000)
    suggest: bool = False
    changes: list[Change] = Field(default_factory=list, max_length=5 + MAX_ACTORS * 3)


class Line(BaseModel):
    actor: int = Field(ge=1, le=MAX_ACTORS)
    visible: list[int] = Field(default_factory=list)
    change: str = ""
    new_look: bool = False
    background: str = Field(default="", max_length=400)
    landscape: int = 0
    speech: str = Field(min_length=1, max_length=600)
    action: str = Field(default="", max_length=400)
    outfit: str = Field(default="", max_length=300)
    garment: int = 0
    prop: int = 0
    props: str = Field(default="", max_length=400)


class Cutaway(BaseModel):
    kind: Literal["image", "video", "music"]
    prompt: str = Field(min_length=1, max_length=1600)
    after: int = Field(default=0, ge=0)
    seconds: float = Field(default=5, ge=2, le=20)


class Scene(BaseModel):
    new_look: bool = False
    cutaway: Cutaway | None = None
    visible: list[int] = Field(default_factory=list)
    background: str = Field(default="", max_length=400)
    landscape: int = 0
    lines: list[Line] = Field(min_length=1, max_length=100)


class StageTurn:
    """Collect Soulmancer calls before speech takes the GPU. Only commit a complete turn."""
    def __init__(self, session, stage, speaker="", *, following=()):
        self.speaker = speaker
        self.session = session
        self.stage = stage
        self.names = {role.character.strip().casefold(): i for i, role in enumerate(stage.draft.cast, 1)}
        self.following = following
        self.closed = False
        self.scenes = []
        self.references = {}
        self.next_part = True
        self.batches = set()
        self.repeated_user_line = False

    @property
    def scene(self):
        return self.scenes[0] if self.scenes else None

    def actor(self, value):
        name = str(value or "").strip().casefold()
        if not name and len(self.names) == 1:
            return 1
        if name in self.names:
            return self.names[name]
        if name.isdecimal() and 1 <= int(name) <= len(self.names):
            return int(name)
        # A visible cast list can use a first name even when speech uses the full name.
        if name and not name.isdecimal():
            matches = [slot for full, slot in self.names.items() if full.startswith(name + " ")]
            if len(matches) == 1:
                return matches[0]
        raise ValueError("Choose a speaker from the approved cast.")

    def show(self, images, action, speaker):
        try:
            slot = self.actor(speaker) if speaker else 0
            refs = {}
            for entry in images:
                index = int(entry["id"] if isinstance(entry, dict) else entry)
                kind = self.stage.images[index][2]
                refs[{"background": "landscape", "garment": "garment", "kept_prop": "prop"}[kind]] = index
            self.references[slot] = dict(refs, action=action)
            return {"status": "done", "note": "Stage references ready for soulmancer_say."}
        except (ValueError, KeyError, TypeError):
            return {"status": "error", "error": "Use the stage reference numbers and a cast speaker."}

    def say(self, items):
        if self.closed or not self.stage.commands.empty() or self.session.stopping.is_set():
            return {"status": "stopped", "note": "End this turn."}
        data = {"lines": []} if self.next_part else self.scenes[-1].model_dump()
        pending = self.references.copy()
        try:
            for item in items:
                actor = self.actor(item.get("speaker") or item.get("actor") or self.speaker)
                if self.speaker and actor != self.actor(self.speaker):
                    return {"status": "error", "error": f"Only {self.speaker} speaks on this insert."}
                row = {**pending.pop(0, {}), **pending.pop(actor, {}), **item, "actor": actor}
                change = row.pop("change", "")
                if isinstance(change, str) and self.stage.production:
                    row["change"] = change.strip()[:240]
                if row.get("new_look") or row.get("scene_change"):
                    data["new_look"] = row["new_look"] = True
                if row.get("visible"):
                    # A later entrance must never change the opening cast of a queued batch.
                    row["visible"] = list(dict.fromkeys(self.actor(i) for i in row["visible"]))[:MAX_GROUP]
                    if not data["lines"]:
                        data["visible"] = row["visible"]
                for key in ("background", "landscape"):
                    if row.get(key) and not data.get(key) and not (data["lines"] and row.get("new_look")):
                        data[key] = row[key]
                if row.get("cutaway") and self.stage.play.cutaways and not data.get("cutaway"):
                    data["cutaway"] = {"after": len(data["lines"]), **row["cutaway"]}
                data["lines"].append(row)
            part = Scene.model_validate(data)
        except (ValueError, TypeError):
            return {"status": "error", "error": "Use cast names and a short speech for each line. Check reference numbers."}
        if not self.scenes and self.stage.cue and not self.speaker and not self.repeated_user_line:
            # One corrective response keeps the actor's outfit, setting and place
            # in the scene. Silently dropping a copied line would lose all three.
            def words(text):
                return re.findall(r"\w+", re.sub(r"\[[^]]*\]", "", text).casefold())

            performed = set()
            for entry in reversed(self.session.transcript):
                if entry["role"] == "director":
                    continue
                if not entry.get("user_spoken"):
                    break
                performed.add((entry.get("avatar"), tuple(words(entry["text"]))))
            for line in part.lines:
                if (self.session.cast_ids[line.actor-1], tuple(words(line.speech))) in performed:
                    self.repeated_user_line = True
                    return {"status": "error", "error": f"{line.speech} has already been spoken by the director in character. "
                            "Resend this exchange with new words for that line. Keep the staging and other lines."}
        # A local writer can replay an entire tool batch when it misses the
        # handoff. Commit the good prefix and leave any unwritten beats for later.
        batch = tuple((line.actor, line.speech.strip().casefold()) for line in part.lines[-len(items):])
        if len(batch) > 1 and batch in self.batches:
            self.closed = True
            return {"status": "done", "end_turn": True, "note": "Already queued. Do not repeat this exchange."}
        self.batches.add(batch)
        if self.next_part:
            self.scenes.append(part)
            self.next_part = False
        else:
            self.scenes[-1] = part
        self.references = pending
        # A full multi-line call is the exchange boundary when adjacent beats
        # are available. Single-speaker calls can still stack until soulmancer_listen.
        if self.following and len(items) > 1:
            return dict(self.listen(), lines=len(part.lines))
        return {"status": "queued", "lines": len(part.lines),
                "note": "Do not repeat queued lines. Finish this exchange with soulmancer_listen."}

    def listen(self):
        if not self.scenes:
            return {"status": "error", "error": "First call soulmancer_say with the next exchange."}
        if len(self.scenes) <= len(self.following):
            # A real tool boundary separates chapters even if the writer omits
            # optional staging fields. No intermediate model handoff is needed.
            self.next_part = True
            self.references.clear()
            upcoming = self.following[len(self.scenes) - 1]
            note = "Exchange queued. Call soulmancer_say now with all the lines for next_exchange. Stay in this turn."
            if upcoming.get("target_words") and not upcoming.get("rounds_remaining"):
                words = sum(len(re.sub(r"\[[^]]*\]", "", line.speech).split()) for line in self.scenes[-1].lines)
                if words > upcoming["target_words"] * 1.4:
                    note += f" Last exchange ran long at {words} words. Keep the next one within {upcoming['target_words']} words total."
            return {"status": "continue", "next_exchange": upcoming, "note": note}
        self.closed = True
        return {"status": "done", "end_turn": True, "note": "Exchange queued for playback."}


def photo(source):
    from PIL import Image, ImageOps
    try:
        with Image.open(source) as image:
            if image.width * image.height > 24000000:
                raise ValueError("Choose an image up to 24 megapixels.")
            image.thumbnail((1536, 1536))
            data = io.BytesIO()
            ImageOps.exif_transpose(image).convert("RGB").save(data, "JPEG", quality=94)
            return data.getvalue()
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Choose a readable stage image up to 24 megapixels.") from error


def wait(session, job, commands=None):
    while not session.stopping.is_set() and (commands is None or commands.empty()):
        try:
            return job.result(timeout=.2)
        except TimeoutError:
            continue
    job.cancel()
    return job.result()


def play_folder(store, conversation):
    return store.media / f"theater-{conversation}"


def play_workspace(client, store, conversation, title=""):
    # A template starts another conversation. Revisions, retakes and renders keep
    # their original gallery, independent of the selected WanGP workspace.
    folder = str(play_folder(store, conversation))
    if title.strip():
        return client.ensure_workspace(" ".join(title.split())[:120].rstrip(), folder, rename=True)
    return client.ensure_workspace(conversation, folder)


def media_workshop(client, store, conversation, required_models):
    return client.web_session(play_workspace(client, store, conversation), required_models=required_models)


def generate_media(workshop, settings, media, template, stopped, activity=None):
    job = workshop.submit_task(settings, callbacks=activity)
    while not stopped():
        try:
            result = job.result(timeout=.2)
            break
        except TimeoutError:
            continue
    else:
        job.cancel()
        job.result()
        return None
    if stopped():
        return None
    path = next((a.path for a in result.artifacts if a.path and a.media_type == media), None)
    if not path:
        types = {"image": (".png", ".jpg", ".jpeg", ".webp"), "video": (".mp4", ".mov", ".mkv", ".webm"),
                 "audio": (".wav", ".mp3", ".flac", ".m4a", ".ogg")}[media]
        path = next((p for p in result.generated_files if str(p).lower().endswith(types)), None)
    if not result.success or not path:
        raise RuntimeError(f"Could not generate {media} with {template}. {str(result.errors[:1])[:240]}")
    return Path(path)


class Theater:
    solo = SOLO

    def __init__(self, play, uploads=(), archive=None, *, saved_review=None):
        keys = [key for key in play.cast if key]
        if len(set(keys)) != len(keys) or not play.brief.strip():
            raise ValueError("Give the production a premise and choose each avatar only once.")
        names = [c.name.strip().casefold() for c in play.casting if c.name.strip()]
        if len(play.casting) > len(play.cast) or len(set(names)) != len(names):
            raise ValueError("Give each role a different name or leave it blank.")
        self.archive = archive
        self.saved_review = saved_review
        self.turn = None
        self.direction_marks = None
        self.cutaway = None
        self.template = None
        self.templates = {}
        self.assets = {}
        self.missing = set()
        self.uploaded = set()
        self.review_dir = None
        self.prepare_action = None
        self.production = None
        self.preparing_notes = None
        self.render_context = None
        self.revision = 0
        self.review_error = ""
        self.requested = []
        self.feedback = ""
        self.pending_voices = set()
        if not archive and not saved_review and len(uploads) != len(play.references):
            raise ValueError("Provide one image for each stage reference.")
        self.play = play
        self.plain_stage = play.free_stage and not play.references and len(play.cast) <= MAX_GROUP and not play.draft_video
        self.auto_continue = not play.free_stage
        self.continue_on_resume = False
        self.wake = threading.Event()
        self.uploads = [photo(source) for source in uploads]
        self.images = {}
        self.cast = []
        self.draft = None
        self.visible = []
        self.seen = {}
        self.heard = {}
        self.rewind_pending = False
        self.review = queue.Queue(maxsize=1)
        self.phase, self.scene = "writing", 0
        self.commands = queue.Queue()
        self.queued = []
        self.cue = ""
        self.notes = []
        self.encore = False
        self.rounds_left = 0
        self.round_request = ""
        self.exchange = 1
        self.setting = None
        self.costumes = {}
        self.changes = {"background": 0}
        self.applied = {}
        self.processing = None
        self.insert_kind = "line"
        self.user_actor = None
        self.edit = None
        self.preview = None
        self.current_scene = None

    def describe(self):
        return dict(phase=self.phase, free_stage=self.play.free_stage, auto_continue=self.auto_continue,
                    cutaway=self.cutaway, card_motion=self.play.card_motion, draft_video=self.play.draft_video, title=self.draft.title if self.draft else "", scene=self.scene,
                    scenes=len(self.draft.chapters) if self.draft else 0, cast=self.cast, revision=self.revision,
                    visible=[self.cast[i-1]["id"] for i in self.visible], processing=self.processing, queued=self.queued.copy(),
                    **({"draft": self.draft.model_dump(), "slots": self.play.cast, "resumed": bool(self.saved_review),
                        "changes": [change.model_dump() for change in self.requested], "feedback": self.feedback, "error": self.review_error,
                        "references": [r.model_dump() for r in self.play.references],
                        "assets": [{item: self._source((i, item)) for item in ("portrait", "voice")}
                                   for i in range(1, len(self.play.cast)+1)]} if self.phase == "review" else {}))

    def update(self, session, phase):
        self.phase = phase
        if phase in ("playing", "finished", "waiting"):
            self.processing = None
        session.service.publish({"type": "theater", "conversation": session.conversation_id, "theater": self.describe()})

    @property
    def exchanges(self):
        # A director may collapse the draft to a single long chapter. Keep opportunities to react.
        return math.ceil(self.play.seconds / (45 * len(self.draft.chapters)))

    def _change_due(self, strength):
        # A fraction of opportunities, independent of the number of chapters in the play.
        index = (self.scene - 1) * self.exchanges + self.exchange - 1
        return index <= 0 or (index * strength + 2) // 4 > ((index - 1) * strength + 2) // 4

    def _staging_prompt(self):
        if self.play.free_stage or self.cue or self.round_request:
            return ("Follow the director's change of place or clothes immediately. Supply background for a move and "
                    "outfit on the wearer's first line. Keep all other details unchanged.")
        def instruction(subject, strength):
            if self.scene == self.exchange == 1:
                return f"Establish the {subject}."
            if not self._change_due(strength):
                return f"Keep the current {subject}."
            return f"{STRENGTH[strength]} variation in {subject}. Design a fitting change."
        setting, costumes = instruction("setting", self.play.backgrounds), instruction("costumes", self.play.costumes)
        if self.production and self.exchange == 1 and not self.encore:
            beat = self.production.beats[self.scene - 1]
            if beat.setting:
                setting = "Stage the required setting from this beat unless superseded by the director."
            if beat.wardrobe:
                costumes = "Apply this beat's required wardrobe change unless superseded by the director."
        return setting + " " + costumes

    def _performed(self, session):
        # The visible text may be ahead of the sound when the director cuts in.
        return [(e["name"], self._heard_text(e)) for e in session.transcript if e["role"] == "avatar"]

    def _heard_text(self, entry):
        if "heard" in entry:
            return entry["heard"].rstrip("…") + "…"
        return self.heard.get(entry.get("line_number"), entry["text"])

    def _beat(self):
        return "" if self.encore else re.sub(rf"^\s*(?:chapter|act|scene)\s+{_NUMBER}\b[\s:.\-–—]*", "",
                                       self.draft.chapters[self.scene-1], flags=re.I)

    def _disclosure(self):
        if not self.production or self.encore or self.cue or self.rounds_left:
            return {}
        beat = self.production.beats[self.scene - 1]
        instructions = {}
        if beat.withhold:
            instructions["withhold"] = beat.withhold
        if beat.cover and self.exchange == 1:
            instructions["cover"] = beat.cover
        if beat.reveal and self.exchange == self.exchanges:
            instructions["reveal_source"] = self.production.reveal(self.scene)
        if self.exchange == 1:
            instructions["play_now"] = beat.action
        if beat.plant and self.exchange == self.exchanges:
            instructions["set_up_next"] = beat.plant
        if self.exchanges > 1:
            instructions["focus"] = ("Develop the setup. Hold the outcome for the last exchange."
                                     if self.exchange < self.exchanges else "Finish the action and earn its outcome now.")
        return instructions

    def _stage_state(self, session):
        # Keep the system prefix stable. This runtime update follows earlier turns
        # and corrects any interrupted or rewound dialogue still in their tool calls.
        remaining = max(1, (len(self.draft.chapters) - self.scene + 1) * self.exchanges - self.exchange + 1)
        shown = sum(e.get("seconds", 0) for e in session.transcript if e.get("cutaway"))
        seconds = min(45, max(8, round((self.play.seconds - shown - sum(session.line_seconds.values())) / remaining)))
        state = dict(current_chapter=self.scene, exchange=self.exchange, events=self.cue or self._beat(),
                     finish_these_events=self.exchange == self.exchanges, final_exchange=remaining == 1,
                     encore=self.encore, target_words=round(seconds * 2.2), target_lines=max(2, round(seconds / 5)),
                     staging=self._staging_prompt(), visible=self.visible, earlier_directions=self.notes,
                     actors_yet_to_speak=[i for i in range(1, len(self.play.cast)+1) if i not in self.seen],
                     performed=[f"{name}: {text}" for name, text in self._performed(session)])
        def describe(value):
            return value[1] if isinstance(value, tuple) else value
        state["current_setting"] = describe(self.setting)
        if self.production:
            state["established"] = production.continuity(session.transcript, self.heard)
            state.update(self._disclosure())
        state["current_costumes"] = {self.cast[n-1]["name"]: describe(value) for n, value in self.costumes.items() if value and n <= len(self.cast)}
        if self.rounds_left:
            state.update(events=self.cue or self.round_request, rounds_remaining=self.rounds_left,
                         final_exchange=self.rounds_left == 1 and (self.encore or remaining == 1),
                         finish_these_events=self.rounds_left == 1, target_words=44, target_lines=max(2, len(self.visible)))
        if self.play.cutaways:
            state["already_shown"] = [e["name"] for e in session.transcript if e.get("cutaway")]
        if self.play.free_stage:
            # Free Stage has no duration. A word quota competes with the
            # director's explicit timing, even on a two-word greeting.
            state.pop("target_words")
            state.pop("target_lines")
            state.update(final_exchange=False, events=self.cue or self.round_request or
                         "Continue from the performed lines and director's instructions.")
        return state

    def _prompt(self, session, proposal):
        data = {"brief": self.play.brief, "references": [
            {"id": i, "use": kind, "label": label} for i, (_, label, kind) in self.images.items()]}
        seconds = self.play.seconds
        count = len(self.play.cast)
        if not self.play.free_stage:
            data["dialogue_style"] = production.style(self.play)
        if proposal:
            slots = []
            for i, actor in enumerate(session.avatars):
                request = self.play.casting_for(i)
                slot = {"slot": i+1, "character": request.name.strip(), "direction": request.description.strip()}
                if actor.get("portrait"):
                    slot.update(character=slot["character"] or actor["name"], look=actor.get("look", ""),
                                personality=actor.get("personality", ""))
                slots.append(slot)
            data["actors in slot order"] = slots
            cast_example = {slot["slot"]: dict(character=slot["character"] or f"Name {slot['slot']}", portrait="...",
                                               personality="...", voice_description="...", sample_text="...") for slot in slots}
            if self.template:
                data["previous_cast"] = [r.model_dump() for r in self.template[1].cast]
            task = f"""Propose a complete story for a {seconds} second stage play and exactly {count} characters.
Plan {max(1, round(seconds / 60))} chapters. Outline events and outcomes only, in indirect speech.
Budget about two spoken words per second. Limit the cast's problems to what can be resolved in this time.
Establish trust, motives and promises before betraying them. Leave time to act out the decisive choice.
Each chapter must be a concrete sentence about these characters: who acts, what changes, and what is at stake.
Write specific events, including the final outcome. Never use generic chapter labels or placeholder text.
No quotations, sample lines or scripted dialogue anywhere in the outline.
Include every slot in order. Use its exact character name throughout. Infer missing names from the role direction
and story. All names must be distinct. Keep assigned looks. Apply each direction to the role and its personality.
Keep everything an assigned personality says about how the character talks (dialect, slang, bluntness, favourite expressions), in its own words.
For each role write a solo English portrait and a concise English voice_description, even for an assigned avatar.
Match the portrait's age, sex and physical presence. Follow explicit casting directions first.
Voice design hears ONLY voice_description and sample_text. Begin with exactly "Female voice" for a woman
or "Male voice" for a man, followed by the age. Never mix male and female directions for one role.
Use a neutral or non-human voice when requested or appropriate for the character,
then vocal register and resonance. Give one distinctive texture, pace, accent and attitude in 20–35 words.
For a powerful mature male figure prefer a deep, full chest voice with weight and authority. Avoid contradictory
pitch or delivery cues, visual details, preset names and lists of changing emotions.
Write a unique sample_text for each voice, in the language of the story. A private audition, 24–32 words,
in character, spoken directly to someone about something this character cares about. Show their vocabulary
and feeling. Plain spoken words only, no name labels, stage directions or brackets. Keep it out of the story.
Write the story including conflict, twist and ending for director review.
Suggest up to four important physical props the characters could hold. Omit scenery, costumes, people,
objects already supplied as references, and objects that do not matter to the plot. Each prop has a short label
and an English visual description of the object alone. Return an empty props array if none are needed.
No dialogue yet in the chapters. Put these five fields directly in the tool's arguments object.
Use one cast object keyed by slot number from "1" to "{count}". Each key holds one character.
{{"title":"...","story":"...","chapters":["...","..."],"props":[{{"label":"...","description":"..."}}],"cast":{json.dumps(cast_example, ensure_ascii=False)}}}"""
        else:
            if self.play.free_stage:
                data["approved_production"] = {"title": self.draft.title, "format": "Free Stage"}
                pacing = "Use the director's requested speakers and length. Default to a brief, natural exchange."
            else:
                data["approved_production"] = {"title": self.draft.title, "story": self.draft.story,
                                               "chapters": self.draft.chapters, "duration_seconds": seconds,
                                               "casting": [c.model_dump() for c in self.play.casting]}
                pacing = ("Use the latest runtime state. Play its events only. Divide target_words among target_lines. "
                          "Average about eleven spoken words per line. Mix quick replies with occasional longer lines. "
                          "Give each line one thought. Save room for the consequences and ending. "
                          "In the final exchange show the decisive action, its result and a personal reaction.")
            if self.production:
                data["production_notes"] = self.production.for_writer(self.draft)
                data["approved_production"]["story"] = dict(enumerate(self.production.facts, 1))
            data["cast"] = [
                {"actor": i, "name": role.character,
                 "voice_direction": role.voice_description,
                 "character": character_brief(dict(actor, name=role.character, personality=role.personality, look=role.portrait))}
                for i, (role, actor) in enumerate(zip(self.draft.cast, session.avatars), 1)]
            task = f"""Play the full current exchange. The plan is private. Chapters are pacing instructions for you alone.
Characters live inside the story. Never mention chapters, the outline, elapsed time, the director, or production instructions.
The story is background for you. Play ONLY the current events through choices and reactions.
Each character only knows what they have witnessed or learned. Never reveal future events.
Only performed dialogue happened. A trailing ellipsis means interrupted. Start with a NEW line.
On rewind, playback.retained is the performed part after the restored prompt. Ignore discarded lines,
the unheard end of a partial line, and any unperformed plans from the old exchange.
Treat the most recent direction as binding, even when it contradicts the outline.
A direction can extend the story, redirect its outcome, change the set or clothes, or combine these.
Apply queued instructions in order. Lines attributed to a cast member have already been performed.
When rounds_remaining is present, play ONE fresh exchange of several lines per soulmancer_listen.
Develop the new story over the requested rounds, even after curtain call. Resolve it on the last one.
Give each actor a distinct rhythm and a want they may be hiding. React to a specific word or detail from the last speaker.
Let them dodge, tease, interrupt or change their mind. Avoid slogans, plot summaries and generic declarations.
{SPEECH_GUIDANCE}
Use cues in speech throughout the exchange. Choose the emotion behind the words and match the face in action.
{GESTURE_GUIDANCE}
{pacing}
If final_exchange is true, conclude the story. Otherwise leave later chapters unspoken. If encore is true,
add a short epilogue based entirely on the new direction. Explicit director requests override pacing and events.
Exactly {count} actors numbered 1 to {count} in approved order. Give priority to actors yet to speak.
The last line from a director playing an actor is already performed. Have someone else respond if possible.
No narration or speaker names in speech. Set visible on the opening line and when someone enters or exits.
List only those present for that line, including the speaker, in stable left-to-right order. Keep returning
speakers on the same side. Use up to {MAX_GROUP} people. Leave unused places empty and delay entrances until needed.
Use one shared setting. Follow staging for discretionary changes only. A director's request or a real
change of place or clothing in the dialogue ALWAYS overrides automatic variation. Stage it visually:
put new_look:true and an English background description in the first affected soulmancer_say line.
If Zeus flies up to the sky, set background to "Open blue sky high above sunlit clouds, distant ground far below".
For a costume change give the wearer a line with new_look:true and outfit describing the complete new clothing.
Use the actual visual fields even if the change is also mentioned aloud. Do not just describe the change in speech or action.
Leave unchanged background and clothing fields out. Mentions of places in memories or wishes do not move the cast.
Each actor is filmed alone. Write action in English as <Subject1>'s facial expression or small gesture.
Always use <Subject1> for the current speaker, even for actors 2 and up. Keep the speaker's mouth visible.
Never put another character, name, shared action or physical contact in action, outfit or background.
Use scenery alone for background, clothing alone for outfit. Use supplied images by numeric ID.
landscape is a background, garment is clothing, prop is an object. Omit unused fields.
{GROUP_BATCH}
This is live performance now. Use the actual soulmancer_say tool. No JSON reply, no narrated script.
Use the approved name as speaker. Stack as many lines as the current events and time budget allow.
Prefer a single soulmancer_say with all the dialogue in performance order. Use additional soulmancer_say calls
in this same turn if needed. Do not stop after each reply or change of speaker. Keep thoughts brief.
Stage directions like visible (an array of up to three names), landscape, garment and prop are optional
fields INSIDE a lines entry. Suggested props are not stage references.
{"For supplied images soulmancer_show accepts only the listed stage reference numbers as ids." if self.images else "There are no stage images. Omit landscape, garment and prop. Begin with soulmancer_say."}
The playback record in the latest runtime state is authoritative. Earlier tool calls may have been interrupted,
replaced, rewound or queued for a discarded future. Never build on anything missing from performed.
Put a complete exchange in one soulmancer_say call. If a tool returns next_exchange, immediately play those
events with the next soulmancer_say in this same turn. Treat your queued exchanges as the lead-in.
Call soulmancer_listen when the result says queued. Stop when the result says done. No commentary."""
            if not self.play.free_stage:
                task += ("\nFollow dialogue_style in every spoken line. Consider every speaker independently. "
                         "Use light cues for emotional turns. Keep unmarked conversational lines between them.")
            if self.production:
                task += "\n" + production.WRITING
            if self.play.free_stage:
                task += """
This is an open stage. Follow the director's latest instructions and the dialogue already performed.
For very short replies use a few words per speaker. End the exchange without adding a conclusion unless requested."""
            if self.play.cutaways:
                task += """
Optional field "cutaway" INSIDE a lines entry stages ONE silent visual or a musical interlude between lines.
Use it for a requested shot or an important reveal that cannot be acted in close-up. Omit for ordinary dialogue.
Example: "cutaway":{"kind":"image","after":1,"prompt":"A wide view of the flooded observatory at dusk","seconds":5}
Use kind image, video or music. Write a self-contained generation prompt. No dialogue, captions or avatar names.
Set after to the number of lines before the cutaway (0 opens the exchange). Images hold for 2–20 seconds, default 5.
Never repeat an earlier cutaway. Characters must not mention showing, making or watching media, a screen or a table of files."""
        return f"""{task}
Write in the language of the brief. {"Submit the plan with the requested tool." if proposal else "Use the Soulmancer tools."}
Director's inputs:
{json.dumps(data, ensure_ascii=False)}"""

    def _parse_proposal(self, plan):
        cast = plan.get("cast")
        if isinstance(cast, dict):
            slots = [str(i+1) for i in range(len(self.play.cast))]
            if set(cast) != set(slots):
                raise ValueError(f"Supply a cast member for each slot from 1 to {len(slots)}.")
            plan = dict(plan, cast=[cast[key] for key in slots])
        draft = Draft.model_validate(plan)
        if len(draft.cast) != len(self.play.cast):
            raise ValueError(f"Return exactly {len(self.play.cast)} characters.")
        samples = [r.sample_text.strip().casefold() for r in draft.cast if r.sample_text.strip()]
        if len(set(samples)) != len(samples):
            raise ValueError("Write different audition words for each character.")
        if any(part.strip().casefold() in ("", "...", "…", "opening and key events", "climax and resolution")
               for part in draft.chapters):
            raise ValueError("Replace every chapter placeholder with a concrete event involving the cast.")
        return draft

    def _fresh_lines(self, session, scene):
        # Small local writers sometimes copy the preceding actor's line into their answer.
        def words(text):
            return tuple(re.findall(r"\w+", re.sub(r"\[[^]]*\]", "", text).casefold()))

        def sentences(text):
            return re.split(r"(?<=[.!?…])\s+", text.strip())

        recent = {words(part) for _, text in self._performed(session)[-12:] for part in [text, *sentences(text)]}

        def repeated(part):
            key = words(part)
            if len(key) < 4:
                return False
            # After a cut, the writer sometimes repeats a short sentence with a new lead-in.
            if self.cue and 8 <= len(key) <= 12 and any(prev[-8:] == key[-8:] for prev in recent):
                return True
            return key in recent

        fresh = []
        for line in scene.lines:
            speech = " ".join(part for part in sentences(line.speech) if not _CHAPTER.search(part) and not repeated(part))
            key = words(speech)
            if key and (len(key) < 4 or key not in recent):
                # If a sentence was removed it might have been the only evidence for the change.
                fresh.append(line.model_copy(update={"speech": speech, "change": line.change if speech == line.speech.strip() else ""}))
                recent.add(key)
        if not fresh:
            raise ValueError("Continue with new dialogue. The performed lines have already been said.")
        # A writer can return an entire exchange for a request for one line. Keep the line
        # closest to the requested topic, even when it came after an unsolicited lead-in.
        if self.notes and self.cue == self.notes[-1] and re.search(r"\b(?:one|1|a single) (?:short |brief )?line\b", self.cue, re.I):
            topic = {word for word in words(self.cue) if len(word) > 2}
            fresh = [max(fresh, key=lambda line: len(topic.intersection(words(line.speech))))]
        if fresh[0].new_look and (fresh[0].background or fresh[0].landscape):
            scene.background, scene.landscape = fresh[0].background, fresh[0].landscape
        scene.lines = fresh
        return scene

    def _prepare_with_deepy(self, session, request, instructions, *, revise=None, media=()):
        """The review is one native plugin action. Each render is a nested wangp_generate call."""
        prepared = failure = None
        instructions += f"""
Use the wangp_plugins tool exactly once with plugin="soulmancer", action="prepare".
Supply arguments in the format above, containing only {"changes" if revise else "title, story, chapters, props and cast"}.
The tool renders the requested previews. No written answer or code fence."""

        def prepare(ctx, plan, changes):
            nonlocal prepared, failure
            if prepared or failure or ctx.cancelled() or session.stopping.is_set():
                return {"status": "done", "end_turn": True, "note": "The review request has ended."}
            replace = set()
            if revise:
                if plan is not None or changes is None:
                    raise ValueError("Supply only the requested changes.")
                candidate = revise(changes, replace)
            else:
                if changes is not None or plan is None:
                    raise ValueError("Supply the full story and cast in plan.")
                candidate = self._assign_cast(session, self._parse_proposal(plan), False)
                self._validate(session, candidate)
            if any(not role.sample_text.strip() for role in candidate.cast if role.voice == "design"):
                raise ValueError("Include a unique sample_text for each designed voice.")
            if not revise:
                self.update(session, "preparing")
            self.render_context = ctx
            try:
                if not self._render_review(session, candidate, replace):
                    return {"status": "interrupted"}
                prepared = candidate
            except (OSError, RuntimeError, ValueError) as error:
                failure = error
                return {"status": "error", "error": str(error)}
            finally:
                self.render_context = None
            return {"status": "done", "end_turn": True, "title": prepared.title,
                    "cast": [r.character for r in prepared.cast], "note": "Ready for director review."}

        self.prepare_action = prepare
        try:
            with session.plugin.deepy.run(request, media=media, engine=session.engine,
                    required_models=template_models("gen_image", "gen_speech_from_description"),
                    deferred_tools=("wangp_plugins:soulmancer:prepare",), instructions=instructions,
                    **session.writer_options()) as job:
                result = wait(session, job)
        finally:
            self.prepare_action = None
        if session.stopping.is_set() or result.cancelled:
            return None
        if failure:
            raise failure
        if not prepared:
            raise ValueError(result.error or "Deepy did not submit the requested production for review.")
        return prepared

    def _request(self, session, request, instructions, *, turn, state):
        # Write-ahead uses a copy of the stage. Registered tools enter via the live session.
        stage = session.theater or self
        options = {}
        # Remember the input to the whole writer job. Its output can
        # contain several future chapters, even in one soulmancer_say.
        if stage.rewind_pending or turn.speaker:
            rows = session.store.transcript(session.conversation_id)
            if turn.speaker:
                rows = rows[:next(i for i, row in enumerate(rows) if row["id"] == state["insert_after"]) + 1]
            mark, state["playback"] = session.checkpoints.rewind(rows, session.playback.last_number)
            if mark is not None:
                options["rewind"] = mark
        if not turn.speaker:
            options["on_prompt_checkpoint"] = session.checkpoints.receiver()
        stage.turn = turn
        try:
            with session.plugin.deepy.run(request, engine=session.engine,
                    beside_generation=True, turn_state=state, **options,
                    deferred_tools=("soulmancer_say", "soulmancer_show", "soulmancer_listen") if self.images else ("soulmancer_say", "soulmancer_listen"),
                    **session.writer_options(), instructions=instructions) as job:
                result = wait(session, job, self.commands)
        finally:
            stage.turn = None
        if session.stopping.is_set() or not self.commands.empty():
            return None, job
        if result.status != "done":
            raise RuntimeError(result.error or "Deepy stopped writing the story.")
        if not turn.speaker:
            stage.rewind_pending = False
        return result, job

    def _following(self, state):
        """Share a writer turn across about 75 seconds of short chapters.
        Keep director requests, encores and multi-exchange chapters independent."""
        following = []
        if self.rounds_left:
            # Estimate batch size locally even when the director sets the pace.
            pacing = {} if self.play.free_stage else dict(target_lines=state["target_lines"], target_words=state["target_words"])
            for offset in range(1, min(self.rounds_left, max(1, 165 // state.get("target_words", 44)))):
                left = self.rounds_left - offset
                following.append(dict(current_chapter=self.scene, events=self.round_request, rounds_remaining=left,
                                      **pacing, finish_these_events=left == 1, final_exchange=not self.play.free_stage and left == 1 and (
                                          self.encore or self.scene == len(self.draft.chapters) and self.exchange == self.exchanges)))
        elif self.auto_continue and not self.play.free_stage and not self.cue and not self.encore:
            count = 165 // state["target_words"]  # 75 s at 2.2 words/s
            writer = copy(self)
            for _ in range(1, count):
                upcoming = writer._next_exchange()
                if not upcoming:
                    break
                writer.scene, writer.exchange = upcoming
                following.append(dict(current_chapter=writer.scene, exchange=writer.exchange, events=writer._beat(),
                                      finish_these_events=writer.exchange == writer.exchanges,
                                      staging=writer._staging_prompt(), target_lines=state["target_lines"],
                                      target_words=state["target_words"], final_exchange=writer._next_exchange() is None,
                                      **writer._disclosure()))
        return following

    def write(self, session):
        instructions = self._prompt(session, False)
        request = self.cue or ("Begin the production." if self.scene == self.exchange == 1 else "Continue the production.")
        state = self._stage_state(session)
        following = self._following(state)
        start = time.perf_counter()
        marks = self.direction_marks or {"input": start, "heard": start}
        for attempt in range(2):
            if session.stopping.is_set() or not self.commands.empty():
                return None
            turn = StageTurn(session, self, following=following)
            result, job = self._request(session, request, instructions, turn=turn, state=state)
            if result is None:
                return None
            try:
                if not turn.scene:
                    raise ValueError("Call soulmancer_say with the next lines. Written replies are silent.")
                scene = self._fresh_lines(session, turn.scene)
                self._required_setting(scene, state)
                if self.cue:
                    scene.new_look = True
                tail = scene
                for part, upcoming in zip(turn.scenes[1:], following):
                    tail._following = self._fresh_lines(session, part)
                    tail = tail._following
                    self._required_setting(tail, upcoming)
                session.mark_script(marks, job)
                scene._marks = marks
                return scene
            except ValueError as error:
                reason = str(error)
                if attempt:
                    raise ValueError(f"Deepy could not prepare the next part of the production. {reason}") from error
                instructions += f"\nCorrect the previous error. {reason}"

    def _required_setting(self, scene, state):
        # A required entrance survives a zero variation slider. Never force the original set back
        # after a redirection or override a landscape selected by the director or the writer.
        if not self.production or self.notes or self.cue or self.encore or self.rounds_left or state.get("exchange") != 1:
            return
        setting = self.production.beats[state["current_chapter"] - 1].setting
        if setting and not scene.landscape:
            scene.background = scene.background or setting
            scene.new_look = True

    def _validate(self, session, draft):
        if len(draft.cast) != len(session.avatars) or len({r.character.strip().lower() for r in draft.cast}) != len(draft.cast):
            raise ValueError("Give each cast member a different name.")
        if any(not item.strip() or len(item) > 800 for item in draft.chapters) or not draft.story.strip() or not draft.title.strip():
            raise ValueError("Complete the story and chapter outline.")
        for role, actor in zip(draft.cast, session.avatars):
            role.character = role.character.strip()
            if not role.character or not role.personality.strip() or not role.portrait.strip():
                raise ValueError("Complete every character description.")
            if role.voice == "design":
                if not role.voice_description.strip():
                    raise ValueError(f"Describe how {role.character} should sound.")
                role.voice_description = role.voice_description.strip()
            elif role.voice != actor.get("voice") or not actor.get("portrait"):
                raise ValueError("Choose a voice for each actor.")

    def _source(self, key):
        if key in self.missing:
            return "missing"
        if key in self.uploaded:
            return "uploaded"
        return "created" if key in self.assets else "usual"

    def _check_review(self, session, revision):
        if self.phase != "review" or session.stopping.is_set() or revision is not None and revision != self.revision:
            raise ValueError("This review is out of date. Reopen the current cast.")

    def edit_asset(self, session, revision, slot, item, upload=None):
        """Only files in this review are disposable. Never remove an avatar's or template's source."""
        with session.playback.lock:
            self._check_review(session, revision)
            if item not in ("portrait", "voice") or not 1 <= slot <= len(self.play.cast):
                raise ValueError("Choose a portrait or a voice from this cast.")
            key = slot, item
            previous = self.assets.get(key)
            if upload:
                path = self.review_dir / f"upload-{self.revision+1}-{slot}"
                if item == "portrait":
                    path = path.with_suffix(".jpg")
                    path.write_bytes(photo(upload.file))
                else:
                    path = path.with_suffix(".wav")
                    session.store._store_sample(path, upload.file.read(), upload.filename)
                self.assets[key] = path
                self.uploaded.add(key)
                self.missing.discard(key)
            else:
                self.assets.pop(key, None)
                self.uploaded.discard(key)
                self.missing.add(key)
            if previous:
                try:
                    previous.unlink(missing_ok=True)
                except PermissionError:
                    pass  # a browser may still be reading it; the private review folder is removed on exit
            if item == "voice":
                self.draft.cast[slot-1].voice = "design"
            self.revision += 1
            return self.describe()

    def _needed(self, draft, replace=()):
        for i, role in enumerate(draft.cast, 1):
            if not self.play.cast[i-1] or (i, "portrait") in self.missing or (i, "portrait") in self.assets or (i, "portrait") in replace:
                yield (i, "portrait"), role.portrait
            if role.voice == "design":
                yield (i, "voice"), role.voice_description

    def _update_images(self, session, stage, uploads):
        if sum(not ref.source for ref in stage.references) != len(uploads):
            raise ValueError("Provide the new stage images.")
        images, files = [], iter(uploads)
        for ref in stage.references:
            if ref.source and ref.source not in self.images:
                raise ValueError("This stage image is no longer available.")
            data = Path(self.images[ref.source][0]).read_bytes() if ref.source else photo(next(files))
            images.append((data, ref.label, ref.kind))
        # Read all retained references before renumbering them, including after a deletion.
        for i, (data, label, kind) in enumerate(images, 1):
            path = session.session_dir / f"reference-{i}.jpg"
            if stage.references[i-1].source != i:
                path.write_bytes(data)
            self.images[i] = (str(path), label, kind)
        for i in range(len(images)+1, len(self.images)+1):
            Path(self.images.pop(i)[0]).unlink(missing_ok=True)
        self.play.references = [Reference(label=ref.label, kind=ref.kind, suggestion=ref.suggestion if ref.kind=="kept_prop" else 0)
                                for ref in stage.references]
        session.store._write_json(session.session_dir / "request.json", self.play.model_dump())

    @classmethod
    def resume_review(cls, store, conversation):
        info = store.conversation_info(conversation)
        name = info.get("review_draft", "")
        if not info.get("theater") or not re.fullmatch(r"draft-[a-f0-9]{32}", name):
            raise ValueError("Choose a saved production draft.")
        folder = store.conversation_dir(conversation) / name
        data = store._read_json(folder / "review.json")
        if not data:
            raise ValueError("This production draft is unavailable.")
        play = Play.model_validate(data["inputs"])
        stage = cls(play, saved_review=folder)
        stage.draft = ReviewOutline.model_validate(data["outline"])
        if len(stage.draft.cast) != len(play.cast) or len(info["cast"]) != len(play.cast):
            raise ValueError("The saved cast does not match the production.")
        notes = Revisions.model_validate(data["notes"])
        stage.feedback, stage.requested = notes.feedback, notes.changes
        stage.revision = data["revision"]
        for i, sources in enumerate(data["assets"], 1):
            for item, suffix in (("portrait", "jpg"), ("voice", "wav")):
                source = sources[item]
                if source == "missing":
                    stage.missing.add((i, item))
                elif source != "usual":
                    path = folder / f"actor-{i}.{suffix}"
                    if not path.is_file():
                        stage.missing.add((i, item))
                    else:
                        stage.assets[i, item] = path
                        if source == "uploaded":
                            stage.uploaded.add((i, item))
        stage.uploads = [(folder / f"reference-{i}.jpg").read_bytes() for i in range(1, len(play.references)+1)]
        return stage

    def _save_review(self, session, draft, notes):
        # Publish only a complete snapshot. Editing a reopened draft never touches
        # the previous save until the director saves again or starts the play.
        store, root = session.store, session.session_dir
        info = store.conversation_info(session.conversation_id)
        title = draft.title.strip() or self.draft.title.strip() or "Untitled production"
        folder = root / f"draft-{uuid.uuid4().hex}"
        folder.mkdir()
        try:
            for (slot, _), source in self.assets.items():
                shutil.copyfile(source, folder / f"actor-{slot}{source.suffix}")
            for i, (path, _, _) in self.images.items():
                shutil.copyfile(path, folder / f"reference-{i}.jpg")
            store._write_json(folder / "review.json", dict(
                inputs=self.play.model_dump(), outline=draft.model_dump(), revision=self.revision,
                notes=notes.model_dump(), assets=self.describe()["assets"]))
            session.theater_workspace = play_workspace(session.plugin.deepy, store, session.conversation_id, title)
            store._write_json(folder / "conversation.json", dict(info, title=title, review_draft=folder.name))
            (folder / "conversation.json").replace(root / "conversation.json")
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        if self.saved_review:
            shutil.rmtree(self.saved_review, ignore_errors=True)
        self.update(session, "saved")
        session.keep_models = True
        session.stop()

    def approve(self, session, draft, *, revision=None, revisions=None, stage=None, uploads=(), save_draft=False):
        with session.playback.lock:
            self._check_review(session, revision)
            if not save_draft:
                self._validate(session, draft)
            if len(draft.cast) != len(self.draft.cast):
                raise ValueError("Keep the cast size from the current review.")
            if any(a.voice != b.voice for a, b in zip(self.draft.cast, draft.cast)):
                raise ValueError("Remove or replace the voice on its cast card first.")
            draft.props = self.draft.props
            changes = revisions.changes if revisions else []
            allowed = self.missing | {(0, "story")} | {(i, "personality") for i in range(1, len(draft.cast)+1)}
            allowed.update((i, "prop") for i in range(1, len(draft.props)+1))
            keys = {(c.slot, c.item) for c in changes}
            if len(keys) != len(changes) or not keys <= allowed:
                raise ValueError("Select an available prop or an empty slot for a portrait or voice.")
            refs = stage.references if stage is not None else self.play.references
            selected = {i for i, item in keys if item == "prop"}
            existing = {r.suggestion for r in refs if r.kind == "kept_prop"}
            if revisions and revisions.suggest and draft.props:
                raise ValueError("This production already has prop suggestions.")
            if not save_draft and len(refs) + len(selected - existing) > 6:
                raise ValueError("Keep up to six stage images, including the selected props.")
            missing = self.missing or {key for key, _ in self._needed(draft) if key not in self.assets}
            if not save_draft and revisions is None and missing:
                raise ValueError("Fill every missing portrait and voice before starting the production.")
            if not save_draft and revisions is not None and not (changes or missing or revisions.feedback.strip() or revisions.suggest):
                raise ValueError("Remove an item or describe a change first.")
            if stage is not None:
                self._update_images(session, stage, uploads)
            if save_draft:
                self._save_review(session, draft, revisions or Revisions())
                return
            self.update(session, "revising" if revisions is not None else "preparing")
            self.review.put_nowait((draft, revisions))

    def _revise(self, session, draft, changes, feedback="", suggest=False):
        """Deepy can only patch the fields explicitly requested by the director."""
        prompt = f"""Revise this production for the director. The original cast stays in the same one-based slot order.
Change ONLY items named in the director feedback or targeted requests. Keep all other material exactly as approved.
Submit a changes array. Each change needs slot, item and replacement value.
For targeted requests copy slot and item. For general feedback infer the affected fields. Use actor numbers starting at 1.
Example: {{"changes":[{{"slot":1,"item":"voice","value":"Adult male, a restrained low bass with precise diction."}}]}}
Never change a portrait or voice for a personality or story edit. Do not recast or rename characters.
Every portrait or voice entry triggers a new generation even if the description is identical.
Omit all unchanged and excluded items. If the voice did not suit the face, rewrite its direction from scratch.
Match the portrait's age, gender, build and bearing with a clear register, resonance, texture and pace.
For a powerful mature male figure prefer a deep, full chest voice unless directed otherwise.
Keep the voice direction concise. Only if the director requests different audition words, include a sample_text
field alongside value on the voice change, 24–32 words in character in the language of the story.
For prop, slot is the one-based index in props and value is a new image description, or an object with label and
description when the object itself changes. Only edit requested props.
{"Include a change with slot 0, item suggestions, value an array of up to four new hand props with label and description. Exclude supplied objects." if suggest else "Never add or remove props."}
For portrait, value is a solo English portrait prompt. For voice, value is an English voice description with gender,
age, pitch, timbre, accent and emotional delivery. For personality, value is a character description.
For story (slot 0), value is an object containing only the title, story and/or chapters that must change.
Chapters must be an array of concrete events. Keep the language of the story. No scripted dialogue.
Production: {draft.model_dump_json()}
Current stage: {json.dumps([r.model_dump() for r in self.play.references], ensure_ascii=False)}
Director feedback: {feedback}
Targeted requests: {json.dumps([c.model_dump() for c in changes if c.comment.strip()], ensure_ascii=False)}"""
        comments = [f"{c.item} {c.slot}: {c.comment}" for c in changes if c.comment.strip()]
        request = "\n".join(filter(None, [feedback, *comments, "Suggest props." if suggest else ""]))
        def revise(edits, replace):
            return self._apply_edits(session, draft, changes, feedback, suggest, edits, replace)

        return self._prepare_with_deepy(session, request, prompt, revise=revise)

    def _apply_edits(self, session, draft, changes, feedback, suggest, edits, replace):
        requested = {(c.slot, c.item) for c in changes if c.comment.strip()}
        allowed = {(i, item) for i in range(1, len(draft.cast)+1) for item in ("portrait", "voice", "personality")}
        allowed.add((0, "story"))
        allowed.update((i, "prop") for i in range(1, len(draft.props)+1))
        # Ticked props are generated by _render_review. Edit the others' text without creating their image.
        shown = {ref.suggestion for ref in self.play.references if ref.kind == "kept_prop"}
        if suggest:
            requested.add((0, "suggestions"))
        updated = draft.model_dump()
        renders = set()
        unknown = []
        try:
            for change in edits:
                slot = change["slot"]
                if isinstance(slot, str) and slot.isdecimal():
                    slot = int(slot)
                item = change["item"]
                key = (slot, "voice" if item == "voice_description" else item)
                if key not in requested and not (feedback and key in allowed):
                    if key not in allowed:
                        unknown.append(f"{item} {slot}")
                    continue
                requested.discard(key)
                slot, item = key
                value = change["value"]
                if item == "prop" and isinstance(value, dict):
                    value = {k: value[k] for k in ("label", "description") if k in value}
                elif item in ("voice", "portrait", "prop") and (not isinstance(value, str) or not value.strip()):
                    raise ValueError
                if item in ("voice", "portrait") or item == "prop" and slot in shown:
                    renders.add(key)
                if item == "story":
                    if isinstance(value, str):
                        value = {"story": value}
                    updated.update({k: v for k, v in value.items() if k in ("title", "story", "chapters")})
                elif item == "suggestions":
                    updated["props"] = value
                elif item == "prop":
                    updated["props"][slot-1].update(value if isinstance(value, dict) else {"description": value})
                else:
                    actor = updated["cast"][slot-1]
                    if item == "voice":
                        actor["voice"] = "design"
                        actor["voice_description"] = value
                        if "sample_text" in change:
                            actor["sample_text"] = change["sample_text"]
                    else:
                        actor[item] = value
            revised = Draft.model_validate(updated)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError("Deepy returned an unreadable edit. Your cast is intact. Try asking for one change at a time.") from error
        if unknown:
            raise ValueError(f"Unknown changes: {', '.join(unknown)}. Items are story (slot 0), portrait, voice and personality "
                             "(actor slot) and prop (prop slot). Your cast is intact.")
        if requested:
            missing = ", ".join(f"{item} {slot}" if slot else item for slot, item in sorted(requested))
            raise ValueError(f"Deepy skipped these requests — {missing}. Your cast is intact. Rephrase those requests and retry.")
        for slot, item in renders:
            if item == "voice" and revised.cast[slot-1].voice_description != draft.cast[slot-1].voice_description:
                revised.cast[slot-1].propose_voice()
        if feedback and not renders and revised == draft:
            raise ValueError("Deepy proposed no changes. Name the character and what to change, or remove a preview to regenerate it.")
        self._validate(session, revised)
        replace.update(renders)
        return revised

    @classmethod
    def reopen(cls, store, conversation, edit="", target="", text="", recording=None, actor="", insert_kind="line"):
        play, draft = cls.saved_play(store, conversation)
        folder = store.conversation_dir(conversation)
        stage = cls(play, archive=conversation)
        stage.auto_continue = store.conversation_info(conversation).get("auto_continue", not play.free_stage)
        stage.draft = draft
        notes = store._read_json(folder / "production.json")
        if notes:
            try:
                stage.production = production.Production.checked(notes, draft)
            except ValueError:
                pass  # An older or incomplete optional plan must not prevent reopening the production.
        stage.images = {i: (str(folder / f"reference-{i}.jpg"), ref.label, ref.kind)
                        for i, ref in enumerate(stage.play.references, 1)}
        if not edit:
            return stage
        actor = stage._target(store, conversation, edit, target, actor, insert_kind)
        stage.processing = actor or ""
        stage.phase = "directing"
        stage.commands.put((actor, text.strip(), recording))
        return stage

    def _cast(self, session):
        self.cast = [{k: a[k] for k in ("id", "name", "portrait_url", "voice", "personality")} for a in session.avatars]

    @classmethod
    def free(cls, store, cast, title="", *, preview=False, motion="off", references=(), uploads=()):
        # A local outline gives the same history, editing and export contract as
        # a reviewed play. No writer job, generated assets or model switch.
        actors = [store.avatar(key) for key in cast]
        if not actors or not all(actors):
            raise ValueError("Choose existing avatars for Free Stage.")
        if len({a["name"].casefold() for a in actors}) != len(actors):
            raise ValueError("Give each speaker a different name.")
        title = (title.strip() or " & ".join(a["name"] for a in actors))[:150]
        brief = "Follow the director and build on the dialogue already performed. Never repeat or rewrite it."
        stage = cls(Play(free_stage=True, cast=cast, brief=brief, seconds=30, backgrounds=0, costumes=0,
                         draft_video=preview, card_motion=motion, references=references), uploads)
        stage.draft = Draft(title=title, story=brief, chapters=["Follow the director's latest instructions."],
                            cast=[Role(character=a["name"], voice=a["voice"], personality=a.get("personality") or a["name"],
                                       portrait=(a.get("look") or a["name"])[:1200]) for a in actors])
        return stage

    @staticmethod
    def saved_play(store, cid):
        info = store.conversation_info(cid)
        if info.get("performance") and not info.get("theater"):
            stage = Theater.free(store, info["cast"], store.conversation_title(info, store.transcript(cid)))
            return stage.play, stage.draft
        if not info.get("theater"):
            raise ValueError("Choose a saved production.")
        saved = store._read_json(store.conversation_dir(cid) / "play.json")
        if not saved:
            raise ValueError("This production has no approved outline.")
        return Play.model_validate(saved["inputs"]), Draft.model_validate(saved["outline"])

    def use_template(self, store, cid):
        inputs, draft = self.saved_play(store, cid)
        folder = store.conversation_dir(cid)
        self.template = (folder, draft, inputs)
        self.template_uploads = {tuple(key) for key in store._read_json(folder / "play.json").get("uploads", [])}

    def _generate(self, session, task, prompt, description="", *, insert=None):
        # Resolve live presets and Deepy's general properties exactly as for a template in wangp_generate.
        from shared.mcp.server import _deepy_template_settings
        ctx = self.render_context
        if ctx is None:
            required = {self.templates[task]["settings"]["model_type"]} if task in self.templates else template_models(task)
            workshop = media_workshop(session.plugin.deepy, session.store, session.conversation_id, required)
        if task not in self.templates:
            self.templates[task] = _deepy_template_settings(ctx.session if ctx else workshop, task, "default")
        template = self.templates[task]
        settings = {k: v for k, v in template["settings"].items() if k not in ("prompt", "alt_prompt")}
        settings["prompt"] = prompt
        media = {"gen_image": "image", "gen_video": "video"}.get(task, "audio")
        if media == "video" and self.play.draft_video:
            if int(settings.get("seed", -1)) < 0:
                settings["seed"] = secrets.randbits(31)
            insert["original"] = dict(settings)
            width, height = map(int, settings["resolution"].split("x"))
            settings["resolution"] = "x".join(str(max(32, round(n / 64) * 32)) for n in (width, height))
            settings["spatial_upsampling"] = ""
        if description:
            if settings["model_type"].startswith("fish_"):
                settings["prompt"] = f"[{description}] {prompt}"
            else:
                settings["alt_prompt"] = description
        if ctx:
            from shared.mcp.plugin_toolbox import media_entries
            if ctx.cancelled() or session.stopping.is_set():
                return None
            options = {"template": task, "prompt": settings["prompt"]}
            if settings.get("alt_prompt"):
                options["alt_prompt"] = settings["alt_prompt"]
            result = ctx.call("wangp_generate", {"settings": options})
            if ctx.cancelled() or session.stopping.is_set():
                return None
            entries = media_entries(result)
            if not entries:
                raise RuntimeError(f"Could not generate {media} with {template['template']}. {str(result.get('error') or result.get('errors') or '')[:240]}")
            return ctx.resolve(entries[0]["path"])
        activity = Activity(session, action({"name": task}))
        session.deepy_status(activity.task)
        try:
            return generate_media(workshop, settings, media, template["template"],
                                  lambda: session.stopping.is_set() or (insert is not None and session._interrupted()), activity)
        finally:
            session.deepy_status()

    def _prior(self, index, role, field, suffix):
        if self.template:
            folder, draft, inputs = self.template
            if index <= len(draft.cast) and inputs.cast[index-1] == self.play.cast[index-1]:
                old = draft.cast[index-1]
                path = folder / f"actor-{index}.{suffix}"
                if (old.character == role.character or self.reuse_outline) and getattr(old, field) == getattr(role, field) and path.is_file():
                    return path

    def _render_props(self, session, draft, selected):
        if not selected:
            return True
        refs = list(self.play.references)
        pictures = {}
        for j, slot in enumerate(sorted(selected), 1):
            if session.stopping.is_set():
                return False
            prop = draft.props[slot-1]
            session.status("loading", f"Creating Prop {j}/{len(selected)} · {prop.label}")
            path = self._generate(session, "gen_image", f"Stage prop. {prop.description}. One isolated object in full view, plain neutral backdrop, no hands or people.")
            if path is None:
                return False
            index = next((i for i, ref in enumerate(refs) if ref.suggestion == slot and ref.kind == "kept_prop"), len(refs))
            if index == len(refs):
                refs.append(Reference(kind="kept_prop", label=prop.label, suggestion=slot))
            elif self.draft and prop.label != self.draft.props[slot-1].label:  # renamed by a revision
                refs[index] = refs[index].model_copy(update={"label": prop.label})
            pictures[index+1] = photo(path)
        for i, data in pictures.items():
            path = session.session_dir / f"reference-{i}.jpg"
            path.write_bytes(data)
            self.images[i] = (str(path), refs[i-1].label, "kept_prop")
        self.play.references = refs
        session.store._write_json(session.session_dir / "request.json", self.play.model_dump())
        return True

    def _auditions(self, session, roles):
        # Old plays predate audition text. Fill only missing samples, in one writing
        # pass before loading the voice model, and leave old recordings alone.
        missing = [role for role in roles if not role.sample_text.strip()]
        if not missing:
            return True
        prompt = f"""Write a different private voice audition for each of these {len(missing)} characters in order.
Each speaks 24–32 words in character about something at stake in this story, in the language of the brief.
Only spoken words, no labels or stage directions. Return JSON {{"samples":["..."]}}.
Brief: {self.play.brief}
Cast: {json.dumps([r.model_dump() for r in missing], ensure_ascii=False)}"""
        with session.plugin.deepy.run("Write the missing voice samples.", engine=session.engine, text_only=True,
                **session.writer_options(), instructions=prompt) as job:
            result = wait(session, job)
        if session.stopping.is_set():
            return False
        if result.status != "done":
            raise RuntimeError(result.error or "Deepy could not write the voice samples.")
        try:
            reply = result.reply or result.text or ""
            samples = json.JSONDecoder().raw_decode(reply[reply.index("{"):])[0]["samples"]
            if (not isinstance(samples, list) or len(samples) != len(missing)
                    or any(not isinstance(s, str) or not 1 <= len(s.strip()) <= 500 for s in samples)
                    or len({s.strip().casefold() for s in samples}) != len(missing)):
                raise ValueError
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Deepy could not write a distinct voice sample for each role.") from error
        for role, sample in zip(missing, samples):
            role.sample_text = sample.strip()
        return True

    def _render_cast(self, session, draft, folder, *, props=(), replace=()):
        """Prepare audio together, then images. Failed revisions never overwrite the reviewed files."""
        assets = self.assets.copy()
        uploaded = self.uploaded.copy()
        for item, field, suffix in (("voice", "voice_description", "wav"), ("portrait", "portrait", "jpg")):
            jobs = [(key, text) for key, text in self._needed(draft, replace) if key[1] == item and (key not in assets or key in replace)]
            if item == "voice":
                roles = [draft.cast[i-1] for (i, _), _ in jobs
                         if self.revision or not self._prior(i, draft.cast[i-1], field, suffix)]
                if not self._auditions(session, roles):
                    return False
            for j, (key, text) in enumerate(jobs, 1):
                if session.stopping.is_set():
                    return False
                i = key[0]
                role = draft.cast[i-1]
                target = folder / f"{self.revision+1}-{i}.{suffix}"
                prior = self._prior(i, role, field, suffix) if not self.revision else None
                if prior:
                    shutil.copyfile(prior, target)
                    if key in self.template_uploads:
                        uploaded.add(key)
                else:
                    session.status("loading", f"Creating {item.title()} {j}/{len(jobs)} · {role.character}")
                    if item == "voice":
                        path = self._generate(session, "gen_speech_from_description", role.sample_text, text)
                        if path is None:
                            return False
                        session.store._store_sample(target, path.read_bytes(), path.name)
                    else:
                        prompt = f"Single character portrait of {role.character}. {text}. Chest up, facing the viewer, clear expressive face, natural lighting, no lettering."
                        path = self._generate(session, "gen_image", prompt)
                        if path is None:
                            return False
                        target.write_bytes(photo(path))
                assets[key] = target
        if not self._render_props(session, draft, props):
            return False
        uploaded.difference_update(replace)
        self.assets, self.uploaded = assets, uploaded
        self.missing.clear()
        return True

    def _assign_cast(self, session, draft, reuse):
        draft.assign_names([self.play.casting_for(i).name.strip() or
                            (actor.get("name") if actor.get("portrait") and (not reuse or self.play.casting) else "")
                            for i, actor in enumerate(session.avatars)])
        for i, (role, actor) in enumerate(zip(draft.cast, session.avatars)):
            assigned = "portrait" in actor
            if assigned and (not reuse or self.template[2].cast[i] != self.play.cast[i]):
                role.voice, role.portrait = actor["voice"], actor["look"] or role.character
            elif not assigned:
                role.voice = "design"
            elif role.voice != "design":
                role.voice = actor["voice"]
            if reuse and assigned and self._prior(i+1, role, "portrait", "jpg"):
                self.missing.add((i+1, "portrait"))
            if not reuse or not role.voice_description.strip():
                role.propose_voice()
        return draft

    def _render_review(self, session, candidate, replace):
        selected = {c.slot for c in self.requested if c.item == "prop"}
        selected.update(i for i, item in replace if item == "prop")
        return self._render_cast(session, candidate, self.review_dir, props=selected, replace=replace)

    def _review_cast(self, session, reuse):
        with TemporaryDirectory(dir=session.session_dir, prefix="review-", ignore_cleanup_errors=True) as folder:
            self.review_dir = Path(folder)
            if self.saved_review:
                draft = self.draft
                for key, source in list(self.assets.items()):
                    self.assets[key] = Path(shutil.copyfile(source, self.review_dir / source.name))
            elif reuse:
                draft = self._assign_cast(session, self.template[1].model_copy(deep=True), True)
                self.update(session, "preparing")
                if not self._render_review(session, draft, set()):
                    return None
            else:
                media = [{"path": path, "reference_title": f"{i} {kind} {label}"} for i, (path, label, kind) in self.images.items()]
                draft = self._prepare_with_deepy(session, self.play.brief, self._prompt(session, True), media=media)
                if draft is None:
                    return None
            self.draft = draft
            while not session.stopping.is_set():
                session.theater_workspace = play_workspace(session.plugin.deepy, session.store, session.conversation_id,
                                                           self.draft.title.strip() or "Untitled production")
                self.revision += 1
                session.status("loading", "Ready for Director Review")
                self.update(session, "review")
                while not session.stopping.is_set():
                    try:
                        submitted, revisions = self.review.get(timeout=.2)
                        break
                    except queue.Empty:
                        continue
                else:
                    return None
                if revisions is None:
                    for key, path in self.assets.items():
                        shutil.copyfile(path, session.session_dir / f"actor-{key[0]}{path.suffix}")
                    self.assets.clear()
                    return submitted
                self.feedback = revisions.feedback.strip()
                self.requested = revisions.changes
                self.draft = submitted
                try:
                    if self.feedback or revisions.suggest or any(c.comment.strip() for c in self.requested):
                        session.status("loading", "Revising the Production")
                        candidate = self._revise(session, submitted, self.requested, self.feedback, revisions.suggest)
                        if candidate is None:
                            return None
                    else:
                        candidate = submitted
                        if not self._render_review(session, candidate, set()):
                            return None
                    self.draft = candidate
                    self.feedback = ""
                    self.requested = []
                    self.review_error = ""
                except (ValueError, RuntimeError, OSError) as error:
                    self.review_error = str(error)

    def _voices_for(self, session, slots):
        # Only older recordings can lack a reference for an actor on stage.
        if not self.pending_voices:
            return
        pending = sorted(self.pending_voices.intersection(slots))
        if not self._auditions(session, [self.draft.cast[i-1] for i in pending]):
            return
        for index in pending:
            if session.stopping.is_set() or session._interrupted():
                return
            role = self.draft.cast[index-1]
            session.status("thinking", f"Creating the Voice of {role.character}")
            path = self._generate(session, "gen_speech_from_description", role.sample_text, role.voice_description)
            if path is None:
                return
            session.store._store_sample(session.session_dir / f"actor-{index}.wav", path.read_bytes(), path.name)
            self.pending_voices.remove(index)

    def _save_play(self, session):
        session.store._write_json(session.session_dir / "play.json", {
            "inputs": self.play.model_dump(), "outline": self.draft.model_dump(), "uploads": sorted(self.uploaded),
            "templates": {task: item["template"] for task, item in self.templates.items()}})

    def prepare_production(self, session):
        """One text-only pass on the approved version, before any playback models are acquired."""
        if self.play.free_stage or self.archive or self.production or not self.play.prepare_notes:
            return
        session.status("loading", "Preparing Story Continuity and Staging")

        def accept(notes):
            try:
                self.production = production.Production.checked(notes, self.draft)
            except ValueError:
                return {"status": "error", "error": "Give one actor string per role and one beat per chapter. Include setup, action and outcome."}
            return {"status": "done", "end_turn": True, "note": "Production notes ready."}

        self.preparing_notes = accept
        try:
            with session.plugin.deepy.run("Write acting and continuity notes for the approved story. Submit the actors and beats.", engine=session.engine,
                    instructions=production.preparation(self.play, self.draft),
                    deferred_tools=("wangp_plugins:soulmancer:production",), **session.writer_options()) as job:
                result = wait(session, job)
        finally:
            self.preparing_notes = None
        if session.stopping.is_set() or result.cancelled:
            return
        if self.production:
            session.store._write_json(session.session_dir / "production.json", self.production.model_dump(exclude_defaults=True))
        else:
            session.service.publish({"type": "error", "text": result.error or "Continuing with the approved outline. No extra production notes were returned."})

    @property
    def reuse_outline(self):
        if not self.template:
            return False
        _, draft, inputs = self.template
        return (inputs.brief == self.play.brief and len(draft.cast) == len(self.play.cast)
                and all(inputs.casting_for(i).description == self.play.casting_for(i).description for i in range(len(draft.cast))))

    def prepare(self, session):
        if self.play.free_stage:
            self.scene = 1
            self._cast(session)
            self.visible = list(range(1, min(len(self.cast), MAX_GROUP) + 1))
            if self.archive and session.transcript:
                self.rewind_pending = True
                self._restore(session, session.transcript[-1])
            if not (session.session_dir / "play.json").is_file():
                for i, (ref, data) in enumerate(zip(self.play.references, self.uploads), 1):
                    path = session.session_dir / f"reference-{i}.jpg"
                    path.write_bytes(data)
                    self.images[i] = (str(path), ref.label, ref.kind)
                self.uploads.clear()
                if self.play.draft_video:
                    for i, actor in enumerate(session.avatars, 1):
                        shutil.copyfile(actor["portrait"], session.session_dir / f"source-{i}")
                self._save_play(session)
            info = session.store.conversation_info(session.conversation_id)
            if not info.get("free_stage"):
                info.pop("performance", None)
                session.store._write_json(session.session_dir / "conversation.json",
                                          dict(info, theater=True, free_stage=True, title=self.draft.title, draft_video=self.play.draft_video))
            return True
        if self.archive:
            self.rewind_pending = True
            for i, (actor, role) in enumerate(zip(session.avatars, self.draft.cast), 1):
                if not self.play.cast[i-1] or role.voice == "design":
                    role.voice = "design"
                    sample = session.session_dir / f"actor-{i}.wav"
                    if not sample.is_file():
                        if not role.voice_description:
                            role.propose_voice()
                        self.pending_voices.add(i)
                    actor.update(voice="sample", voice_sample=str(sample))
            self._cast(session)
            session._stage_aspect(session.video_config())
            if session.transcript:
                self._restore(session, session.transcript[-1])
            else:
                self.scene = 1
                self.visible = []
            return True
        session.status("loading", "Opening Draft" if self.saved_review else "Writing the Story")
        for i, (ref, data) in enumerate(zip(self.play.references, self.uploads), 1):
            path = session.session_dir / f"reference-{i}.jpg"
            path.write_bytes(data)
            self.images[i] = (str(path), ref.label, ref.kind)
        self.uploads.clear()
        session.store._write_json(session.session_dir / "request.json", self.play.model_dump())
        reuse = self.reuse_outline
        if not reuse and not self.saved_review:
            for ref in self.play.references:
                ref.suggestion = 0
        draft = self._review_cast(session, reuse)
        if draft is None or session.stopping.is_set():
            return False
        self.draft = draft
        store = session.store
        session.theater_workspace = play_workspace(session.plugin.deepy, store, session.conversation_id, draft.title)
        actors = []
        for i, (actor, role) in enumerate(zip(session.avatars, draft.cast), 1):
            if "portrait" not in actor:
                store._write_json(session.session_dir / f"actor-{i}.json", dict(name=role.character, voice=role.voice, look=role.portrait,
                                                                               personality=role.personality, expression=""))
                actor = store.avatar(actor["id"])
            elif (session.session_dir / f"actor-{i}.jpg").is_file():
                actor = store.play_portrait(session.conversation_id, i, actor)
            actors.append(dict(actor, name=role.character, personality=role.personality, voice=role.voice, look=role.portrait))
            if role.voice == "design":
                actors[-1].update(voice="sample", voice_sample=str(session.session_dir / f"actor-{i}.wav"))
            if self.play.draft_video:
                # A custom avatar can change or disappear after the performance.
                shutil.copyfile(actor["portrait"], session.session_dir / f"source-{i}")
        self._save_play(session)
        session.avatars = actors
        session.by_name = {a["name"].lower(): a for a in actors}
        self._cast(session)
        info = store.conversation_info(session.conversation_id)
        info.pop("review_draft", None)
        store._write_json(session.session_dir / "conversation.json", dict(info, title=draft.title, draft_video=self.play.draft_video))
        if self.saved_review:
            shutil.rmtree(self.saved_review, ignore_errors=True)
            self.saved_review = None
        # The approved cast is a roster. The first line decides who is on stage.
        self.visible = []
        self.update(session, "preparing")
        session.service.publish({"type": "session", "session": session.describe()})
        return True

    def _target(self, store, conversation, edit, target, actor="", insert_kind="line"):
        allowed = {"retake": ("avatar",), "insert": ("avatar",), "rewind": ("avatar", "director"), "redirect": ("director",)}
        entry = next((e for e in store.transcript(conversation) if e["id"] == target), None)
        if not entry or entry["role"] not in allowed.get(edit, ()):
            raise ValueError("Choose a line from this production.")
        if edit in ("retake", "insert") and not any(c["id"] == target for c in store.clips(conversation)):
            raise ValueError("Wait for this line to finish recording.")
        if edit == "insert":
            if insert_kind in ("line", "direction"):
                actor = actor or entry["avatar"]
                if actor not in store.conversation_info(conversation)["cast"]:
                    raise ValueError("Choose a speaker from this production.")
            elif insert_kind in ("image", "video", "music"):
                actor = ""
            else:
                raise ValueError("Choose dialogue, an image, a video or music.")
            self.insert_kind = insert_kind
        else:
            actor = entry.get("avatar") or ""
        self.edit = (edit, entry)
        return actor

    @staticmethod
    def modify_history(store, cid, edit, target, text):
        if edit == "delete":
            store.delete_take(cid, target)
            return
        if not text or edit != "note" or not any(e["id"] == target and e["role"] == "director" for e in store.transcript(cid)):
            raise ValueError("Choose a director request and enter its revised text.")
        store.update_entry(cid, "transcript.jsonl", target, {"text": text})

    def edit_history(self, session, edit, target, text):
        # A note or single deletion does not require opening the models, dropping
        # the video caches or cancelling the following dialogue.
        with session.playback.lock:
            if self.phase not in ("playing", "finished", "waiting", "improvising") or session.stopping.is_set():
                raise ValueError("Wait for the stage to be ready.")
            self.modify_history(session.store, session.conversation_id, edit, target, text)
            self.rewind_pending = True
            session.checkpoints.sync(session.store.transcript(session.conversation_id))
            if edit == "delete":
                session.transcript = type(session.transcript)((e for e in session.transcript if e["id"] != target),
                                                              maxlen=session.transcript.maxlen)
                session.clips = [clip for clip in session.clips if clip["id"] != target]
                session.line_seconds.pop(target, None)
                session.playback.lines.pop(target, None)
                self._age_seats(session)
                session.service.publish({"type": "transcript_removed", "id": target})
            else:
                for entry in session.transcript:
                    if entry["id"] == target:
                        entry["text"] = text
                        session.service.publish({"type": "transcript", **entry})
                self.notes = [e["text"] for e in session.transcript if e["role"] == "director" and not e.get("insert_request")]

    def _enqueue(self, *command):
        self.commands.put(command)
        self.wake.set()

    def set_auto(self, session, enabled):
        with session.playback.lock:
            if not session.ready or session.stopping.is_set() or self.phase in ("review", "preparing"):
                raise ValueError("Wait for the stage to be ready.")
            if enabled == self.auto_continue:
                return
            info = session.store.conversation_info(session.conversation_id)
            session.store._write_json(session.session_dir / "conversation.json", dict(info, auto_continue=enabled))
            self.auto_continue = enabled
            if not enabled:
                self.rounds_left = 0
                self.round_request = ""
            idle = enabled and self.phase in ("waiting", "finished")
            self.continue_on_resume = idle and session.paused
            if idle and not session.paused:
                self.direct(session, "", "", edit="continue")
            else:
                self.update(session, self.phase)

    def resumed(self, session):
        with session.playback.lock:
            if self.continue_on_resume:
                self.continue_on_resume = False
                if self.phase in ("waiting", "finished") and not session.stopping.is_set():
                    self.direct(session, "", "", edit="continue")

    def analyze(self, session, source):
        request = VoiceScript(source)
        with session.playback.lock:
            if session.paused or self.phase not in ("waiting", "finished") or session.stopping.is_set():
                raise ValueError("Turn off automatic dialogue and wait for the cast to finish before preparing a voice script.")
            phase = self.phase
            self.update(session, "analyzing")
            self._enqueue(None, phase, request)
        return request

    def direct(self, session, actor, text, cursor=None, recording=None, edit="", target="", insert_kind="line", client_started=None):
        with session.playback.lock:
            stacking = session.paused and not edit
            if (not session.ready or session.stopping.is_set() or
                    self.phase not in ("playing", "improvising", "finished", "waiting") and not (stacking and self.phase == "queued")):
                raise ValueError("Wait for the stage to be ready.")
            if actor and actor not in session.cast_ids:
                raise ValueError("Choose an actor in this production.")
            if not text.strip() and not recording and edit not in ("rewind", "continue"):
                raise ValueError("Enter a direction or a line.")
            if cursor and cursor.conversation != session.conversation_id:
                raise ValueError("This direction belongs to another production.")
            if edit == "continue":
                if self.phase not in ("waiting", "finished"):
                    raise ValueError("The production is already running.")
                self.encore = self.encore or self.phase == "finished"
                self.update(session, "improvising")
                self._enqueue(None, "", None)
                session.resume()
                return
            if edit:
                actor = self._target(session.store, session.conversation_id, edit, target, actor, insert_kind)
                if cursor and cursor.line == target:
                    self.edit = None
                    raise ValueError("Choose a completed line.")
            if cursor and not self.queued:
                session.playback.interrupt(cursor)
            self.processing = None if stacking else actor
            self.encore = self.encore or self.phase == "finished"
            session._interrupt.set()
            if stacking:
                self.queued.append({"actor": actor, "text": text.strip() or "Voice recording"})
            self.update(session, "queued" if stacking else "directing")
            marks = {"input": time.perf_counter(), "client_started": client_started}
            self._enqueue(actor, text.strip(), recording, marks)
        if not stacking:
            session.resume()

    def discard_commands(self):
        self.queued.clear()
        while not self.commands.empty():
            recording = self.commands.get_nowait()[2]
            if isinstance(recording, VoiceScript):
                recording.cancelled.set()
                recording.result.cancel()
            elif isinstance(recording, Path):
                recording.unlink(missing_ok=True)

    def _change(self, key, current, proposed, strength, *, directed=False):
        if not proposed or proposed == current:
            return current
        if current:
            if not directed and (strength == 0 or not self._change_due(strength)):
                return current
            self.changes[key] = self.changes.get(key, 0) + 1
        return proposed

    def _reference(self, number, kind):
        image = self.images.get(number)
        return image if image and image[2] == kind else None

    def _assign_images(self, scene):
        """Use the director's images even when the writer omitted the numeric references."""
        if not self.images:
            return
        if not self.setting and not self._reference(scene.landscape, "background"):
            scene.landscape = next((i for i, image in self.images.items() if image[2] == "background"), 0)
        first = {}
        for line in scene.lines:
            first.setdefault(line.actor, line)
        for field, kind, key in (("prop", "kept_prop", "props"), ("garment", "garment", "outfit")):
            assigned = {line.actor for line in scene.lines if self._reference(getattr(line, field), kind)}
            used = {getattr(line, field) for line in scene.lines}
            available = (i for i, image in self.images.items()
                         if image[2] == kind and i not in used and image not in self.applied.values())
            for actor, line in first.items():
                if actor not in assigned and (actor, key) not in self.applied:
                    setattr(line, field, next(available, 0))

    def seats(self, requested, speaker):
        """Positions are actor numbers from the reviewed cast. Fill free seats before evicting anyone."""
        valid = range(1, len(self.cast) + 1)
        seats = list(dict.fromkeys(i for i in requested if i in valid))[:MAX_GROUP] or self.visible.copy()
        if speaker not in seats and len(seats) < MAX_GROUP:
            seats.append(speaker)
        if speaker not in seats:
            oldest = min(seats, key=lambda actor: self.seen.get(actor, -1))
            seats[seats.index(oldest)] = speaker
        return seats

    def _seats_on_set(self, session, requested, speaker):
        # A silent loop belongs to its original set. Keep a returning actor's
        # cache, but bring the card back only when new frames show the new set.
        seats = self.seats(requested, speaker)
        if not session.ready or not self.setting:
            return seats
        def matches(number):
            run = session.runs.get(session.cast_ids[number - 1])
            if not run or run.ended.is_set():
                return True  # a fresh entrance already uses the new set
            previous = self.applied.get((number, "background"))
            if isinstance(previous, str) and isinstance(self.setting, str):
                return previous.rstrip(".") == self.setting.rstrip(".")
            return previous == self.setting

        return [number for number in seats if number == speaker or matches(number)]

    def _look(self, number, scene):
        """One wardrobe decision per actor and exchange, shared by their entrance and first line."""
        parts = [part for part in scene.lines if part.actor == number] if scene else []
        outfit = next((self._reference(p.garment, "garment") or self._solo(p.outfit) for p in parts if p.garment or p.outfit), None)
        costume = self._change(number, self.costumes.get(number), outfit, self.play.costumes, directed=scene and scene.new_look)
        self.costumes[number] = costume
        prop = next((self._reference(p.prop, "kept_prop") for p in parts if p.prop), None)
        prop = prop or next((self._solo(p.props) for p in parts if p.props), None)
        return dict(background=self.setting, outfit=costume, props=prop)

    def _entrance_look(self, session, number, scene):
        aid = session.cast_ids[number - 1]
        # Stage the existing silent warmup. No second show/transition on the first spoken line.
        look = dict(session.looks.get(aid) or {})
        images = {image[2]: image for image in look.get("images", ())}
        for key, value in self._look(number, scene).items():
            if not value:
                continue
            if isinstance(value, tuple):
                images[value[2]] = list(value)
                look.pop(key, None)
            else:
                images.pop({"background": "background", "outfit": "garment", "props": "kept_prop"}[key], None)
                if value.rstrip(".").lower() in ("original", "none"):
                    look.pop(key, None)
                else:
                    look[key] = value.rstrip(".")
            self.applied[number, key] = value
        if images or "images" in look:
            look["images"] = list(images.values())
        return look

    def _seat(self, session, seats, scene=None, *, opening=False):
        # Leaving the stage is not the end of a run. Vidu puts the inactive speaker's
        # ring and audio state in RAM when the next speaker takes the shared buffers.
        changed = seats != self.visible
        for number in set(self.visible) - set(seats):
            run = session.runs.get(session.cast_ids[number - 1])
            if run and not run.ended.is_set():
                run.feed.rest()
        self.visible = seats
        newcomers = []
        if session.theater is self:
            for number in seats:
                actor = session.avatars[number - 1]
                aid = actor["id"]
                run = session.runs.get(aid)
                if run and not run.ended.is_set():
                    continue
                session.looks[aid] = self._entrance_look(session, number, scene)
                newcomers.append(actor)
            if newcomers:
                session.store.save_looks(session.conversation_id, session.looks)
        if changed or opening:
            self.update(session, "preparing" if opening else self.phase)
        if opening:
            session.status("loading", "Preparing the Cast")
            with session._warming:
                session._warm_cast()
        else:
            for actor in newcomers:
                if session._interrupted() or session.stopping.is_set():
                    break
                session._warm_actor(actor)

    def _solo(self, text, actor=None):
        # A second subject in one tile can persist through every subsequent video continuation.
        if actor:
            subjects = set(re.findall(r"\bsubject\s*(\d+)\b", text, re.I))
            if len(subjects) > 1:
                return ""
            text = re.sub(rf"\bsubject\s*{actor}\b", "Subject1", text, flags=re.I)
        names = {word for actor in self.cast for word in actor["name"].casefold().split() if len(word) > 2}
        return "" if _ENSEMBLE.search(text) or names.intersection(re.findall(r"\w+", text.casefold())) else text.strip()

    def _make_cutaway(self, session, shot):
        """Generate the same exportable stage media for playback and timeline edits."""
        from shared.utils.video_decode import picture_duration
        session._rest_avatar()
        task = {"image": "gen_image", "video": "gen_video", "music": "gen_song"}[shot.kind]
        session.status("thinking", f"Generating {shot.kind.title()} for the Stage")
        key = uuid.uuid4().hex[:12]
        title = shot.prompt.strip()
        if len(title) > 76:
            title = title[:76].rsplit(" ", 1)[0] + "…"
        item = {"key": key, "kind": "audio" if shot.kind == "music" else shot.kind, "name": title}
        path = self._generate(session, task, shot.prompt, insert=item)
        if not path or session._interrupted() or session.stopping.is_set():
            return
        target = session.session_dir / "inserts" / (key + path.suffix)
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
        duration = shot.seconds if shot.kind == "image" else picture_duration(target)
        if not duration or not math.isfinite(duration) or duration <= 0:
            raise ValueError("The stage media could not be played.")
        item.update(path=target.name, seconds=duration, cutaway=True)
        return dict(id="media-" + key, avatar=None, time=time.time(), items=[item], name=title,
                    stage=self.describe()["visible"], chapter=self.scene, exchange=self.exchange, cutaway=True, seconds=duration)

    def _cutaway(self, session, shot):
        event = self._make_cutaway(session, shot)
        if not event:
            return
        duration = event["seconds"]
        session.store.append(session.conversation_id, "deliveries.jsonl", event)
        message = session.store._media_message(event)
        session.transcript.append(message)
        session.checkpoints.append(message)
        session.service.publish({"type": "transcript", **message})
        self.cutaway = dict(message["items"][0], seconds=duration)
        session.status("listening", "On Stage")
        self.update(session, "playing")
        try:
            remaining = duration
            while remaining > 0 and not session._interrupted() and self.commands.empty():
                start = time.monotonic()
                if session.stopping.wait(min(.05, remaining)):
                    return
                if not session.paused:
                    remaining -= time.monotonic() - start
        finally:
            self.cutaway = None
            self.update(session, self.phase)

    def _set_scene(self, scene):
        self._assign_images(scene)
        setting = self._reference(scene.landscape, "background") or self._solo(scene.background)
        self.setting = self._change("background", self.setting, setting, self.play.backgrounds, directed=scene.new_look)

    def _row(self, session, line):
        row = dict(speaker=session.avatars[line.actor - 1]["name"], speech=line.speech, action=self._solo(line.action, line.actor))
        if line.change:
            row["story_change"] = line.change
        return row

    def upcoming_rows(self, session):
        # A read-only preview of the next few text directions. Do not select
        # seats, change live looks or bind images for unheard dialogue.
        rows, looks = [], session.looks.copy()
        stage = copy(self)
        stage.changes, stage.costumes, stage.applied = self.changes.copy(), self.costumes.copy(), self.applied.copy()
        scene = self.current_scene
        while scene and len(rows) < 10:
            first = set()
            for line in scene.lines:
                if line.actor > len(session.avatars) or len(rows) >= 10:
                    return rows, looks
                aid = session.cast_ids[line.actor - 1]
                row = stage._row(session, line)
                if line.actor not in first:
                    first.add(line.actor)
                    if aid not in looks:
                        looks[aid] = stage._entrance_look(session, line.actor, scene)
                    else:
                        for key, value in stage._look(line.actor, scene).items():
                            if value and value != stage.applied.get((line.actor, key)):
                                if isinstance(value, tuple):
                                    return rows, looks
                                row[key] = value
                                stage.applied[line.actor, key] = value
                rows.append(row)
            scene = getattr(scene, "_following", None)
            if not scene or scene.cutaway or self.images:
                break
            if not self.rounds_left:
                upcoming = stage._next_exchange()
                if upcoming is None:
                    break
                stage.scene, stage.exchange = upcoming
            stage._set_scene(scene)
        return rows, looks

    def _scene(self, session, scene):
        # A move during one tool call takes effect at that line, not when
        # the previous speaker starts. Keep ordinary replies in the same batch.
        start, seen, background, landscape = 0, {}, scene.background, scene.landscape
        for index, line in enumerate(scene.lines):
            costume = (line.outfit, line.garment)
            move = (line.background or line.landscape) and (line.background, line.landscape) != (background, landscape)
            change = any(costume) and line.actor in seen and seen[line.actor] != costume
            if index and line.new_look and (move or change):
                section = scene.model_copy(update={"lines": scene.lines[start:index], "background": background,
                                                    "landscape": landscape, "visible": scene.visible if not start else [],
                                                    "cutaway": self._section_shot(scene, start, index)})
                self._play_section(session, section)
                if session._interrupted() or session.stopping.is_set():
                    return
                start = index
                if move:
                    background, landscape = line.background, line.landscape
            seen[line.actor] = costume
        if start:
            scene = scene.model_copy(update={"lines": scene.lines[start:], "background": background, "landscape": landscape,
                                              "visible": [], "cutaway": self._section_shot(scene, start, len(scene.lines) + 1)})
        self._play_section(session, scene)

    @staticmethod
    def _section_shot(scene, start, stop):
        shot = scene.cutaway
        if shot and start <= min(shot.after, len(scene.lines)) < stop:
            return shot.model_copy(update={"after": shot.after - start})

    def _play_section(self, session, scene):
        """One shared set, one costume per actor. Reuse stage references across exchanges."""
        self._set_scene(scene)
        self.current_scene = scene
        opening = not session.ready
        first_line = scene.lines[0]
        self._seat(session, self._seats_on_set(session, first_line.visible or scene.visible, first_line.actor), scene, opening=opening)
        if opening:
            with session.playback.lock:
                if not self.commands.empty() or session.stopping.is_set():
                    return
                self.update(session, "playing")
        first = set()
        rows = []
        shot = scene.cutaway if self.play.cutaways else None

        def cold(number):
            if number in self.visible or not 1 <= number <= len(self.cast):
                return False
            run = session.runs.get(session.cast_ids[number - 1])
            return run is None or run.ended.is_set()

        for index, line in enumerate(scene.lines):
            if shot and index == shot.after:
                if rows:
                    self._perform(session, rows)
                    rows = []
                self._wait_playback(session)
                if not session._interrupted() and not session.stopping.is_set():
                    self._cutaway(session, shot)
                if session._interrupted() or session.stopping.is_set():
                    return
            # Only a new run needs to split the batch. A warm cast change travels
            # with its own line, including when several tool calls are stacked.
            requested = line.visible if index else []
            if any(cold(i) for i in (line.actor, *requested)):
                if rows:
                    self._perform(session, rows)
                    rows = []
                if session._interrupted() or session.stopping.is_set():
                    return
                if self.direction_marks is None:
                    now = time.perf_counter()
                    self.direction_marks = {"input": now, "said": now}
                self._seat(session, self._seats_on_set(session, requested, line.actor), scene)
            if session._interrupted():
                return

            row = self._row(session, line)
            if opening and not index and not self.play.free_stage and self.auto_continue:
                # Only the very first line can build a startup reserve. Never add
                # another wait between lines, at a chapter change or after a cut.
                end = min(len(scene.lines), shot.after) if shot else len(scene.lines)
                row["following_lines"] = min(2, max(0, end - 1))
            if requested:
                row["visible"] = self._seats_on_set(session, requested, line.actor)
            if line.actor not in first:
                first.add(line.actor)
                self._apply_look(session, row, line.actor, scene)
            rows.append(row)
        self._perform(session, rows)
        if shot and shot.after >= len(scene.lines):
            self._wait_playback(session)
            if not session._interrupted() and not session.stopping.is_set():
                self._cutaway(session, shot)

    def _apply_look(self, session, row, number, scene=None):
        images = []
        for key, value in self._look(number, scene).items():
            if value and value != self.applied.get((number, key)):
                if isinstance(value, tuple):
                    images.append(value)
                else:
                    row[key] = value
                self.applied[number, key] = value
        if images and not session._interrupted():
            result = session.show(row["speaker"], images, "")
            if result["status"] == "error":
                raise RuntimeError(result["error"])

    def _perform(self, session, rows, samples=None):
        now = time.perf_counter()
        session.marks = self.direction_marks or {"input": now, "said": now}
        self.direction_marks = None
        if samples is None:
            session._speak_lines(rows)
        else:
            session._speak_lines(rows, recording=samples)
        self._age_seats(session)

    def _age_seats(self, session):
        self.seen = {session.cast_ids.index(e["avatar"])+1: e["time"] for e in session.transcript if e.get("avatar") in session.cast_ids}

    def _wait_playback(self, session, scene=None, *, upcoming=None, advancing=False):
        # Both the previous batch and any Deepy turn have already released the GPU.
        # Use remaining browser playout for one confirmed first entrance. Its look,
        # seat and chapter stay private until the director can no longer cut this batch.
        run = None
        if scene and session.playback.viewers and not session.paused and not session._interrupted() and self.commands.empty():
            seats = self.seats(scene.lines[0].visible or scene.visible, scene.lines[0].actor)
            number = next((i for i in seats if i not in self.visible and session.cast_ids[i-1] not in session.runs
                           and session.cast_ids[i-1] not in session.looks), None)
            if number is not None:
                staged = copy(self)
                staged.changes, staged.costumes, staged.applied = self.changes.copy(), self.costumes.copy(), self.applied.copy()
                if upcoming:
                    staged.scene, staged.exchange = upcoming
                    staged._set_scene(scene)
                actor = session.avatars[number-1]
                look = staged._entrance_look(session, number, scene)
                run = session._warm_actor(actor, backstage=look)
        while not session.stopping.is_set() and self.commands.empty():
            if not session.paused and not (session.playback.buffer_full() if advancing else session.playback.viewers):
                break
            session.stopping.wait(.05)
        if run and not run.ended.is_set():
            if session.stopping.is_set() or not self.commands.empty() or session._interrupted():
                # This run has never spoken and belongs only to the discarded draft.
                run.end()
                run.ended.wait()
            else:
                session.looks[actor["id"]] = look
                self.applied.update({k: v for k, v in staged.applied.items() if k[0] == number})
                session.store.save_looks(session.conversation_id, session.looks)
        if not self.commands.empty():
            self._age_seats(session)  # a cut can remove already generated lines

    def _next_exchange(self):
        if self.rounds_left > 1:
            return self.scene, self.exchange
        if self.play.free_stage:
            if self.auto_continue and not self.rounds_left:
                return self.scene, self.exchange + 1
            return None
        if self.encore:
            return None
        if self.exchange < self.exchanges:
            return self.scene, self.exchange + 1
        if self.scene < len(self.draft.chapters):
            return self.scene + 1, 1

    def _write_ahead(self, session, upcoming):
        # The last batch has drained on the GPU. Use only its remaining browser playback
        # for the next text request. Keep the public chapter, seats and wardrobe unchanged.
        if not upcoming or not session.playback.viewers or session.paused or not self.commands.empty():
            return None
        session._rest_avatar()
        writer = copy(self)
        writer.scene, writer.exchange = upcoming
        try:
            return writer.write(session)
        except (ValueError, RuntimeError, OSError):
            if self.commands.empty() and not session.stopping.is_set():
                raise
            return None

    def remember(self, session, entry, visible=None):
        """Keep private stage references out of transcript events and exports."""
        # A returning speaker is already warm. Advance their seat at publication,
        # without touching the model or waiting for the browser to finish a line.
        if entry["role"] == "avatar" and self.preview is None and entry.get("avatar") in session.cast_ids:
            number = session.cast_ids.index(entry["avatar"]) + 1
            if (visible and visible != self.visible) or number not in self.visible:
                self.visible = self.seats(visible or [], number)
                self.update(session, self.phase)
            self.seen[number] = entry["time"]
        entry.update(stage=self.describe()["visible"], chapter=self.scene, exchange=self.exchange)
        if entry["role"] == "avatar" and (entry.get("take") or self.user_actor == entry["avatar"] or
                                         self.preview is not None and not self.preview.get("directed")):
            entry["user_spoken"] = True
        if self.preview is not None:
            self.preview["entry"] = entry
            return
        session.store.append(session.conversation_id, "before.jsonl",
                             dict(id=entry["id"], looks=session.looks, changes=self.changes, encore=self.encore,
                                  setting=self.setting, costumes=self.costumes, rounds_left=self.rounds_left, round_request=self.round_request))

    def _restore(self, session, entry, snapshot=None):
        def value(item):
            return tuple(item) if isinstance(item, list) else item

        saved = snapshot if snapshot is not None else session.store.line_context(session.conversation_id, entry["id"])
        self.scene = entry.get("chapter", len(self.draft.chapters) if self.archive else self.scene)
        self.exchange = entry.get("exchange", 1)
        self.encore = saved.get("encore", False)
        self.rounds_left = saved.get("rounds_left", 0)
        self.round_request = saved.get("round_request", "")
        self.visible = [session.cast_ids.index(key)+1 for key in entry.get("stage", ()) if key in session.cast_ids]
        if not self.visible and entry.get("avatar") in session.cast_ids:
            self.visible = [session.cast_ids.index(entry["avatar"]) + 1]
        self.changes = {(int(k) if k.isdigit() else k): n for k, n in saved.get("changes", {"background": 0}).items()}
        self.setting = value(saved.get("setting"))
        self.costumes = {int(k): value(v) for k, v in saved.get("costumes", {}).items()}
        self.applied.clear()
        for i, aid in enumerate(session.cast_ids, 1):
            look = session.looks.get(aid, {})
            for key, use in (("background", "background"), ("outfit", "garment"), ("props", "kept_prop")):
                item = next((tuple(ref) for ref in look.get("images", []) if ref[2] == use), look.get(key))
                if item:
                    self.applied[i, key] = item
                    if key == "outfit":
                        self.costumes.setdefault(i, item)
                    if key == "background" and not self.setting:
                        self.setting = item
        self.notes = [e["text"] for e in session.transcript if e["role"] == "director" and not e.get("insert_request")]
        self._age_seats(session)
        self.heard = {e["line_number"]: self.heard[e["line_number"]] for e in session.transcript if e.get("line_number") in self.heard}
        self.cue = ""

    def _directed_line(self, session, actor, before, request):
        turn = StageTurn(session, self, actor["name"])
        state = {"insert_after": before[-1]["id"], "performed": [
            [line["name"], self._heard_text(line)]
            for line in before if line["role"] in ("avatar", "director")]}
        if self.production:
            state["established"] = production.continuity(before, self.heard)
        instructions = self._prompt(session, False) + f"""
This turn is a single insert. Use soulmancer_say to add exactly one new line for {actor["name"]}.
Only the supplied performed history happened at the insertion point. Ignore all later dialogue and events.
The rest of the scene is already recorded. Preserve the existing wardrobe, action and background."""
        session.status("thinking", "Writing the New Line")
        result, job = self._request(session, request, instructions, turn=turn, state=state)
        if result is None:
            return None
        if not turn.scene:
            raise ValueError("No line was returned. Try rephrasing the direction.")
        if self.direction_marks:
            session.mark_script(self.direction_marks, job)
        return turn.scene.lines[0].speech.strip()

    def _edit_line(self, session, text, actor="", take=None):
        edit, entry = self.edit
        store, cid = session.store, session.conversation_id
        snapshot = store.line_context(cid, entry["id"])
        # End the old streams first. No queued clip can arrive after the history is replaced.
        session.end_runs()
        session.refs.clear()
        session.showing.clear()
        session.rewind_frames.clear()
        original, seen = self.visible, self.seen.copy()
        chapter, exchange = self.scene, self.exchange
        session.playback = Playback(session, session.playback.last_number)
        try:
            if edit in ("rewind", "redirect"):
                store.rewind(cid, entry["id"])
            else:
                if not snapshot:
                    snapshot = {"looks": store.looks(cid)}
                session.looks = snapshot["looks"]
                stage = [session.cast_ids.index(aid)+1 for aid in entry.get("stage", ()) if aid in session.cast_ids]
                self.scene, self.exchange = entry.get("chapter", chapter), entry.get("exchange", exchange)
                directed = edit == "insert" and self.insert_kind == "direction"
                self.preview = {"directed": directed}
                if edit == "insert" and self.insert_kind in ("video", "image", "music"):
                    self.visible = stage
                    event = self._make_cutaway(session, Cutaway(kind=self.insert_kind, prompt=text))
                    if event and not session.stopping.is_set():
                        store.insert_after(cid, entry["id"], event, snapshot, direction=text)
                    return
                slot = session.cast_ids.index(actor or entry["avatar"]) + 1
                speaker = session.avatars[slot-1]
                before = []
                if edit == "insert":
                    for line in store.transcript(cid):
                        before.append(line)
                        if line["id"] == entry["id"]:
                            break
                    self.seen = {session.cast_ids.index(e["avatar"])+1: e["time"] for e in before if e.get("avatar") in session.cast_ids}
                self.visible = self.seats(stage, slot)
                self.update(session, "directing")
                speech = self._directed_line(session, speaker, before, text) if directed else text
                if (not speech and not take) or session.stopping.is_set():
                    return
                if take:
                    self._perform(session, take.rows, take.samples)
                else:
                    self._perform(session, [dict(speaker=speaker["name"], speech=speech)])
                self._wait_playback(session)
                session.end_runs()
                if session.stopping.is_set():
                    return
                if "clip" not in self.preview or self.preview["entry"]["id"] != self.preview["clip"]["id"]:
                    raise ValueError("No replacement was recorded. The original line is unchanged.")
                if edit == "insert":
                    store.insert_after(cid, entry["id"], self.preview["entry"], snapshot, clip=self.preview["clip"],
                                       direction=text if directed else "")
                else:
                    store.replace_take(cid, entry["id"], self.preview["entry"]["text"], self.preview["clip"],
                                       replacement=self.preview["entry"])
                    self.heard.pop(entry.get("line_number"), None)
        finally:
            if self.preview is not None:
                session.end_runs()
                session.refs.clear()
                self.preview = None
                self.visible, self.seen = original, seen
                self.scene, self.exchange = chapter, exchange
                session.playback = Playback(session, session.playback.last_number)
            session.looks = store.looks(cid)
            session.transcript.clear()
            rows = store.transcript(cid)
            session.transcript.extend(rows)
            session.checkpoints.sync(rows)
            self.rewind_pending = True
            session.clips = store.clips(cid)
            session.line_seconds = {c["id"]: round(max(0, c["to"] - c["from"] - (0 if c.get("interrupted") else TAIL_SECONDS)), 3)
                                    for c in session.clips}
            if edit in ("rewind", "redirect"):
                self._restore(session, entry, snapshot)
            session.service.publish({"type": "session", "session": session.describe()})

    def _take(self, session, take):
        # Like a written scene, split only when a cold actor has to enter.
        slots = {a["name"].lower(): i for i, a in enumerate(session.avatars, 1)}
        speakers = [slots[row["speaker"].lower()] for row in take.rows]
        if take.samples is None:
            self._voices_for(session, set(speakers))
        if self.edit:
            self._edit_line(session, take.rows[0]["speech"], take.speaker, take)
            return True
        self.update(session, "playing")
        batch = []
        for row, slot in zip(take.rows, speakers):
            run = session.runs.get(session.cast_ids[slot-1])
            if slot not in self.visible and (run is None or run.ended.is_set()):
                if batch:
                    self._perform(session, batch)
                    batch = []
                if session._interrupted() or session.stopping.is_set():
                    return
                self._seat(session, self._seats_on_set(session, [], slot))
            self._apply_look(session, row, slot)
            batch.append(row)
        self._perform(session, batch, take.samples)
        self._wait_playback(session)
        self.cue = "\n".join(filter(None, (self.cue, "Continue after the user's performed lines without repeating them.")))

    def _direction(self, session, actor, text, recording, marks=None):
        self.direction_marks = marks
        if actor is None:
            return
        if isinstance(recording, StageTake):
            if marks:
                marks["heard"] = marks["said"] = time.perf_counter()
            return self._take(session, recording)
        if not actor or recording or self.edit:
            session._rest_avatar()
        if recording:
            session.status("hearing", "Transcribing")
            try:
                session.service.ears.load()
                with session.turn.hold():
                    text, _ = session.service.ears.transcribe(recording)
            finally:
                recording.unlink(missing_ok=True)
            if not text:
                raise ValueError("No speech detected. Send a direction to continue.")
        if marks:
            marks["heard"] = time.perf_counter()
        if actor and (not self.edit or self.edit[0] != "rewind"):
            self._voices_for(session, [session.cast_ids.index(actor) + 1])
        if self.edit:
            self._edit_line(session, text, actor)
            if self.edit[0] != "redirect":
                return True
            self.edit = None
        if actor:
            slot = session.cast_ids.index(actor) + 1
            self._seat(session, self._seats_on_set(session, [], slot))

            name = session.avatars[slot - 1]["name"]
            self.user_actor = actor
            try:
                row = dict(speaker=name, speech=text)
                self._apply_look(session, row, slot)
                self._perform(session, [row])
                self._wait_playback(session)
            finally:
                self.user_actor = None
            cue = f"Already performed by {name} (do not repeat): {text}"
        else:
            session.say_line("director", "Director", text)
            cue = text
            self.notes.append(text)
            count = requested_rounds(text)
            if count:
                self.rounds_left = count
                self.round_request = text
            elif self.rounds_left:
                self.round_request += "\n" + text
        self.cue = "\n".join(filter(None, (self.cue, cue)))

    def _wait_for_input(self, session, phase="waiting"):
        with session.playback.lock:
            if not self.commands.empty() or session.stopping.is_set():
                return
            self.wake.clear()
            self.update(session, phase)
            session.status("listening", "Curtain Call" if phase == "finished" else "Waiting for Direction")
        while self.commands.empty() and not session.stopping.is_set():
            if self.wake.wait(1):
                break

    def run(self, session):
        if self.archive:
            self.encore = not self.play.free_stage and self.scene >= len(self.draft.chapters)
            session.status("listening", "Restoring the Stage")
        else:
            self.scene = 1
        if self.play.free_stage or self.archive and self.commands.empty():
            session.status("loading", "Preparing the Cast")
            with session._warming:
                session._warm_cast()
            self.update(session, "preparing")
            self._wait_for_input(session)
        prepared = None
        while not session.stopping.is_set():
            try:
                if not self.commands.empty():
                    prepared = None
                    self.rewind_pending = True
                    if self.queued:
                        while session.paused and not session.stopping.wait(.05):
                            pass
                        if session.stopping.is_set():
                            return
                        with session.playback.lock:
                            self.queued.clear()
                            self.update(session, "directing")
                    report = session.playback.take_feedback()
                    if report and not self.edit:
                        # The rendering seat can be ahead of the on-screen seat.
                        last = next((e for e in reversed(session.transcript) if e.get("stage") and e.get("avatar")), None)
                        if last:
                            self._restore(session, last)
                            self.update(session, self.phase)
                    if isinstance(report, dict) and report.get("partial_line"):
                        self.heard[report["partial_line"]] = report.get("heard", "").rstrip("…") + "…"
                    session._interrupt.clear()
                    self.cue = ""
                    request_exchange = False
                    while True:
                        command = self.commands.get_nowait()
                        if isinstance(command[2], VoiceScript):
                            command[2].run(session)
                            self._wait_for_input(session, command[1])
                            break
                        request_exchange |= not command[0]
                        if command[0] is not None:
                            self.processing = command[0]
                            self.update(session, "directing")
                        edited = self._direction(session, *command)
                        if edited or self.commands.empty() or session._interrupted() or session.stopping.is_set():
                            break
                    analyzed = isinstance(command[2], VoiceScript)
                    del command  # release a recording before parking the worker
                    if analyzed or not self.commands.empty():
                        continue
                    if edited:
                        finished = self.edit[0] != "rewind" and self.encore
                        self.edit = None
                        self._wait_for_input(session, "finished" if finished else "waiting")
                        continue
                    if not self.auto_continue and not request_exchange:
                        self._wait_for_input(session)
                        continue
                if session.stopping.is_set():
                    return
                if prepared is None:
                    session._rest_avatar()
                    self.update(session, "improvising")
                    session.status("thinking" if session.ready else "loading", "Playing" if self.play.free_stage else f"Playing Chapter {self.scene}")
                    scene = self.write(session)
                else:
                    scene, prepared = prepared, None
                if not self.commands.empty():
                    continue
                if scene is None or session.stopping.is_set():
                    return
                self._voices_for(session, (line.actor for line in scene.lines))
                if session.stopping.is_set():
                    return
                with session.playback.lock:
                    if not self.commands.empty():
                        continue  # the director intervened while Deepy was writing this exchange
                    self.cue = ""
                    if session.ready:
                        self.update(session, "playing")
                self.direction_marks = getattr(scene, "_marks", None)
                try:
                    self._scene(session, scene)
                finally:
                    self.current_scene = None
                upcoming = self._next_exchange()
                if self.rounds_left:
                    self.rounds_left -= 1
                    if not self.rounds_left:
                        self.round_request = ""
                advance = self.auto_continue or self.rounds_left > 0
                prepared = getattr(scene, "_following", None) if advance else None
                if prepared is None and advance:
                    prepared = self._write_ahead(session, upcoming)
                if advance and upcoming:
                    # A freshly written exchange can run ahead exactly like a stacked
                    # one. The browser owns presentation order and the director's cut.
                    if session.paused or session.playback.buffer_full():
                        self._wait_playback(session, prepared, upcoming=upcoming, advancing=True)
                else:
                    self._wait_playback(session)
                with session.playback.lock:
                    if not self.commands.empty() or session.stopping.is_set():
                        continue
                    if upcoming:
                        self.scene, self.exchange = upcoming
                        if self.auto_continue or self.rounds_left:
                            continue
                    if not self.auto_continue:
                        self.rewind_pending = True
                        prepared = None
                self._wait_for_input(session, "waiting" if not self.auto_continue else "finished")
            except (ValueError, RuntimeError, OSError) as error:
                self.edit = None
                if not session.ready:
                    raise
                session.service.publish({"type": "error", "text": str(error)})
                self._wait_for_input(session)
