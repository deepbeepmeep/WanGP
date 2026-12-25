# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Plan consecutive shots within the selected editor's window limits."""
from __future__ import annotations

from typing import Any


def kept(shot: dict[str, Any]) -> bool:
    """A shot nothing changes in: its take is its part of the source, never the model's."""
    return not shot["cast"] and all(item["path"] == item["source"] for item in shot.get("painted_frames") or [])


def prompt_input(shot: dict[str, Any]) -> dict[str, Any]:
    """The shot data a video editor needs to write and check a window's prompt."""
    settings = shot["generation"].get("settings") or {}
    return {"id": shot["id"], "prompt": str(settings.get("prompt") or ""), "start": shot["source_range"][0], "seen": shot.get("seen"),
            "kept": kept(shot), "frames": [item["frame"] for item in shot.get("painted_frames") or []], "windows": settings.get("multi_prompts_gen_type") == "PW"}


def frames(group: list[dict[str, Any]]) -> int:
    return group[-1]["source_range"][1] - group[0]["source_range"][0]


def _valid(group: list[dict[str, Any]], maximum: int, limits: dict[str, Any]) -> bool:
    """Shots that can render as one: consecutive, of one template, no mask (a shot's mask covers its own clip), within one window of `maximum`
    frames and its limits on cuts and painted frames. One shot always can."""
    templates = {item["generation"].get("template") for item in group if not kept(item)}
    return len(group) == 1 or (all(one["source_range"][1] == two["source_range"][0] for one, two in zip(group, group[1:])) and len(templates) <= 1
                               and not any((item["generation"].get("settings") or {}).get("video_mask") for item in group) and frames(group) <= maximum
                               and len(group) <= limits["max_cuts_per_window"] + 1 and sum(len(item.get("painted_frames") or []) for item in group) <= limits["max_images_per_window"])


def plan(doc: dict[str, Any], minimum: int, maximum: int, limits: dict[str, Any], wanted: list[str] | tuple[str, ...] | None = None) -> list[list[dict[str, Any]]]:
    """The renders of a remake's shots asked for (`wanted`, all of them by default), in source order: consecutive shots asked for render together while
    they fit (_valid); a render still shorter than `minimum` frames takes the shots around it that no other render holds, the next one first, then
    shots from the end of the render before it while that one keeps its minimum."""
    shots = sorted((item for item in doc["shots"] if item.get("source_range")), key=lambda item: item["source_range"][0])
    asked = {shot["id"] for shot in shots} if wanted is None else set(wanted)
    if minimum <= 0:  # no minimum (Group rendering off): every shot alone
        return [[shot] for shot in shots if shot["id"] in asked]
    groups: list[list[dict[str, Any]]] = []
    for shot in shots:
        if shot["id"] not in asked:
            continue
        if groups and _valid([*groups[-1], shot], maximum, limits):
            groups[-1].append(shot)
        else:
            groups.append([shot])
    taken, order = {item["id"] for group in groups for item in group}, [shot["id"] for shot in shots]
    for group in groups:
        while frames(group) < minimum:
            after, before = order.index(group[-1]["id"]) + 1, order.index(group[0]["id"]) - 1
            candidates = [[*group, shots[after]] if after < len(shots) and shots[after]["id"] not in taken else None, [shots[before], *group] if before >= 0 and shots[before]["id"] not in taken else None]
            grown = next((candidate for candidate in candidates if candidate and _valid(candidate, maximum, limits)), None)
            if grown is None:
                break
            taken.update(item["id"] for item in grown)
            group[:] = grown
    for previous, group in zip(groups, groups[1:]):
        while frames(group) < minimum and len(previous) > 1 and frames(previous[:-1]) >= minimum and _valid([previous[-1], *group], maximum, limits):
            group.insert(0, previous.pop())
    return groups


def group_of(groups: list[list[dict[str, Any]]], shot_id: str) -> list[dict[str, Any]]:
    return next(group for group in groups if any(item["id"] == shot_id for item in group))
