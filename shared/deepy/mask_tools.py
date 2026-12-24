# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Editable Magic Mask results for Deepy's create_mask action."""

import os
from dataclasses import dataclass, replace

import numpy as np

from preprocessing.sam3 import masks as sam3
from shared import magic_mask
from shared.utils import download
from shared.utils.object_masks import INSTANCE_COLORS


def file_key(path):
    stat = os.stat(path)
    return os.path.normcase(os.path.abspath(path)), stat.st_size, stat.st_mtime_ns


@dataclass(frozen=True)
class Selection:
    source_id: str
    draft: magic_mask.MaskDraft
    ids: dict[int, str]
    next_id: int
    invert: bool
    seconds: float | None
    instances: bool = False

    def remember(self, cache, record):
        # Only the reference frame and its CPU detections survive a call. Keep
        # revisions independent, including when branching from an older mask.
        draft = replace(self.draft, history=tuple(self.draft.layers), mask_key=file_key(record["path"]))
        cache.pop(record["media_id"], None)
        cache[record["media_id"]] = replace(self, draft=draft)
        # Edits share the frame and most arrays. Count each allocation only
        # once, and always allow the latest result to be edited.
        arrays = {}
        for index, key in enumerate(reversed(list(cache))):
            saved = cache[key].draft
            arrays[id(saved.frame)] = saved.frame.nbytes
            for prompt, output in saved.history:
                masks = output["out_binary_masks"]
                arrays[id(masks)] = masks.nbytes
                for _, corrected in prompt.get("corrections", {}).values():
                    masks = corrected["out_binary_masks"]
                    arrays[id(masks)] = masks.nbytes
            if index >= 8 or (index > 0 and sum(arrays.values()) > (128 << 20)):
                del cache[key]


def resolve(record, cache, resolve_media):
    previous = cache.get(record["media_id"])
    if previous is None:
        return record, None
    source = resolve_media(previous.source_id)
    if not source or previous.draft.source_key != file_key(source["path"]) or previous.draft.mask_key != file_key(record["path"]):
        raise ValueError("The original media or the mask changed. Start a new selection on the source media.")
    return source, previous


def _validate(previous, keywords, points, remove):
    if not keywords and not points and not remove:
        raise ValueError("Supply keywords, points, or remove_objects.")
    ids = previous.ids if previous else {}
    for point in points:
        if not isinstance(point, dict) or point.keys() - {"x", "y", "exclude", "object_id"}:
            raise ValueError("Each point takes x, y and optionally exclude and object_id.")
        if any(type(point.get(axis)) is not int or not 0 <= point[axis] <= 1000 for axis in ("x", "y")):
            raise ValueError("Point x and y must be integers from 0 to 1000, relative to the frame.")
        if type(point.get("exclude", False)) is not bool:
            raise ValueError("Point exclude must be true or false.")
        if point.get("object_id") in remove:
            raise ValueError("Cannot refine and remove the same object.")
    for number in [*remove, *(p["object_id"] for p in points if "object_id" in p)]:
        if previous is None:
            raise ValueError("To remove or refine objects, pass the media_id of a recent create_mask result from this session.")
        if type(number) is not int or number not in ids:
            raise ValueError(f"Unknown object_id {number}. Available IDs for this mask are {list(ids)}.")


def _prompts(draft, ids, keywords, points):
    additions = draft.keywords(keywords)
    refinements = {}
    h, w = draft.frame.shape[:2]
    for click in points:
        xy = [round(click[k] * (size - 1) / 1000) for k, size in (("x", w), ("y", h))]
        exclude = click.get("exclude", False)
        if "object_id" not in click:
            additions.append(draft.click(xy, exclude, pending=additions))
            continue
        key = ids[click["object_id"]]
        if key not in refinements:
            refinements[key] = draft.click(xy, exclude, refine=True, mask_id=key)
        else:
            # Several corrections of one object need just one decoder pass.
            prompt = refinements[key]
            prompt.update(sam3.point_prompt(draft.frame_idx, prompt["points"] + [xy], prompt["labels"] + [int(not exclude)], w, h))
    return list(refinements.values()), additions


def _run(draft, refinements, additions, frames):
    changes = refinements + additions
    if frames is None and not changes:
        return draft, None
    if not draft.layers and not additions:
        return draft, np.zeros(frames.shape[:3], dtype=bool)
    try:
        if frames is None:
            return draft.extend(changes, None), None

        # Stage point prompts in their original positions. Tracking supplies
        # their actual reference detections without a separate preview pass.
        plan = draft.add_results((prompt, None) for prompt in refinements)
        pending = {p["mask_id"] for p in changes}
        results = []

        def capture(prompt, output):
            if prompt["mask_id"] in pending:
                results.append((prompt, sam3.preview_output(draft.frame, output)))

        masks = sam3.track(frames, plan.video_prompts() + additions, on_reference=capture)
        return draft.add_results(results), masks
    finally:
        sam3.suspend()


def render(source, previous, keywords, points, remove, invert, seconds, output_path, *, instances=False):
    _validate(previous, keywords, points, remove)
    path = source["path"]
    video = source["media_type"] == "video"
    if instances and (video or invert):
        raise ValueError("Individual object masks require a still image and invert=false.")
    ids = previous.ids if previous else {}
    draft = previous.draft if previous else None
    for number in dict.fromkeys(remove):
        draft = draft.remove(ids[number])
    has_selection = draft is not None and draft.layers
    if not has_selection and not keywords and points and points[0].get("exclude"):
        raise ValueError("Select something with keywords or a positive point before excluding an object.")
    if keywords or points or (video and has_selection):
        download.process_files_def(**magic_mask.query_download_def())
    frames = None
    if video:
        _, frames, fps = magic_mask.prepare_video_mask_input(path, max_time_seconds=seconds)
    if draft is None:
        draft = magic_mask.MaskDraft(frames[0].copy(), path, len(frames)) if video else magic_mask.MaskDraft.open(path, None, None)
        draft = replace(draft, source_key=file_key(path))
    refinements, additions = _prompts(draft, ids, keywords, points)
    draft, masks = _run(draft, refinements, additions, frames)
    del frames

    numbers = {key: number for number, key in ids.items()}
    next_id = previous.next_id if previous else 1
    objects, active = [], {}
    h, w = draft.frame.shape[:2]
    labels = np.zeros((h, w), dtype=np.uint8) if instances else None

    def describe(prompt, mask, over_limit):
        nonlocal next_id
        rows = np.flatnonzero(mask.any(axis=1))
        if not len(rows):
            return
        cols = np.flatnonzero(mask.any(axis=0))
        key = prompt["mask_id"]
        if key not in numbers:
            numbers[key] = next_id
            next_id += 1
        number = numbers[key]
        active[number] = key
        box = [round(1000 * int(v) / size) for v, size in ((cols[0], w), (rows[0], h), (cols[-1] + 1, w), (rows[-1] + 1, h))]
        item = {"object_id": number, "bbox": box}
        if prompt["type"] == "keyword":
            item["keyword"] = prompt["keyword"]
        else:
            item["exclude"] = prompt["exclude"]
        if instances and not item.get("exclude"):
            if number > len(INSTANCE_COLORS):
                raise ValueError("Instance mask IDs exceed the supported palette. Start a new selection on the source image.")
            item["mask_color"] = list(INSTANCE_COLORS[number - 1])
            labels[mask] = number
        objects.append(item)

    image = draft.selection(None, invert, on_layer=describe)
    if instances:
        labels[~image.astype(bool)] = 0
        visible = set(np.unique(labels)) - {0}
        if not visible:
            raise ValueError("No visible objects remain for the instance mask.")
        for item in objects:
            if item["object_id"] not in visible:
                item.pop("mask_color", None)
        image = np.asarray([(0, 0, 0), *INSTANCE_COLORS], dtype=np.uint8)[labels]
    keywords = [p["keyword"] for p, _ in draft.layers if p["type"] == "keyword"]
    if video:
        masks = magic_mask.finalize_masks(masks, negative_mask=invert)
        output_path = magic_mask.save_mask_video(path, masks, fps, keywords, output_dir=os.path.dirname(output_path))
    else:
        magic_mask.mask_to_image(image).save(output_path)
    selection = Selection(source["media_id"], draft, active, next_id, invert, seconds, instances)
    return selection, objects, keywords, output_path
