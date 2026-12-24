# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import os
import re
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont, ImageOps

from preprocessing.sam3 import masks as sam3_masks
from shared.utils.audio_video import _get_codec_params
from shared.utils.utils import get_resampled_video_transparent, get_video_info_details, has_image_file_extension, rgb_bw_to_rgba_mask, sanitize_file_name
from shared.utils.virtual_media import get_virtual_image, strip_virtual_media_suffix


PROCESS_ID = "magic_mask"
PROCESS_NAME = "Magic Mask"
DEFAULT_FILL_HOLE_AREA = sam3_masks.FILL_HOLE_AREA
OUTPUT_DIR = "mask_outputs"


def parse_keywords(keyword_text: str | Iterable[str]) -> list[str]:
    if isinstance(keyword_text, str):
        candidates = re.split(r"[\n,;]+", keyword_text)
    else:
        candidates = keyword_text
    return [str(keyword).strip() for keyword in candidates if str(keyword).strip()]


def query_download_def():
    from preprocessing.sam3.assets import query_download_def as query_sam3_download_def

    return query_sam3_download_def()


def _fill_hole_area(no_hole):
    return DEFAULT_FILL_HOLE_AREA if bool(no_hole) else 0


def _open_image(image):
    if isinstance(image, dict):
        image = image.get("path") or image.get("name") or image.get("orig_name")
    virtual_image = get_virtual_image(image) if isinstance(image, str) else None
    if virtual_image is not None:
        image = virtual_image
    elif isinstance(image, str):
        image = Image.open(strip_virtual_media_suffix(image))
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raise ValueError("Magic Mask needs a control image.")
    return ImageOps.exif_transpose(image).convert("RGB")


def _media_path(path):
    if isinstance(path, dict):
        path = path.get("path") or path.get("name") or path.get("orig_name")
    return path


def _video_to_numpy(video_path, max_time_seconds=None, *, preview_frame=None):
    video_path = _media_path(video_path)
    if not video_path:
        raise ValueError("Magic Mask needs a control video.")
    if isinstance(video_path, str) and has_image_file_extension(video_path):
        image = _open_image(video_path)
        width, height = image.size
        return np.asarray(image, dtype=np.uint8)[None], 1, width, height
    details = get_video_info_details(video_path)
    fps = details.get("fps_float") or details.get("fps") or 1
    width = int(details.get("display_width") or details.get("width") or 0)
    height = int(details.get("display_height") or details.get("height") or 0)
    frame_count = int(details.get("frame_count") or 1)
    if max_time_seconds is not None:
        frame_count = min(frame_count, max(1, int(round(float(fps) * float(max_time_seconds)))))
    frames = get_resampled_video_transparent(video_path, preview_frame or 0, 1 if preview_frame is not None else frame_count, fps, bridge="torch")
    if torch.is_tensor(frames):
        frames = frames.detach().cpu().numpy()
    elif hasattr(frames, "asnumpy"):
        frames = frames.asnumpy()
    else:
        frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[0] == 0:
        raise ValueError("Magic Mask could not read any control video frames.")
    if frames.shape[-1] > 3:
        frames = frames[..., :3]
    if frames.shape[-1] == 1:
        frames = np.repeat(frames, 3, axis=-1)
    if width > 0 and height > 0 and frames.shape[1:3] != (height, width):
        frames = np.stack([np.asarray(Image.fromarray(frame).resize((width, height), resample=Image.Resampling.LANCZOS)) for frame in frames], axis=0)
    return frames.astype(np.uint8, copy=False), fps, width, height


def _interior_points(mask):
    """Seed SAM's point prompt from the interior of a keyword detection."""
    import cv2
    if not mask.any():
        raise ValueError("Choose an object with a matching mask first.")
    # Spread the seeds along the object while avoiding thin boundary pixels.
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    region = np.pad(mask[y:y + h, x:x + w].astype(np.uint8), 1)
    distance = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    radius = max(1, round(max(w, h) / 4))
    points = []
    for _ in range(3):
        _, score, _, (cx, cy) = cv2.minMaxLoc(distance)
        if not score:
            break
        points.append([cx + x - 1, cy + y - 1])
        cv2.circle(distance, (cx, cy), radius, 0, -1)
    return points


@dataclass(frozen=True)
class MaskDraft:
    """One popup's CPU-only editing history. No video or predictor session is held between clicks."""
    frame: np.ndarray
    video_path: str | None = None
    frame_count: int = 1
    frame_idx: int = 0
    palette: list | None = None
    history: tuple = ()
    source_key: tuple | None = None
    mask_key: tuple | str | None = None
    object_picker: bool = False

    @classmethod
    def open(cls, image, video_path, palette):
        if video_path is None:
            return cls(np.asarray(_open_image(image)), palette=palette)
        path = _media_path(video_path)
        frame = _video_to_numpy(path, preview_frame=0)[0][0]
        count = 1 if has_image_file_extension(path) else int(get_video_info_details(path).get("frame_count") or 1)
        return cls(frame, path, count, palette=palette)

    def restore_objects(self, mask):
        """Keep saved shapes verbatim. Interior points seed any later SAM refinement."""
        from shared.utils.object_masks import split_mask
        if mask is None or not mask.getbbox():
            return self
        height, width = self.frame.shape[:2]
        edits = []
        for number, region in enumerate(split_mask(mask, (width, height), self.palette), 1):
            points = _interior_points(region)
            prompt = sam3_masks.point_prompt(0, points, [1] * len(points), width, height)
            prompt.update(number=number, mask_id=uuid.uuid4().hex, seed_count=len(points), exclude=False, restored=True)
            edits.append((prompt, {"out_binary_masks": region[None], "out_obj_ids": np.array([0])}))
        return replace(self, history=tuple(edits))

    def seek(self, frame_number):
        if self.layers:
            raise ValueError("Clear the selection before changing the reference frame.")
        index = int(frame_number) - 1
        return replace(self, frame_idx=index, frame=_video_to_numpy(self.video_path, preview_frame=index)[0][0], history=())

    @property
    def layers(self):
        # A refinement replaces its own mask in place. Keep the edit log so
        # Undo can also restore a removed mask at its original position.
        layers = {}
        for prompt, outputs in self.history:
            key = prompt["mask_id"]
            if prompt["type"] == "remove":
                del layers[key]
            else:
                layers[key] = (prompt, outputs)
        return list(layers.values())

    @property
    def active_id(self):
        # The last edit, rather than the last row, may have refined an earlier object.
        layers = self.layers
        if not layers:
            return None
        prompt = self.history[-1][0]
        if prompt["type"] == "remove":
            prompt = layers[-1][0]
        if "focus" in prompt:
            return prompt["focus"]
        key = prompt["mask_id"]
        return f'{key}-{next(reversed(prompt["objects"]))}' if "objects" in prompt else key

    def click(self, point, exclude=False, refine=False, *, mask_id=None, pending=()):
        """A plain click always starts an object. Refinements target a stable list entry."""
        points, labels = [point], [1]
        height, width = self.frame.shape[:2]
        extra = {}
        if refine:
            mask_id = mask_id if mask_id is not None else self.active_id
            key, _, part = (mask_id or "").partition("-")
            target = next(((p, out) for p, out in self.layers if p["mask_id"] == key), None)
            if target is None:
                raise ValueError("Select an object to refine first.")
            previous, outputs = target
            if previous["type"] == "keyword":
                row = previous.get("objects", {"": 0}).get(part)
                if row is None or row >= len(outputs["out_binary_masks"]):
                    raise ValueError("Select an object with a matching mask first.")
                extra["keyword_target"] = key
                correction = previous.get("corrections", {}).get(part)
                if correction is None:
                    seeds = _interior_points(outputs["out_binary_masks"][row])
                    previous = dict(points=seeds, labels=[1] * len(seeds), exclude=False, seed_count=len(seeds))
                else:
                    previous = correction[0]
            elif part:
                raise ValueError("Select an object to refine first.")
            if "seed_count" in previous:
                extra["seed_count"] = previous["seed_count"]
            points = previous["points"] + [point]
            labels = previous["labels"] + [int(not exclude)]
            exclude = previous["exclude"]
            number = previous.get("number")
        else:
            if exclude and not pending and not self.layers:
                raise ValueError("Select something first, then click what to exclude.")
            mask_id = uuid.uuid4().hex
            number = 1 + max((p["number"] for p, _ in self.history if p["type"] == "points"), default=0)
            number += sum(p["type"] == "points" for p in pending)
        return dict(sam3_masks.point_prompt(self.frame_idx, points, labels, width, height),
                    exclude=exclude, refine=refine, mask_id=mask_id, number=number, **extra)

    def keywords(self, text):
        return [dict(sam3_masks.keyword_prompt(self.frame_idx, word), mask_id=uuid.uuid4().hex) for word in parse_keywords(text)]

    def extend(self, prompts, progress):
        outputs = sam3_masks.preview(self.frame, prompts, progress)
        return self.add_results(zip(prompts, outputs))

    def add_results(self, results):
        # Keep a whole keyword as one undo step. The numbers are stable
        # through removals, largest first to match Max Objects.
        edits = []
        for prompt, outputs in results:
            if "keyword_target" in prompt:
                # Replace only this detection. The original rows are shared across
                # undo steps and are also needed to identify video tracks.
                # One batch can correct several matches of the same keyword.
                parent, original = next(row for row in reversed(self.layers + edits) if row[0]["mask_id"] == prompt["keyword_target"])
                corrections = parent.get("corrections", {}).copy()
                part = prompt["mask_id"].partition("-")[2]
                corrections[part] = (prompt, outputs)
                edits.append((dict(parent, corrections=corrections, focus=prompt["mask_id"]), original))
                continue
            if prompt["type"] == "keyword" and len(outputs["out_binary_masks"]) > 1:
                masks = outputs["out_binary_masks"]
                order = sorted(range(len(masks)), key=lambda i: np.count_nonzero(masks[i]), reverse=True)
                prompt = dict(prompt, objects={str(n): i for n, i in enumerate(order, 1)})
            edits.append((prompt, outputs))
        return replace(self, history=self.history + tuple(edits))

    def remove(self, mask_id):
        key, _, number = mask_id.partition("-")
        for prompt, outputs in self.layers:
            if prompt["mask_id"] != key:
                continue
            if "objects" in prompt:
                objects = prompt["objects"].copy()
                removed = objects.pop(number, None)
                if removed is None:
                    return self
                if objects:
                    # Like refining a click, replace just this layer. All
                    # versions share the same reference-frame mask array.
                    omitted = prompt.get("omitted", ()) + (removed,)
                    updated = dict(prompt, objects=objects, omitted=omitted)
                    updated.pop("focus", None)
                    if "corrections" in updated:
                        updated["corrections"] = {n: edit for n, edit in updated["corrections"].items() if n != number}
                    edit = (updated, outputs)
                    return replace(self, history=self.history + (edit,))
            elif number:
                return self
            edit = (dict(type="remove", mask_id=key), None)
            return replace(self, history=self.history + (edit,))
        return self

    def video_prompts(self):
        prompts = []
        for prompt, outputs in self.layers:
            if prompt["type"] != "keyword":
                prompts.append(prompt)
                continue
            prompt = prompt.copy()
            prompt.pop("focus", None)
            objects = prompt.pop("objects", {"": 0})
            corrections = prompt.pop("corrections", {})
            omitted = [*prompt.pop("omitted", ()), *(objects[n] for n in corrections)]
            if omitted:
                prompt["omitted_masks"] = [outputs["out_binary_masks"][i] for i in omitted]
            # Continue tracking the other keyword matches and new arrivals.
            prompts.append(prompt)
            prompts.extend(corrections[n][0] for n in objects if n in corrections)
        return prompts

    def undo(self, clear=False):
        return replace(self, history=() if clear else self.history[:-1])

    def selection(self, limit, negative, *, on_layer=None):
        composition = sam3_masks.Composition((1, *self.frame.shape[:2]), self.palette, limit)
        for index, (prompt, outputs) in enumerate(self.layers):
            if prompt.get("corrections"):
                masks = outputs["out_binary_masks"].copy()
                for part, (_, corrected) in prompt["corrections"].items():
                    row = prompt.get("objects", {"": 0})[part]
                    masks[row] = sam3_masks.preview_mask(self.frame, corrected)
                outputs = dict(outputs, out_binary_masks=masks)
            if "objects" in prompt:
                masks = outputs["out_binary_masks"]
                # Use original row indices as IDs within the preview. Merge
                # the keyword once, including hole filling and object limits.
                instances = dict(out_binary_masks=masks, out_obj_ids=np.arange(len(masks)))
                composition.merge(index, 0, instances, omitted=prompt.get("omitted"))
                if on_layer is not None:
                    for number, i in prompt["objects"].items():
                        item = dict(prompt, mask_id=f'{prompt["mask_id"]}-{number}', number=number)
                        over_limit = composition.limit is not None and (index, i) not in composition.colors
                        on_layer(item, sam3_masks.preview_mask(self.frame, {"out_binary_masks": masks[i:i + 1]}), over_limit)
                continue
            selected = composition.merge(index, 0, outputs, prompt.get("exclude", False), preserve=prompt.get("restored", False))
            if on_layer is not None:
                # A capped-out mask still has a removable entry. Show its
                # original detection without adding it back to the result.
                over_limit = not selected.any() and outputs["out_binary_masks"].any()
                on_layer(prompt, sam3_masks.preview_mask(self.frame, outputs) if over_limit else selected, over_limit)
        return finalize_masks(composition.mask[0], negative_mask=negative)

    def paint(self, limit, negative, *, on_layer=None, fade_background=False):
        layers = self.layers
        if not layers:
            return self.frame
        mask = self.selection(limit, negative, on_layer=on_layer)
        painted = self.frame.copy()
        selected = mask.any(axis=-1) if mask.ndim == 3 else mask
        if fade_background:
            # Leave selected pixels untouched. Keep dark as well as light background detail visible.
            luma = np.asarray(Image.fromarray(self.frame).convert("L"))
            painted[~selected] = (24 + luma[~selected, None] * np.float32(.46)).astype(np.uint8)
        else:
            color = mask[selected] if mask.ndim == 3 else np.array([18, 209, 195], dtype=np.uint8)
            painted[selected] = painted[selected] * np.float32(.53) + color * np.float32(.47)
        image = Image.fromarray(painted)
        draw = ImageDraw.Draw(image)
        radius = max(3, round(max(image.size) / 145))
        font = None
        for layer, _ in layers:
            entries = [(layer, None)] if layer["type"] == "points" else layer.get("corrections", {}).values()
            for prompt, _ in entries:
                start = prompt.get("seed_count", 0)
                for (x, y), label in zip(prompt["points"][start:], prompt["labels"][start:]):
                    color = "#f43f5e" if bool(label) == prompt["exclude"] else "#10b981"
                    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline="white", width=max(1, radius // 3))
                if start:
                    continue
                if font is None:
                    font = ImageFont.load_default(size=radius * 3)
                x, y = prompt["points"][0]
                side = 1 if x < image.width - 8 * radius else -1
                draw.text((x + side * radius * 2, max(2 * radius, min(y, image.height - 2 * radius))), str(prompt["number"]),
                          anchor="lm" if side == 1 else "rm", font=font, fill="white", stroke_width=max(1, radius // 3), stroke_fill="black")
        return image


def _run_sam3(video: np.ndarray, keywords: list[str], batch_size, no_hole, progress_callback=None, colorize_objects=False, color_palette=None, max_colored_objects=None, *, suspend=False) -> np.ndarray:
    from preprocessing.sam3.preprocessor import DEFAULT_INSTANCE_PALETTE_RGB

    palette = None
    if colorize_objects:
        palette = DEFAULT_INSTANCE_PALETTE_RGB if color_palette is None else color_palette
    prompts = [sam3_masks.keyword_prompt(0, keyword) for keyword in keywords]
    try:
        return sam3_masks.track(video, prompts, batch_size=batch_size, palette=palette, limit=max_colored_objects,
                                fill_hole_area=_fill_hole_area(no_hole), progress=progress_callback)
    finally:
        # Deepy's image and video exports have no editor close event. Give
        # the GPU back before encoding the output, keeping SAM3's graphs.
        if suspend:
            sam3_masks.suspend()


def prepare_image_mask_input(image) -> tuple[Image.Image, np.ndarray]:
    image = _open_image(image)
    return image, np.asarray(image, dtype=np.uint8)[None]


def prepare_video_mask_input(video_path, max_time_seconds=None) -> tuple[str, np.ndarray, float]:
    video_path = _media_path(video_path)
    if not video_path:
        raise ValueError("Magic Mask needs a control video.")
    video, fps, _, _ = _video_to_numpy(video_path, max_time_seconds=max_time_seconds)
    return video_path, video, fps


def generate_keyword_masks(video: np.ndarray, keyword_text: str | Iterable[str], *, batch_size=None, no_hole=True, progress_callback=None, colorize_objects=False, color_palette=None, max_colored_objects=None) -> np.ndarray:
    keywords = parse_keywords(keyword_text)
    if len(keywords) == 0:
        return np.zeros((*video.shape[:3], 3), dtype=np.uint8) if colorize_objects else np.zeros(video.shape[:3], dtype=np.bool_)
    return _run_sam3(video, keywords, batch_size, no_hole, progress_callback=progress_callback, colorize_objects=colorize_objects, color_palette=color_palette, max_colored_objects=max_colored_objects)


def merge_keyword_masks(current_mask: np.ndarray | None, keyword_mask: np.ndarray) -> np.ndarray:
    if keyword_mask.ndim == 4 and keyword_mask.shape[-1] == 3:
        if current_mask is None:
            return keyword_mask.copy()
        merged = current_mask.copy()
        selector = keyword_mask.any(axis=-1)
        merged[selector] = keyword_mask[selector]
        return merged
    keyword_mask = keyword_mask.astype(bool, copy=False)
    return keyword_mask.copy() if current_mask is None else (current_mask | keyword_mask)


def finalize_masks(mask: np.ndarray, *, negative_mask=False) -> np.ndarray:
    if mask.ndim >= 3 and mask.shape[-1] == 3 and mask.dtype != np.bool_:
        if negative_mask:
            return ~mask.any(axis=-1)
        return mask.astype(np.uint8, copy=False)
    if negative_mask:
        mask = ~mask
    return mask


def mask_to_image(mask: np.ndarray) -> Image.Image:
    if mask.ndim == 3 and mask.shape[-1] == 3:
        return Image.fromarray(mask.astype(np.uint8, copy=False), mode="RGB")
    return Image.fromarray(mask.astype(np.uint8) * 255, mode="L")


def _magic_mask_video_codec_params(width, height, fps):
    params = dict(_get_codec_params("libx264_10", "mp4", size=(width, height)))
    if float(fps) != int(fps):
        params["input_params"] = ["-r", f"{fps:.9f}"]
    params["macro_block_size"] = 1
    if params.get("pixelformat") == "yuv420p":
        params["pixelformat"] = "yuv444p"
    return params


def save_mask_video(video_path: str, masks: np.ndarray, fps: float, keywords: list[str], *, codec_type=None, output_dir=OUTPUT_DIR, abort_callback=None, background_color=None) -> str:
    # codec_type is kept for compatibility; Magic Mask outputs are always MP4 libx264_10.
    height, width = masks.shape[1:3]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(strip_virtual_media_suffix(video_path)).stem
    keywords_suffix = truncate_keywords_for_path(keywords)
    output_path = Path(output_dir) / f"{sanitize_file_name(stem)}_magic_mask_{keywords_suffix}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.mp4"
    output_path = os.fspath(output_path)
    params = _magic_mask_video_codec_params(width, height, fps)
    writer = imageio.get_writer(output_path, fps=fps, ffmpeg_log_level="error", **params)
    try:
        with writer:
            for frame in masks:
                if abort_callback is not None:
                    abort_callback()
                if frame.ndim == 2:
                    frame = np.repeat((frame.astype(np.uint8) * 255)[..., None], 3, axis=-1)
                elif background_color is not None:
                    frame = frame.copy()
                    frame[~frame.any(axis=-1)] = background_color
                writer.append_data(frame)
        if abort_callback is not None:
            abort_callback()
    except Exception:
        Path(output_path).unlink(missing_ok=True)
        raise
    return output_path


def generate_image_mask(image, keyword_text, *, batch_size=None, no_hole=True, negative_mask=False, colorize_objects=False, color_palette=None, max_colored_objects=None) -> tuple[Image.Image, Image.Image, list[str]]:
    keywords = parse_keywords(keyword_text)
    if len(keywords) == 0:
        raise ValueError("Enter at least one keyword.")
    image, video = prepare_image_mask_input(image)
    mask = finalize_masks(_run_sam3(video, keywords, batch_size, no_hole, colorize_objects=colorize_objects, color_palette=color_palette, max_colored_objects=max_colored_objects, suspend=True)[0], negative_mask=negative_mask)
    mask_image = mask_to_image(mask)
    return image, mask_image, keywords


def generate_video_mask(video_path, keyword_text, *, batch_size=None, no_hole=True, negative_mask=False, codec_type=None, output_dir=OUTPUT_DIR, colorize_objects=False, color_palette=None, max_colored_objects=None, background_color=None, max_time_seconds=None) -> tuple[str, list[str]]:
    keywords = parse_keywords(keyword_text)
    if len(keywords) == 0:
        raise ValueError("Enter at least one keyword.")
    video_path, video, fps = prepare_video_mask_input(video_path, max_time_seconds=max_time_seconds)
    masks = finalize_masks(_run_sam3(video, keywords, batch_size, no_hole, colorize_objects=colorize_objects, color_palette=color_palette, max_colored_objects=max_colored_objects, suspend=True), negative_mask=negative_mask)
    return save_mask_video(video_path, masks, fps, keywords, output_dir=output_dir, background_color=background_color), keywords


def truncate_keywords_for_path(keywords: list[str]) -> str:
    suffix = sanitize_file_name("_".join(keywords), "_").strip("_")
    return suffix[:40] or "mask"


def mask_image_to_rgba_layer(mask_image: Image.Image):
    if mask_image.mode == "RGB":
        rgb = np.asarray(mask_image, dtype=np.uint8)
        alpha = (rgb.any(axis=-1).astype(np.uint8) * 255)
        return Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")
    return rgb_bw_to_rgba_mask(mask_image)


def build_image_editor_value(background: Image.Image, mask_image: Image.Image):
    return {"background": background, "composite": None, "layers": [mask_image_to_rgba_layer(mask_image)]}
