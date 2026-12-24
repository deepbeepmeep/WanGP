# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import base64
import hashlib
import html
import io
import json
import math
import os
from contextlib import contextmanager
from dataclasses import replace

import gradio as gr
import numpy as np
from PIL import Image

from preprocessing.sam3 import masks as sam3_masks
from shared import magic_mask
from shared.gradio import metadata_events
from shared.gradio.progress import WangpProgress
from shared.gradio.field_help import WAND_ICON_SVG
from shared.utils.utils import image_editor_layer_to_rgb_mask
from shared.utils.virtual_media import get_virtual_media_entry, parse_virtual_media_path


MAGIC_WAND_LABEL = ""  # The shared SVG is inserted when the controls mount.
MAX_MAGIC_MASK_OBJECTS = 5
# Keep the two in-mask alpha values distinct from both background and outer rim.
_HIGHLIGHT_ALPHA = (72, 210, 255, 155)
_ORIGINAL_IMAGE_EDITOR = None


def _prepare_preview(state, draft):
    if draft is None or draft.layers or not sam3_masks.can_prepare_preview():
        return
    _prepare_idle(state, sam3_masks.prepare_preview, draft.frame)


def _prepare_keywords(state):
    if sam3_masks.can_prepare_keywords():
        _prepare_idle(state, sam3_masks.prepare_keywords)


def _prepare_idle(state, prepare, *args):
    from shared.utils.process_locks import register_GPU_resident

    if state.get("_magic_mask_open") is False:
        return
    with sam3_masks.preview_gpu(state) as idle:
        if not idle:
            return
        try:
            prepare(*args)
        finally:
            # A close can arrive during encoding. Register before checking so
            # either the close or this worker always gives back the reservation.
            if "_magic_mask_open" in state:
                register_GPU_resident(state, magic_mask.PROCESS_ID, magic_mask.PROCESS_NAME, sam3_masks.suspend)
                if not state["_magic_mask_open"]:
                    _finish_preview(state)


def _finish_preview(state):
    from shared.utils.process_locks import force_release_GPU_resident

    state["_magic_mask_open"] = False
    sam3_masks.interrupt_warmup()
    force_release_GPU_resident(state, magic_mask.PROCESS_ID)


def video_mask_controls_visible(video_prompt_type):
    video_prompt_type = video_prompt_type or ""
    return "V" in video_prompt_type and "U" not in video_prompt_type


def video_mask_dropdown_visible(mask_preprocessing, video_prompt_type):
    return mask_preprocessing is not None and mask_preprocessing.get("visible", True) and video_mask_controls_visible(video_prompt_type)


def video_mask_area_visible(video_prompt_type):
    return video_mask_controls_visible(video_prompt_type) and "A" in (video_prompt_type or "")


def _warm_control_media(state, metadata):
    mode, prompt_type, editor, image, video = metadata
    source = ((editor or {}).get("background") or image) if mode > 0 else video
    if source and video_mask_area_visible(prompt_type):
        sam3_masks.start_preview_warmup(state)


def magic_mask_button_updates(image_mode, video_prompt_type):
    mask_visible = video_mask_area_visible(video_prompt_type)
    image_outputs = image_mode > 0
    return gr.update(visible=mask_visible and image_outputs), gr.update(visible=mask_visible and not image_outputs)


def _magic_mask_object_colors(model_def):
    colors = model_def.get("magic_mask_object_colors", []) if isinstance(model_def, dict) else []
    return colors if isinstance(colors, (list, tuple)) and len(colors) > 0 else []


def _max_objects_limit(value):
    if value in (None, "", "all"):
        return None
    return min(max(1, int(value)), MAX_MAGIC_MASK_OBJECTS)


def _max_object_choices():
    return [("All", "all")] + [(str(index), index) for index in range(1, MAX_MAGIC_MASK_OBJECTS + 1)]


def _max_time_seconds(value):
    text = str(value or "").strip().replace(",", ".")
    if not text:
        return None
    seconds = float(text)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Max Time must be greater than 0 seconds.")
    return seconds


def _image_source(image_mask_guide, image_guide):
    if isinstance(image_mask_guide, dict) and image_mask_guide.get("background") is not None:
        return image_mask_guide["background"]
    return image_guide


def _image_layers(editor, mask=None):
    # The editor's live layers include brush edits. The separate image mask
    # can still contain the last applied mask after a layer is erased.
    if isinstance(editor, dict) and editor.get("background") is not None:
        layers = editor.get("layers") or []
    else:
        layers = [mask]
    for layer in layers:
        if layer is not None:
            if isinstance(layer, np.ndarray):
                layer = Image.fromarray(layer)
            yield image_editor_layer_to_rgb_mask(layer).convert("RGB")


def _image_mask_key(editor, mask=None):
    return tuple((rgb.size, hashlib.sha256(rgb.tobytes()).digest()) for rgb in _image_layers(editor, mask))


def _video_key(value, *, mask=False):
    path = magic_mask._media_path(value)
    if not path:
        return None
    spec = parse_virtual_media_path(path)
    if spec is not None:
        entry = get_virtual_media_entry(spec)
        if entry:
            return spec, id(entry.get("tensor", entry.get("image")))
    source = spec.source_path if spec else path
    if mask and not spec:
        # Gradio may move the generated MP4 into its own cache on Apply.
        from gradio.processing_utils import hash_file
        return hash_file(source)
    stat = os.stat(source)
    return spec or path, stat.st_size, stat.st_mtime_ns, stat.st_ino


def _open_draft(previous, image, video, editor, mask, palette, *, object_picker=False):
    if video is None:
        if object_picker and not palette:
            from preprocessing.sam3.preprocessor import DEFAULT_INSTANCE_PALETTE_RGB
            palette = DEFAULT_INSTANCE_PALETTE_RGB.tolist()
        current = magic_mask.MaskDraft.open(image, None, palette)
        key = _image_mask_key(editor, mask)
        if (previous is not None and previous.video_path is None and previous.mask_key == key
                and previous.object_picker == object_picker and previous.palette == palette and np.array_equal(previous.frame, current.frame)):
            return previous
        current = replace(current, mask_key=key, object_picker=object_picker)
        if object_picker:
            current = current.restore_objects(next(_image_layers(editor, mask), None))
        return current
    source_key = _video_key(video)
    mask_key = _video_key(mask, mask=True)
    if previous is not None and previous.source_key == source_key and previous.mask_key == mask_key and previous.palette == palette:
        return previous
    current = magic_mask.MaskDraft.open(None, video, palette)
    return replace(current, source_key=source_key, mask_key=mask_key)


def _report(progress, title, unit, *, frames_per_pass=None):
    def report(done, total):
        progress.check_cancelled()
        if frames_per_pass and total > frames_per_pass:
            index = max(0, done - 1) // frames_per_pass
            progress((done - index * frames_per_pass, frames_per_pass),
                     desc=f"{title} - Pass {index + 1}/{total // frames_per_pass}", unit=unit)
        else:
            progress((done, total), desc=title, unit=unit)
    return report


def _highlight_png(mask, exclude):
    """A two-bit overlay for local hover and keyboard focus, independent of the source photo."""
    if not mask.any():
        return ""
    import cv2
    height, width = mask.shape
    pixels = mask.astype(np.uint8)
    if max(height, width) > 2048:
        scale = 2048 / max(height, width)
        pixels = cv2.resize(pixels, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_NEAREST)
    radius = max(1, round(max(pixels.shape) / 550))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    # Outside, outer edge, inner edge, interior. Use the same geometry for
    # an exclusion even though its pixels are absent from the combined mask.
    indexed = cv2.dilate(pixels, kernel) + pixels + cv2.erode(pixels, kernel)
    image = Image.fromarray(indexed)
    edge, fill = ((255, 195, 199), (255, 54, 91)) if exclude else ((255, 247, 158), (255, 181, 0))
    image.putpalette([7, 11, 20, 33, 22, 10, *edge, *fill])
    stream = io.BytesIO()
    image.save(stream, format="PNG", bits=2, transparency=bytes(_HIGHLIGHT_ALPHA), compress_level=1)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _preview(draft, limit, negative, *, picker=False):
    if not draft.layers:
        note = "Click an object or add keywords. Each selection builds on the last."
        if picker:
            note = "Click an object or enter keywords. Selected objects stay in color."
        if draft.frame_count > 1:
            note = "Choose a reference frame first. Apply tracks the selection forward and backward."
        return draft.frame, f'<div class="wmm-note">{note}</div>'
    chips = []

    def add_chip(prompt, selected, over_limit):
        minus = prompt.get("exclude", False)
        label = f'Object {prompt["number"]}' if prompt["type"] == "points" else html.escape(prompt["keyword"])
        if "objects" in prompt:
            label += f' {prompt["number"]}'
        name = label
        correction = prompt.get("corrections", {}).get(prompt["mask_id"].partition("-")[2])
        if correction:
            points = len(correction[0]["points"]) - correction[0]["seed_count"]
            label += f' ({points} point{"s" if points > 1 else ""})'
        elif prompt.get("refine"):
            points = len(prompt["points"]) - prompt.get("seed_count", 0)
            label += f' ({points} point{"s" if points > 1 else ""})'
        highlight = _highlight_png(selected, minus)
        if over_limit:
            label += " (over limit)"
        elif not highlight:
            label += " (no match)"
        sign = "−" if minus else "+"
        hit_target = "data-mask-hit" if highlight and not over_limit else ""
        chips.append(
            f'<span class="wmm-entry"><button type="button" class="wmm-chip {"minus" if minus else ""}" '
            f'data-mask-id="{prompt["mask_id"]}" data-name="{name}" data-highlight="{highlight}" {hit_target} '
            f'aria-pressed="{str(prompt["mask_id"] == active).lower()}" title="Select {name}">{sign} {label}</button>'
            f'<button type="button" class="wmm-delete" aria-label="Remove {sign} {label}" title="Remove {name}">×</button></span>'
        )

    active = draft.active_id
    image = draft.paint(_max_objects_limit(limit), negative, on_layer=add_chip, fade_background=picker)
    hint = "Select a name to refine it. Use × to remove it."
    if draft.frame_count > 1:
        hint += " Clear All to change the reference frame."
    return image, (f'<strong>Selection</strong><div class="wmm-list" data-edit="{len(draft.history)}">{"".join(chips)}</div>'
                   f'<div class="wmm-note">{hint}</div>')


class MagicMaskUI:
    @staticmethod
    def hidden_trigger():
        return gr.Button(MAGIC_WAND_LABEL, size="sm", min_width=1, visible=False, elem_classes=["wangp-magic-mask-trigger", "wangp-magic-mask-trigger--hidden"])

    @staticmethod
    def button_updates(image_mode, video_prompt_type):
        return magic_mask_button_updates(image_mode, video_prompt_type)

    @staticmethod
    def patch_image_editor():
        global _ORIGINAL_IMAGE_EDITOR
        if _ORIGINAL_IMAGE_EDITOR is not None:
            return True
        from shared.gradio.wangp_image_editor import WanGPImageEditor

        original = gr.ImageEditor
        if original is WanGPImageEditor:
            _ORIGINAL_IMAGE_EDITOR = original
            return True
        _ORIGINAL_IMAGE_EDITOR = original
        gr.ImageEditor = WanGPImageEditor
        gr.components.ImageEditor = WanGPImageEditor
        return True

    @staticmethod
    def get_css():
        return r"""
@keyframes wangp-mask-anchor-ready { from { --mask-ready: 0; } to { --mask-ready: 1; } }
.wangp-magic-mask-anchor {
    animation: wangp-mask-anchor-ready 1ms;
    position: relative;
    gap: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
}

.wangp-magic-mask-anchor--image-editor {
    position: relative;
}

/* A saved object label map is edited only through the picker. Keep file actions. */
.wangp-object-picker-only :is(.toolbar-wrap, .zoom-number, .separator, [aria-label="Pan"],
    [aria-label="Zoom out"], [aria-label="Zoom in"], .empty .or, .empty .or + div) {
    display:none !important;
}
.wangp-object-picker-only .pixi-target canvas { pointer-events:none !important; }
.wangp-object-picker-only .wmm-pick-image {
    position:absolute;
    inset:0;
    width:100%;
    height:100%;
    z-index:1;
    cursor:pointer;
    background:transparent;
    border:0;
}
.wangp-object-picker-only .wmm-pick-image:focus-visible { outline:2px solid var(--color-accent); outline-offset:-3px; }

.wangp-magic-mask-anchor > .form,
.wangp-magic-mask-anchor > .styler {
    gap: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
}

.wangp-magic-mask-anchor:not(:has(> .block:not(.hide):not(.hidden), > button:not(.hide):not(.hidden), > .gr-group:not(.hide):not(.hidden))) {
    display: none !important;
}

.wangp-magic-mask-trigger,
.wangp-magic-mask-trigger button {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 28px !important;
    min-width: 28px !important;
    max-width: 28px !important;
    height: 28px !important;
    min-height: 28px !important;
    padding: 0 !important;
    border: 1px solid var(--border-color-primary) !important;
    border-radius: var(--radius-xs, 4px) !important;
    background: var(--block-background-fill) !important;
    color: var(--block-label-text-color) !important;
    box-shadow: var(--shadow-drop) !important;
}

.wangp-magic-mask-trigger--overlay {
    position: absolute !important;
    top: 28px;
    right: 8px;
    z-index: 35;
}

.amg-object-picker-trigger,
.wangp-magic-mask-trigger--editor {
    display: none !important;
}

.amg-reference-images .amg-object-picker[data-picked] {
    background: #00796b !important;
    color: white !important;
    border-radius: 3px;
}
.amg-reference-images .amg-object-picker[data-picked]:hover {
    background: #005e53 !important;
}
.amg-reference-images .thumbnail-item[data-picked] { position: relative; }
.amg-reference-images .thumbnail-item[data-picked]::after {
    content: "\2713";
    position: absolute;
    top: 1px;
    right: 1px;
    width: 13px;
    height: 13px;
    border-radius: 50%;
    background: #00796b;
    color: white;
    box-shadow: 0 0 0 1px white;
    font: bold 10px/13px sans-serif;
    text-align: center;
    pointer-events: none;
}

.wangp-magic-mask-toolbar-button {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    flex: 0 0 auto !important;
    margin: var(--spacing-xxs, 2px) !important;
    width: 28px !important;
    min-width: 28px !important;
    max-width: 28px !important;
    height: 28px !important;
    min-height: 28px !important;
    padding: 0 !important;
    border: 1px solid transparent !important;
    border-radius: var(--radius-xs, 4px) !important;
    background: transparent !important;
    color: var(--block-label-text-color) !important;
    box-shadow: none !important;
    font-size: 16px !important;
    line-height: 1 !important;
}

.wangp-magic-mask-toolbar-button:hover {
    cursor: pointer !important;
    background: var(--background-fill-secondary) !important;
    color: var(--color-accent) !important;
    transform: none !important;
}

.wangp-magic-mask-toolbar-button.wangp-magic-mask-unavailable {
    cursor: not-allowed !important;
    opacity: 0.52;
    filter: grayscale(1);
}

.wangp-magic-mask-toolbar-button.wangp-magic-mask-unavailable:hover {
    cursor: not-allowed !important;
    color: var(--body-text-color-subdued) !important;
}

.wangp-magic-mask-toolbar-button[hidden] {
    display: none !important;
}

.wangp-magic-mask-synthetic-toolbar {
    position: absolute !important;
    top: var(--block-label-margin, 8px) !important;
    right: var(--block-label-margin, 8px) !important;
    z-index: var(--layer-3, 1000) !important;
}

.wangp-magic-mask-trigger:hover,
.wangp-magic-mask-trigger button:hover {
    background: var(--background-fill-secondary) !important;
    color: var(--color-accent) !important;
    transform: none;
}

.wangp-magic-mask-trigger svg,
.wangp-magic-mask-toolbar-button svg {
    display: block;
    width: 14px;
    height: 14px;
    flex: none;
    pointer-events: none;
}

.wangp-magic-mask-trigger:hover::after {
    content: "Magic Mask";
    position: absolute;
    top: 40px;
    right: 0;
    width: max-content;
    max-width: 160px;
    padding: 5px 7px;
    border-radius: 4px;
    background: rgba(0, 0, 0, 0.82);
    color: #ffffff;
    font-size: calc(12px * var(--wangp-ui-scale));
    font-weight: 600;
    line-height: 1.2;
    pointer-events: none;
}

.wangp-magic-mask-panel:is(.hide, .hidden) { display:none !important; }
.wangp-magic-mask-panel:not(.hide):not(.hidden) {
    display:flex !important;
    align-items:center;
    justify-content:center;
    position:fixed !important;
    inset:0 !important;
    width:100vw !important;
    height:100dvh !important;
    z-index:2147483000 !important;
    padding:0 !important;
    background:rgb(9 13 22 / 62%);
    overflow:auto;
    overscroll-behavior:contain;
    pointer-events:auto;
}
.wangp-magic-mask-panel, .wangp-magic-mask-panel * { box-sizing:border-box; }
.wangp-magic-mask-panel .wmm-card {
    display:flex;
    flex-direction:column;
    flex:none !important;
    width:min(1140px, 96vw) !important;
    height:min(760px, 94dvh);
    border:1px solid var(--border-color-primary);
    border-radius:14px;
    background:var(--block-background-fill);
    box-shadow:0 20px 70px #0005;
    padding:16px !important;
    gap:14px !important;
    overflow:hidden;
}
.wangp-magic-mask-panel.is-expanded .wmm-card {
    width:100vw !important;
    height:100dvh;
    border-radius:0;
}
.wmm-card .wmm-title, .wmm-card .wmm-actions, .wmm-card .wmm-tools {
    align-items:center;
    flex:0 0 auto;
    flex-wrap:nowrap !important;
    gap:8px;
}
.wmm-card .wmm-title .block, .wmm-card .wmm-summary {
    background:transparent !important;
    padding:0 !important;
    border:0 !important;
    box-shadow:none !important;
}
.wmm-card .wmm-heading { font-size:var(--text-xl); font-weight:650; color:var(--body-text-color); }
.wmm-card .wmm-workspace {
    display:grid !important;
    align-items:stretch !important;
    grid-template-rows:minmax(0, 1fr);
    grid-template-columns:minmax(0, 1fr) min(32%, 315px);
    gap:16px;
    flex:1 1 0;
    min-height:0;
    overflow:hidden;
}
.wmm-card .wmm-stage, .wmm-card .wmm-sidebar {
    min-height:0;
    min-width:0 !important;
    flex-wrap:nowrap !important;
    gap:12px;
}
.wmm-card .wmm-sidebar {
    overflow:auto;
    padding:1px 5px 8px 1px;
    overscroll-behavior:contain;
}
.wmm-card .wmm-sidebar > * { flex-shrink:0 !important; }
.wmm-card :is(.wmm-help-block,.wmm-color-block,.wmm-mode-block) {
    background:transparent !important;
    padding:0 !important;
    min-width:0 !important;
    border:0 !important;
    box-shadow:none !important;
}
.wmm-card .wmm-help-block, .wmm-card .wmm-mode-block { flex:0 0 auto !important; }
.wmm-card .wmm-help-block { container-type:inline-size; }
.wmm-card .wmm-help {
    font-size:var(--text-sm);
    color:var(--body-text-color);
    line-height:calc(1.55 * var(--text-sm));
    height:calc(1.55 * var(--text-sm));
    white-space:nowrap;
    overflow:hidden;
    text-overflow:ellipsis;
    text-align:center;
}
.wmm-card .wmm-help:has(.wmm-new-tip:not([hidden])) { font-size:min(var(--text-sm), 1.98cqi); }
.wmm-card .wmm-modes { display:flex; gap:5px; }
.wmm-card .wmm-modes button, .wmm-card .wmm-colors {
    flex:auto;
    cursor:pointer;
    min-height:32px;
    padding:4px;
    border:1px solid var(--border-color-primary);
    background:var(--background-fill-secondary);
    color:var(--body-text-color);
    border-radius:6px;
    font-size:var(--text-sm);
    white-space:nowrap;
}
.wmm-card .wmm-colors { width:100%; min-height:30px; }
.wmm-card :is(.wmm-modes button, .wmm-colors)[aria-pressed="true"],
.wmm-card .wmm-entry:has(.wmm-chip[aria-pressed="true"]) {
    background:#076f67;
    color:white;
    border-color:#076f67;
}
.wmm-card :is(.wmm-modes button, .wmm-colors):disabled { opacity:.5; cursor:default; }
.wmm-card :is(.wmm-modes button, .wmm-colors, .wmm-chip):not(:disabled):hover {
    box-shadow:inset 0 0 0 1px var(--color-accent);
}
.wmm-card .wmm-tools .wmm-undo, .wmm-card .wmm-tools .wmm-clear {
    display:inline-flex;
    align-items:center;
    justify-content:center;
    flex:0 0 32px !important;
    height:30px;
    min-width:32px !important;
    padding:0 !important;
}
.wmm-card .wmm-summary { min-height:94px; }
.wmm-card .wmm-preview {
    position:relative;
    flex:1 1 0 !important;
    min-height:0 !important;
    height:100% !important;
    padding:0 !important;
    overflow:hidden !important;
    background:#13171e !important;
    border:0 !important;
    border-radius:9px !important;
}
.wmm-card .wmm-preview img {
    width:100%;
    height:100%;
    object-fit:contain;
    cursor:crosshair !important;
    user-select:none;
}
.wmm-card .wmm-preview .wmm-overlay {
    position:absolute;
    inset:0;
    width:100%;
    height:100%;
    pointer-events:none;
    object-fit:contain;
    z-index:3;
}
.wmm-card:has(.wmm-chip:is(:hover, :focus-visible)):not(.wmm-show-colors) .wmm-preview::after {
    content:"";
    position:absolute;
    inset:0;
    z-index:2;
    pointer-events:none;
    background:var(--wmm-highlight, none) center / contain no-repeat;
}
.wmm-card .wmm-summary .html-container { overflow:visible !important; }
.wmm-card .wmm-list { display:flex; flex-wrap:wrap; gap:5px; margin-top:6px; }
.wmm-card .wmm-entry {
    display:inline-flex;
    align-items:stretch;
    max-width:100%;
    min-height:30px;
    border:1px solid var(--border-color-primary);
    border-radius:6px;
    overflow:hidden;
    color:var(--body-text-color);
    background:var(--background-fill-secondary);
}
.wmm-card .wmm-chip, .wmm-card .wmm-delete {
    cursor:pointer;
    margin:0 !important;
    color:inherit;
    background:transparent;
    border:0;
    border-radius:0;
    padding:4px 8px;
    font-size:var(--text-sm);
    overflow-wrap:anywhere;
}
.wmm-card .wmm-delete {
    border-left:1px solid color-mix(in srgb, currentColor 28%, transparent);
    font-size:17px;
    line-height:1;
    min-width:28px;
}
.wmm-card .wmm-entry button:focus-visible { outline:2px solid currentColor; outline-offset:-3px; }
.wmm-card .wmm-delete:hover { background:#bc3047; color:white; }
.wmm-card .wmm-chip.wmm-hit { box-shadow:inset 0 0 0 2px #f1b712; }
.wmm-card.wmm-show-colors .wmm-chip { box-shadow:inset 4px 0 var(--wmm-color); }
.wmm-card .wmm-note { font-size:var(--text-sm); color:var(--body-text-color-subdued); line-height:1.45; }
.wmm-card .wmm-list + .wmm-note { margin-top:6px; }
.wmm-card .wmm-footer {
    --wmm-footer-height:max(56px, calc(64px * var(--wangp-ui-scale, 1)));
    position:relative;
    flex:0 0 var(--wmm-footer-height) !important;
    justify-content:center;
    min-width:0 !important;
}
.wmm-footer .wangp-progress-with-action {
    position:absolute !important;
    inset:0;
    width:100%;
}
.wmm-footer .wangp-progress-with-action .wangp-progress {
    height:var(--wmm-footer-height);
    padding:2px 88px 2px 8px;
    gap:2px;
    grid-template-rows:minmax(0, 1fr) calc(20px * var(--progress-scale)) minmax(0, 1fr);
}
.wmm-footer .wangp-progress-with-action .progress-track { max-width:100%; }
.wmm-footer:has(.wangp-progress-container:not(.hidden) .prose:not(.hide) .wangp-progress) .wmm-actions {
    visibility:hidden;
}
.wmm-card .wmm-actions { justify-content:flex-end; }
.wmm-card .wmm-actions button { flex:0 1 145px !important; }
.wmm-card .wmm-actions .wmm-reset { margin-right:auto; }
.wmm-card:is(.wmm-selecting, :has(.wangp-progress-container:not(.hidden) .prose:not(.hide) .wangp-progress)) {
    cursor:wait !important;
}
.wmm-card:is(.wmm-selecting, :has(.wangp-progress-container:not(.hidden) .prose:not(.hide) .wangp-progress)) :is(.wmm-workspace, .wmm-title) {
    pointer-events:none;
}
@media (max-width:480px) {
    .wmm-card .wmm-new-tip { display:none; }
    .wmm-card .wmm-help:has(.wmm-new-tip:not([hidden])) { font-size:min(var(--text-sm), 2.48cqi); }
}
@media (max-width:760px) {
    .wangp-magic-mask-panel .wmm-card { padding:10px !important; gap:8px !important; }
    .wmm-card .wmm-workspace { grid-template-columns:100%; grid-template-rows:50% minmax(0, 1fr); gap:8px; }
    .wmm-card .wmm-stage { gap:5px; }
    .wmm-card :is(.wmm-modes button,.wmm-colors,.wmm-chip,.wmm-delete) { min-height:36px; }
    .wmm-card .wmm-sidebar { padding-right:2px; gap:7px; }
    .wmm-card .wmm-heading { font-size:var(--text-md); }
}
"""

    @staticmethod
    def get_javascript():
        constants = f"""const WMM_WAND_SVG = {json.dumps(WAND_ICON_SVG)};
const [WMM_OUTER, WMM_INNER, WMM_FILL] = {json.dumps(_HIGHLIGHT_ALPHA[1:])};
"""
        return constants + r"""
window.__wangpMagicMaskNS = window.__wangpMagicMaskNS || {};
const WMM = window.__wangpMagicMaskNS;
WMM.raf = WMM.raf || null;
WMM.interval = WMM.interval || null;
if (WMM.interval) {
    window.clearInterval(WMM.interval);
    WMM.interval = null;
}

WMM.isVisible = function (element) {
    if (!element) return false;
    const rect = element.getBoundingClientRect();
    const style = getComputedStyle(element);
    return rect.width > 2 && rect.height > 2 && style.display !== 'none' && style.visibility !== 'hidden';
};

// Match the displayed files, not their positions. Gradio reuses the same
// preview and thumbnail nodes when navigating or reordering references.
WMM.refreshObjectPicker = function (gallery, keys) {
    if (!gallery) return;
    if (keys) gallery.wangpPickedKeys = new Set(keys);
    const picked = gallery.wangpPickedKeys;
    if (!picked) return;
    const matches = image => picked.has(image?.src.split('?')[0].split('/').pop());
    const action = gallery.querySelector('.amg-object-picker');
    if (action) {
        const active = matches(gallery.querySelector('.preview [data-testid="detailed-image"]'));
        action.toggleAttribute('data-picked', active);
        action.title = active ? 'Magic Object Picker (selection applied)' : 'Magic Object Picker';
        action.setAttribute('aria-label', action.title);
    }
    for (const thumb of gallery.querySelectorAll('.thumbnail-item')) {
        thumb.toggleAttribute('data-picked', matches(thumb.querySelector('img')));
    }
};

// Reuse the native image toolbar's theme, sizing and hit targets.
function imageAction(toolbar, name, label, drawing) {
    const template = toolbar.querySelector('button:not(.wangp-add-image, .amg-object-picker, .wangp-magic-mask-toolbar-button)');
    if (!template) return;
    const action = document.createElement('button');
    action.type = 'button';
    action.className = template.className;
    action.style.cssText = template.style.cssText;
    action.classList.add(name);
    action.title = label;
    action.setAttribute('aria-label', label);
    const icon = document.createElement('div');
    icon.className = template.querySelector('div')?.className || '';
    icon.innerHTML = drawing;
    action.append(icon);
    toolbar.prepend(action);
    return action;
}

WMM.mountGalleryAction = function (toolbar, kind) {
    if (!toolbar || toolbar.querySelector('.wangp-add-image')) return;
    const tab = toolbar.closest('#edit-tab-content') ? 'edit' : 'generate';
    const action = imageAction(toolbar, 'wangp-add-image', 'Add to Image Gallery',
        '<svg width="100%" height="100%" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v9M3 17l6-6 5 5M15 19h8m-4-4v8"/><circle cx="15" cy="8" r="1.5"/></svg>');
    if (!action) return;
    action.addEventListener('click', event => {
        event.preventDefault();
        event.stopPropagation();
        const request = document.querySelector(`#wangp-gallery-add-${tab}-${kind} textarea`);
        const view = document.querySelector('#wangp-gallery-view textarea');
        if (!request || !view?.value) return;
        const payload = {workspace: JSON.parse(view.value).workspace, id: Date.now()};
        if (kind === 'reference') {
            const thumbnails = [...toolbar.closest('.amg-image-gallery').querySelectorAll('.thumbnail-small')];
            payload.index = thumbnails.length === 1 ? 0 : thumbnails.findIndex(item => item.classList.contains('selected'));
        }
        request.value = JSON.stringify(payload);
        request.dispatchEvent(new Event('input', {bubbles:true}));
    });
};

WMM.mountControlImage = function (image) {
    const control = image.closest('.wangp-control-image');
    if (control) WMM.mountGalleryAction(control.querySelector('.icon-button-wrapper'), 'control');
};
document.querySelectorAll('.wangp-control-image .image-frame img').forEach(WMM.mountControlImage);

WMM.mountObjectPicker = function (toolbar) {
    const gallery = toolbar.closest('.amg-reference-images');
    if (!gallery || !toolbar.closest('.amg-image-gallery') || toolbar.querySelector('.amg-object-picker')) return;
    WMM.mountGalleryAction(toolbar, 'reference');
    const action = imageAction(toolbar, 'amg-object-picker', 'Magic Object Picker', WMM_WAND_SVG);
    if (!action) return;
    action.addEventListener('click', async event => {
        event.preventDefault();
        event.stopPropagation();
        if (document.fullscreenElement?.contains(toolbar)) await document.exitFullscreen();
        gallery.querySelector('button.amg-object-picker-trigger, .amg-object-picker-trigger button')?.click();
    });
    WMM.refreshObjectPicker(gallery);
    // Gradio can mount a restored first image without firing Gallery.change.
    gallery.querySelector('button.amg-reference-ready, .amg-reference-ready button')?.click();
};
// A restored reference may already have mounted before the page scripts ran.
document.querySelectorAll('.amg-reference-images .preview > .icon-button-wrapper').forEach(WMM.mountObjectPicker);

WMM.findImageEditorToolbar = function (editor) {
    const synthetic = editor.querySelector('.wangp-magic-mask-synthetic-toolbar');
    const topControls = editor.querySelector('.icon-button-wrapper.top-panel:not(.wangp-magic-mask-synthetic-toolbar), .icon-button-wrapper:not(.wangp-magic-mask-synthetic-toolbar)');
    if (topControls) {
        if (synthetic) synthetic.remove();
        return topControls;
    }

    const imageToolbars = Array.from(editor.querySelectorAll('.toolbar-wrap'));
    const primaryToolbar = imageToolbars.find((toolbar) => !toolbar.closest('.toolbar-wrap-wrap')) || imageToolbars[0];
    if (primaryToolbar) {
        if (synthetic) synthetic.remove();
        return primaryToolbar;
    }

    const explicit = editor.querySelector('[role="toolbar"], [class*="toolbar"], [class*="Toolbar"], [class*="tools"], [class*="Tools"]');
    if (explicit && !explicit.classList.contains('wangp-magic-mask-synthetic-toolbar')) {
        if (synthetic) synthetic.remove();
        return explicit;
    }

    const editorRect = editor.getBoundingClientRect();
    let best = null;
    let bestScore = -Infinity;
    const candidates = new Map();
    editor.querySelectorAll('button').forEach((button) => {
        if (synthetic?.contains(button)) return;
        let node = button.parentElement;
        for (let depth = 0; node && node !== editor && depth < 5; depth += 1, node = node.parentElement) {
            candidates.set(node, node.querySelectorAll('button').length);
        }
    });
    candidates.forEach((buttonCount, node) => {
        const rect = node.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0 || rect.top > editorRect.top + 100) return;
        const topDistance = Math.abs(rect.top - editorRect.top);
        const rightBias = rect.left > editorRect.left + editorRect.width * 0.45 ? 16 : 0;
        const heightPenalty = Math.max(0, rect.height - 52) * 2;
        const score = buttonCount * 24 + rightBias - topDistance - heightPenalty;
        if (score > bestScore) {
            best = node;
            bestScore = score;
        }
    });
    if (best) {
        if (synthetic) synthetic.remove();
        return best;
    }

    let fallback = synthetic;
    if (!fallback) {
        fallback = document.createElement('div');
        fallback.className = 'icon-button-wrapper top-panel wangp-magic-mask-synthetic-toolbar';
        fallback.setAttribute('role', 'toolbar');
        fallback.setAttribute('aria-label', 'ImageEditor tools');
        if (getComputedStyle(editor).position === 'static') editor.style.position = 'relative';
        editor.appendChild(fallback);
    }
    return fallback;
};

WMM.visibleImageEditors = function () {
    return Array.from(document.querySelectorAll('#img_editor, [data-testid="image-editor"], .imageeditor, .image-editor'))
        .map((candidate) => candidate.closest('.block') || candidate.closest('[id^="component-"]') || candidate)
        .filter((editor, index, editors) => WMM.isVisible(editor) && editors.indexOf(editor) === index);
};

WMM.focusImageEditor = function (editor, clickBrush) {
    if (!editor || !WMM.isVisible(editor) || editor.classList.contains('wangp-object-picker-only')) return false;
    const focusTarget = editor.querySelector('.pixi-target canvas, canvas, .pixi-target, [data-testid="image"]') || editor;
    if (!focusTarget.hasAttribute('tabindex')) focusTarget.setAttribute('tabindex', '-1');
    try {
        focusTarget.focus({ preventScroll: true });
    } catch (_) {
        focusTarget.focus();
    }
    if (clickBrush) {
        const brushButton = editor.querySelector('button[aria-label="Brush"]') || document.querySelector('button[aria-label="Brush"]');
        if (brushButton && !brushButton.disabled) brushButton.click();
    }
    return true;
};

WMM.focusVisibleImageEditor = function (clickBrush) {
    const editor = WMM.visibleImageEditors()[0];
    return WMM.focusImageEditor(editor, clickBrush);
};

WMM.refocusImageEditorAfterMagicMask = function () {
    const openPanel = Array.from(document.querySelectorAll('.wangp-magic-mask-panel:not(.hide)')).some((panel) => WMM.isVisible(panel));
    if (openPanel) return;
    setTimeout(() => WMM.focusVisibleImageEditor(true), 150);
    setTimeout(() => WMM.focusVisibleImageEditor(true), 700);
};

WMM.installImageEditorFocusPatch = function () {
    if (WMM.imageEditorFocusPatchInstalled) return;
    WMM.imageEditorFocusPatchInstalled = true;
    document.addEventListener('pointerdown', (event) => {
        const editor = event.target?.closest?.('#img_editor, [data-testid="image-editor"], .imageeditor, .image-editor')?.closest?.('.block') || event.target?.closest?.('#img_editor, [data-testid="image-editor"], .imageeditor, .image-editor');
        if (!editor || !WMM.isVisible(editor)) return;
        if (event.target?.closest?.('button, input, textarea, select, [role="button"]')) return;
        WMM.focusImageEditor(editor, false);
    }, true);
};

WMM.activePanel = function () {
    return Array.from(document.querySelectorAll('.wangp-magic-mask-panel')).find(WMM.isVisible);
};
WMM.highlight = function (event) {
    const chip = event.target.closest?.('.wmm-chip');
    if (!chip || chip.contains(event.relatedTarget)) return;
    const panel = event.currentTarget;
    const entering = event.type === 'mouseover' || event.type === 'focusin';
    const active = entering ? chip : panel.querySelector(event.type === 'mouseout' ? '.wmm-chip:focus-visible' : '.wmm-chip:hover');
    const png = active?.dataset.highlight;
    if (png) panel.style.setProperty('--wmm-highlight', 'url("data:image/png;base64,' + png + '")');
    else panel.style.removeProperty('--wmm-highlight');
};
// Reuse the hover PNGs for hit testing and the optional color view. Two
// bits per pixel preserve the inside, outside and both sides of each edge.
const maskHits = new WeakMap();
async function decodeMask(chip) {
    const overlay = new Image();
    overlay.src = 'data:image/png;base64,' + chip.dataset.highlight;
    await overlay.decode();
    if (!chip.isConnected) return null;
    const canvas = document.createElement('canvas');
    const w = canvas.width = overlay.naturalWidth;
    const h = canvas.height = overlay.naturalHeight;
    const ctx = canvas.getContext('2d', {willReadFrequently:true});
    ctx.drawImage(overlay, 0, 0);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const bits = new Uint8Array(Math.ceil(w * h / 4));
    for (let i = 0; i < w * h; i++) {
        const alpha = rgba[4 * i + 3];
        const code = alpha === WMM_INNER ? 3 : alpha === WMM_FILL ? 2 : alpha === WMM_OUTER ? 1 : 0;
        bits[i >> 2] |= code << (2 * (i & 3));
    }
    return {bits, w, h};
}
function maskMap(chip) {
    if (!maskHits.has(chip)) maskHits.set(chip, decodeMask(chip));
    return maskHits.get(chip);
}
function maskContains(map, x, y) {
    if (!map) return false;
    const i = Math.floor(y * map.h) * map.w + Math.floor(x * map.w);
    return !!(map.bits[i >> 2] & (2 << (2 * (i & 3))));
}
function maskColor(index) {
    // Step around the hue wheel by the golden angle, starting at cyan.
    const hue = ((0.5 + index * 0.618034) % 1) * 6;
    return [0,4,2].map(offset => Math.round(35 + 215 * Math.max(0, Math.min(1, Math.abs((hue + offset) % 6 - 3) - 1))));
}
async function drawObjectColors(list) {
    if (list.wmmOverlay) return list.wmmOverlay;
    const chips = [...list.querySelectorAll('.wmm-chip')];
    const maps = await Promise.all(chips.map(chip => chip.dataset.highlight ? maskMap(chip) : null));
    const first = maps.find(Boolean);
    if (!first || !list.isConnected) return;
    if (list.wmmOverlay) return list.wmmOverlay;
    const canvas = document.createElement('canvas');
    canvas.className = 'wmm-overlay';
    canvas.setAttribute('aria-hidden', 'true');
    const w = canvas.width = first.w, h = canvas.height = first.h;
    const ctx = canvas.getContext('2d');
    const pixels = ctx.createImageData(w, h);
    const data = pixels.data;
    maps.forEach((map, index) => {
        if (!map) return;
        const color = maskColor(index);
        chips[index].style.setProperty('--wmm-color', 'rgb(' + color.join(',') + ')');
        for (let i = 0; i < w * h; ++i) {
            const code = (map.bits[i >> 2] >> (2 * (i & 3))) & 3;
            const j = i * 4;
            // Keep each boundary visible even inside another selection.
            if (!code || (code !== 3 && data[j + 3] > 120)) continue;
            data[j] = code === 1 ? 12 : color[0];
            data[j+1] = code === 1 ? 16 : color[1];
            data[j+2] = code === 1 ? 24 : color[2];
            data[j+3] = code === 3 ? 255 : code === 1 ? 205 : 115;
        }
    });
    ctx.putImageData(pixels, 0, 0);
    list.wmmOverlay = canvas;
    return canvas;
}

function installPreviewHover(panel) {
    const preview = panel.querySelector('.wmm-preview');
    if (preview.dataset.hoverReady) return;
    preview.dataset.hoverReady = '1';
    const card = panel.querySelector('.wmm-card');
    const help = panel.querySelector('.wmm-message');
    const newTip = panel.querySelector('.wmm-new-tip');
    const buttons = [...panel.querySelectorAll('.wmm-modes button')];
    const colors = panel.querySelector('.wmm-colors');
    const current = () => panel.querySelector('.wmm-chip[aria-pressed="true"]');
    const busy = () => card.classList.contains('wmm-selecting') ||
        panel.querySelector('.wangp-progress-container:not(.hidden) .prose:not(.hide) .wangp-progress');
    let mode = 'new', shift = false, pinned = false, selected, revision;
    function select(chip) {
        current()?.setAttribute('aria-pressed', 'false');
        chip?.setAttribute('aria-pressed', 'true');
        selected = chip?.dataset.maskId;
        if (!chip) mode = 'new';
        guide();
    }
    function guide() {
        const name = current()?.dataset.name;
        const touch = window.matchMedia('(pointer:coarse)').matches;
        for (const button of buttons) {
            button.setAttribute('aria-pressed', String(mode === button.dataset.mode));
            button.disabled = !name && button.dataset.mode !== 'new';
        }
        colors.disabled = !name;
        const verb = touch ? 'Tap' : 'Click';
        newTip.hidden = !name || touch || mode !== 'new' || pinned || shift;
        let message;
        if (!name) message = verb + ' an object or enter keywords.';
        else if (pinned) message = 'Press Show all Objects again to hide outlines.';
        else if (shift) message = 'Release Shift to hide outlines.';
        else if (mode !== 'new') message = verb + (mode === 'add' ? ' to add to ' : ' to exclude from ') + name + '.';
        else if (touch) message = 'Tap for a new object · Add or Exclude to refine';
        else message = 'Ctrl+click = add area· Ctrl+right-click = exclude area· Shift = show all objects';
        if (help.textContent !== message) help.textContent = message;
    }
    async function showColors() {
        const list = panel.querySelector('.wmm-list');
        const show = !!list && (shift || pinned);
        colors.setAttribute('aria-pressed', String(show));
        card.classList.toggle('wmm-show-colors', show);
        guide();
        const old = preview.querySelector('.wmm-overlay');
        if (old && (!show || old !== list.wmmOverlay)) old.remove();
        if (!show) return;
        const canvas = await drawObjectColors(list);
        if (canvas && list.isConnected && (shift || pinned) && !canvas.isConnected) preview.append(canvas);
    }
    panel.setMaskShift = value => {
        if (shift === value) return;
        shift = value;
        showColors();
    };
    panel.resetMaskControls = () => {
        selected = revision = undefined;
        mode = 'new';
        shift = pinned = false;
        panel.refreshMaskHover();
    };
    colors.addEventListener('click', () => { pinned = !pinned; showColors(); });
    for (const button of buttons) button.addEventListener('click', () => {mode = button.dataset.mode; guide();});
    panel.addEventListener('click', event => {
        const chip = event.target.closest('.wmm-chip');
        if (chip) {
            select(chip);
            return;
        }
        const remove = event.target.closest('.wmm-delete');
        if (!remove || busy()) return;
        const target = remove.previousElementSibling;
        panel.keepMaskSelection = target !== current();
        if (target === current()) selected = undefined;
        const input = panel.querySelector('.wmm-remove textarea, .wmm-remove input');
        panel.style.removeProperty('--wmm-highlight');
        input.value = [input.value, target.dataset.maskId].filter(Boolean).join(',');
        input.dispatchEvent(new Event('input', {bubbles:true}));
    });
    let pointer, frame;
    function schedule() {
        if (pointer && !frame) frame = requestAnimationFrame(update);
    }
    function position(event) {
        const img = preview.querySelector('img');
        if (!img?.naturalWidth) return null;
        // The image element fills the stage, but object-fit:contain can
        // leave unused space on either axis. Normalize only the photo.
        const box = img.getBoundingClientRect();
        const scale = Math.min(box.width / img.naturalWidth, box.height / img.naturalHeight);
        const x = .5 + (event.clientX - box.left - box.width / 2) / (img.naturalWidth * scale);
        const y = .5 + (event.clientY - box.top - box.height / 2) / (img.naturalHeight * scale);
        return x >= 0 && x < 1 && y >= 0 && y < 1 ? {x, y} : null;
    }
    const candidates = () => [...panel.querySelectorAll('.wmm-chip[data-mask-hit]')];
    async function hitTarget(chips, pos) {
        if (!pos) return;
        // The last matching layer wins, including an exclusion over an addition.
        const maps = await Promise.all(chips.map(maskMap));
        return chips.findLast((_, i) => maskContains(maps[i], pos.x, pos.y));
    }
    async function update() {
        frame = null;
        if (!pointer) return;
        const here = pointer;
        const chips = candidates();
        const target = await hitTarget(chips, position(here));
        if (here !== pointer) return;
        for (const chip of chips) chip.classList.toggle('wmm-hit', chip === target);
    }
    panel.refreshMaskHover = () => {
        const list = panel.querySelector('.wmm-list');
        const edit = list?.dataset.edit;
        const previous = list && [...list.querySelectorAll('.wmm-chip')].find(chip => chip.dataset.maskId === selected);
        // Keep a manual choice through option changes. New or undone edits
        // supply their own active entry, including refinements of earlier rows.
        if (!previous || (Number(edit) > Number(revision) && current() !== previous && !panel.keepMaskSelection)) mode = 'new';
        const keep = Number(edit) <= Number(revision) || panel.keepMaskSelection;
        panel.keepMaskSelection = false;
        revision = edit;
        select(keep && previous ? previous : current());
        if (!list) pinned = false;
        showColors();
        schedule();
    };
    function sendPoint(event) {
        const right = event.type === 'contextmenu';
        event.preventDefault();
        event.stopPropagation();
        if (busy() || (right && (!event.ctrlKey || event.pointerType === 'touch'))) return;
        const pos = position(event);
        if (!pos) return;
        const action = event.ctrlKey ? (right ? 'exclude' : 'add') : mode;
        if (action !== 'new' && !current()) {
            newTip.hidden = true;
            help.textContent = 'Click without Ctrl to start an object.';
            return;
        }
        const input = panel.querySelector('.wmm-point textarea, .wmm-point input');
        input.value = JSON.stringify({...pos, mode:action, target:current()?.dataset.maskId || '', id:Date.now()});
        card.classList.add('wmm-selecting');
        input.dispatchEvent(new Event('input', {bubbles:true}));
    }
    preview.addEventListener('click', sendPoint);
    preview.addEventListener('contextmenu', sendPoint);
    function clear() {
        pointer = null;
        for (const chip of panel.querySelectorAll('.wmm-hit')) chip.classList.remove('wmm-hit');
    }
    function point(event) {
        if (event.pointerType === 'touch') return;
        pointer = {clientX:event.clientX, clientY:event.clientY};
        schedule();
    }
    preview.addEventListener('pointerenter', point);
    preview.addEventListener('pointermove', point);
    preview.addEventListener('pointerleave', clear);
    preview.addEventListener('pointercancel', clear);
}
document.addEventListener('keydown', event => {
    if (event.key === 'Shift' && !event.repeat) WMM.activePanel()?.setMaskShift?.(true);
});
document.addEventListener('keyup', event => {
    if (event.key === 'Shift') WMM.activePanel()?.setMaskShift?.(false);
});
window.addEventListener('blur', () => WMM.activePanel()?.setMaskShift?.(false));
WMM.open = function () {
    const panel = WMM.activePanel();
    if (!panel) return;
    panel.querySelector('.wmm-card').classList.remove('wmm-selecting');
    installPreviewHover(panel);
    panel.resetMaskControls();
    panel.style.removeProperty('--wmm-highlight');
    for (const type of ['mouseover', 'mouseout', 'focusin', 'focusout']) panel.addEventListener(type, WMM.highlight);
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-modal', 'true');
    const title = panel.querySelector('.wmm-heading')?.textContent || 'Magic Mask';
    panel.setAttribute('aria-label', title);
    panel.querySelector('.wmm-close').setAttribute('aria-label', 'Close ' + title);
    for (const [selector, label, path] of [
        ['.wmm-undo', 'Undo', 'M9 4 3 10l6 6M3 10h11a6 6 0 0 1 0 12h-2'],
        ['.wmm-clear', 'Clear All', 'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7']
    ]) {
        const button = panel.querySelector(selector);
        button.title = label;
        button.setAttribute('aria-label', label);
        button.innerHTML = `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
            stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`;
    }
    panel.tabIndex = -1;
    panel.focus({preventScroll:true});
    WMM.expand(false);
};
WMM.expand = function (expanded) {
    const panel = WMM.activePanel();
    if (!panel) return;
    panel.classList.toggle('is-expanded', expanded);
    const button = panel.querySelector('.wmm-expand');
    button.setAttribute('aria-pressed', String(expanded));
    button.textContent = expanded ? 'Restore' : 'Full Screen';
};
document.addEventListener('keydown', (event) => {
    if (!['Escape', 'Tab'].includes(event.key) || event.defaultPrevented) return;
    const panel = WMM.activePanel();
    if (!panel || panel.querySelector('[aria-expanded="true"]')) return;
    if (event.key === 'Tab') {
        const controls = Array.from(panel.querySelectorAll('button, input, textarea, select, [tabindex]'))
            .filter(el => el.tabIndex >= 0 && !el.disabled && WMM.isVisible(el));
        if (!controls.length) return;
        const first = controls[0], last = controls[controls.length - 1];
        if (!panel.contains(event.target) || event.target === panel || event.target === (event.shiftKey ? first : last)) {
            (event.shiftKey ? last : first).focus();
            event.preventDefault();
        }
        return;
    }
    if (panel.classList.contains('is-expanded')) WMM.expand(false);
    else if (!panel.querySelector('.wangp-progress-container:not(.hidden) .prose:not(.hide) .wangp-progress')) panel.querySelector('.wmm-close').click();
    event.preventDefault();
});

WMM.findImageEditorForTrigger = function (trigger) {
    const roots = [
        trigger.closest('.wangp-magic-mask-anchor--image-editor'),
        trigger.parentElement,
        trigger.closest('.column'),
        trigger.closest('[id^="component-"]')?.parentElement,
    ].filter(Boolean);
    for (const root of roots) {
        const editor = Array.from(root.querySelectorAll('#img_editor, [data-testid="image-editor"], .imageeditor, .image-editor'))
            .find((candidate) => {
                const block = candidate.closest('.block') || candidate.closest('[id^="component-"]') || candidate;
                return WMM.isVisible(block);
            });
        if (editor) return editor.closest('.block') || editor.closest('[id^="component-"]') || editor;
    }
    const previousEditors = Array.from(document.querySelectorAll('#img_editor, [data-testid="image-editor"], .imageeditor, .image-editor'))
        .map((candidate) => candidate.closest('.block') || candidate.closest('[id^="component-"]') || candidate)
        .filter((editor) => WMM.isVisible(editor) && editor.compareDocumentPosition(trigger) & Node.DOCUMENT_POSITION_FOLLOWING);
    return previousEditors.pop() || null;
};

const maskAnchors = new Set(), pendingMaskAnchors = new Set();
function updateMaskAnchor(anchor) {
    const trigger = anchor.querySelector('.wangp-magic-mask-trigger');
    if (!trigger) return;
    if (trigger.classList.contains('wangp-magic-mask-trigger--overlay')) {
        const button = trigger.matches('button') ? trigger : trigger.querySelector('button');
        if (button && !button.querySelector('svg')) {
            button.innerHTML = WMM_WAND_SVG;
            button.setAttribute('aria-label', 'Magic Mask');
            button.title = 'Magic Mask';
        }
        return;
    }
    if (!trigger.classList.contains('wangp-magic-mask-trigger--editor')) return;
    if (trigger.closest('.hidden, .hide, [hidden]') || !WMM.isVisible(anchor)) {
        const button = anchor.querySelector('.wangp-magic-mask-toolbar-button');
        if (button) button.hidden = true;
        return;
    }
    const editor = WMM.findImageEditorForTrigger(trigger);
    if (!editor) return;
    const toolbar = WMM.findImageEditorToolbar(editor);
    if (!toolbar) return;
    anchor.querySelectorAll('.wangp-magic-mask-toolbar-button').forEach((button) => {
        if (button.parentElement !== toolbar) button.remove();
    });
    let toolbarButton = toolbar.querySelector('.wangp-magic-mask-toolbar-button');
    if (!toolbarButton) {
        toolbarButton = document.createElement('button');
        toolbarButton.type = 'button';
        toolbarButton.className = 'wangp-magic-mask-toolbar-button';
        toolbarButton.setAttribute('aria-label', 'Magic Mask');
        toolbarButton.setAttribute('title', 'Magic Mask');
        toolbarButton.innerHTML = WMM_WAND_SVG;
    }
    toolbar.classList.add('wangp-magic-mask-toolbar');
    toolbarButton.hidden = false;
    toolbarButton.disabled = trigger.disabled;
    const pick = editor.classList.contains('wangp-object-picker-only');
    const label = pick ? 'Magic Object Picker' : 'Magic Mask';
    const needsImage = !!editor.querySelector('.image-container .empty, .wangp-empty-image-editor');
    toolbarButton.setAttribute('aria-label', label);
    const target = editor.querySelector('.pixi-target');
    let open = target?.querySelector('.wmm-pick-image');
    if (!pick || needsImage) {
        open?.remove();
    } else if (target && !open) {
        open = document.createElement('button');
        open.type = 'button';
        open.className = 'wmm-pick-image';
        open.setAttribute('aria-label', 'Select objects in control image');
        open.title = 'Open Magic Object Picker';
        open.onclick = event => {
            event.preventDefault();
            event.stopPropagation();
            trigger.click();
        };
        target.appendChild(open);
    }
    if (needsImage) toolbar.querySelector('.wangp-add-image')?.remove();
    else WMM.mountGalleryAction(toolbar, 'editor');
    if (toolbar.firstElementChild !== toolbarButton) toolbar.prepend(toolbarButton);
    toolbarButton.classList.toggle('wangp-magic-mask-unavailable', needsImage);
    toolbarButton.title = needsImage ? label + ' needs a control image' : label;
    toolbarButton.onclick = (event) => {
        event.preventDefault();
        event.stopPropagation();
        if (needsImage) return;
        trigger.click();
    };
}

function scheduleMaskAnchor(anchor) {
    pendingMaskAnchors.add(anchor);
    if (WMM.raf) return;
    WMM.raf = requestAnimationFrame(() => {
        WMM.raf = null;
        for (const anchor of pendingMaskAnchors) {
            if (anchor.isConnected) updateMaskAnchor(anchor);
        }
        pendingMaskAnchors.clear();
    });
}

const maskObserver = new MutationObserver(records => {
    for (const record of records) {
        const target = record.target;
        const anchor = target.closest('.wangp-magic-mask-anchor');
        if (!anchor || pendingMaskAnchors.has(anchor) || target.closest('.wangp-magic-mask-panel')) continue;
        if (record.type === 'attributes') {
            if (!target.matches('.wangp-magic-mask-trigger, #img_editor, .image-container')) continue;
        } else {
            // Installing the wand must not schedule its own installation again.
            if (!record.removedNodes.length && [...record.addedNodes].every(node =>
                node.matches?.('.wangp-magic-mask-toolbar-button, .wangp-magic-mask-synthetic-toolbar, .wangp-add-image, .wmm-pick-image') ||
                (node.matches?.('svg') && target.closest('.wangp-magic-mask-trigger--overlay')))) continue;
            const trigger = anchor.querySelector('.wangp-magic-mask-trigger');
            if (trigger?.closest('.hidden, .hide, [hidden]')) continue;
            if (trigger?.classList.contains('wangp-magic-mask-trigger--overlay') && trigger.querySelector('svg')) continue;
        }
        scheduleMaskAnchor(anchor);
    }
});
WMM.refreshAnchors = function () {
    const anchors = document.getElementsByClassName('wangp-magic-mask-anchor');
    if (anchors.length === maskAnchors.size && [...anchors].every(anchor => maskAnchors.has(anchor))) return;
    maskObserver.disconnect();
    const previous = new Set(maskAnchors);
    maskAnchors.clear();
    for (const anchor of anchors) {
        maskAnchors.add(anchor);
        maskObserver.observe(anchor, {childList: true, subtree: true, attributes: true, attributeFilter: ['class', 'hidden', 'disabled']});
        if (!previous.has(anchor)) scheduleMaskAnchor(anchor);
    }
};
document.addEventListener('animationstart', event => {
    if (event.animationName !== 'wangp-mask-anchor-ready') return;
    if (!maskAnchors.has(event.target)) WMM.refreshAnchors();
    scheduleMaskAnchor(event.target);
});
window.addEventListener('resize', () => maskAnchors.forEach(scheduleMaskAnchor));
WMM.installImageEditorFocusPatch();
WMM.refreshAnchors();
"""

    @staticmethod
    def focus_image_editor_javascript():
        return "() => { window.__wangpMagicMaskNS?.refocusImageEditorAfterMagicMask?.(); }"

    def render(self, visible=False, trigger_mode="overlay", *, reference_gallery=None):
        self.reference_gallery = reference_gallery
        self.trigger_mode = trigger_mode
        picker = reference_gallery is not None
        if picker:
            self.picked_keys = gr.JSON(visible=False)
            self.trigger = gr.Button(MAGIC_WAND_LABEL, size="sm", min_width=1, elem_id=f"amg-picker-{self.picked_keys._id}",
                                     elem_classes=["amg-object-picker-trigger"])
            self.reference_ready = gr.Button("", visible=False, elem_classes=["amg-reference-ready"])
            self.original = gr.State(None)
        else:
            self.trigger = gr.Button(MAGIC_WAND_LABEL, size="sm", min_width=1, visible=visible, elem_classes=["wangp-magic-mask-trigger", f"wangp-magic-mask-trigger--{trigger_mode}"])
        # Form refreshes rebuild the trigger update outside Blocks. Only the
        # original form owns the popup and the progress component's Stop event.
        context = gr.context.get_blocks_context()
        if context is None:
            return self
        self.draft = gr.State(None)
        with gr.Column(visible=False, elem_classes=["wangp-magic-mask-panel"]) as self.panel:
            with gr.Column(elem_classes=["wmm-card"]):
                with gr.Row(elem_classes=["wmm-title"]):
                    self.title = gr.HTML("", padding=False)
                    self.expand = gr.Button("Full Screen", size="sm", scale=0, min_width=94, elem_classes=["wmm-expand"])
                    self.close_btn = gr.Button("✕", size="sm", scale=0, min_width=34, elem_classes=["wmm-close"])
                with gr.Row(elem_classes=["wmm-workspace"], equal_height=False):
                    with gr.Column(elem_classes=["wmm-stage"], min_width=1):
                        self.preview = gr.Image(show_label=False, interactive=False, show_download_button=False, show_fullscreen_button=False,
                                                height="100%", container=False, elem_classes=["wmm-preview"])
                        gr.HTML('<div class="wmm-help" role="status" aria-live="polite">'
                                '<span class="wmm-new-tip" hidden>Click = new object· </span><span class="wmm-message"></span></div>',
                                padding=False, elem_classes=["wmm-help-block"])
                        self.frame = gr.Slider(1, 2, value=1, step=1, label="Reference Frame", show_reset_button=False, visible=False)
                    with gr.Column(elem_classes=["wmm-sidebar"], min_width=1):
                        self.keywords = gr.Textbox(label="Keywords", placeholder="person, blue car, sky", lines=1, max_lines=3)
                        self.add = gr.Button("Select by Keyword" if picker else "Add Keyword Masks", size="sm")
                        gr.HTML('<div class="wmm-modes" role="group" aria-label="Click or tap mode">'
                                '<button type="button" data-mode="new" aria-pressed="true">New Object</button>'
                                '<button type="button" data-mode="add" aria-pressed="false">Add</button>'
                                '<button type="button" data-mode="exclude" aria-pressed="false">Exclude</button></div>',
                                padding=False, elem_classes=["wmm-mode-block"])
                        with gr.Row(elem_classes=["wmm-tools"]):
                            gr.HTML('<button type="button" class="wmm-colors" aria-pressed="false" title="Show all object boundaries (Shift)">Show all Objects</button>',
                                    padding=False, elem_classes=["wmm-color-block"])
                            self.undo = gr.Button("", size="sm", min_width=1, elem_classes=["wmm-undo"])
                            self.clear = gr.Button("", size="sm", min_width=1, elem_classes=["wmm-clear"])
                        self.summary = gr.HTML("", padding=False, elem_classes=["wmm-summary"])
                        self.remove_id = gr.Textbox(visible=False, elem_classes=["wmm-remove"])
                        self.point = gr.Textbox(visible=False, elem_classes=["wmm-point"])
                        self.negative_mask = gr.Checkbox(label="Negative Mask", value=False, visible=not picker)
                        with gr.Row(elem_classes=["wmm-tools"]):
                            self.max_objects = gr.Dropdown(choices=_max_object_choices(), value="all", label="Max Objects", min_width=1)
                            self.max_time = gr.Textbox(label="Max Time (s)", placeholder="All", lines=1, min_width=1)
                with gr.Column(elem_classes=["wmm-footer"], min_width=1):
                    self.progress = WangpProgress.component(stop=True)
                    with gr.Row(elem_classes=["wmm-actions"]):
                        self.reset = gr.Button("Restore Original" if picker else "Reset", min_width=1, elem_classes=["wmm-reset"])
                        self.cancel_btn = gr.Button("Cancel", min_width=1)
                        self.apply = gr.Button("Apply Selection" if picker else "Apply Mask", variant="primary", min_width=1)
        return self

    def mount(self, *, state, image_mode, video_guide, image_mask_guide, image_guide, image_mask, video_mask,
              download_assets, acquire_gpu, release_gpu, get_model_settings, get_model_def=None, model_def=None,
              get_model_type=None, load_image=None, color_inputs=(), resolve_color=None, background_removal=None):
        picker = self.reference_gallery
        if picker is not None:
            from shared.gradio import object_picker

        def preview(draft, limit, negative):
            return _preview(draft, limit, negative, picker=picker is not None or draft.object_picker)

        def current_model(state_value):
            return get_model_def(state_value) if get_model_def else model_def

        if picker is not None:
            def reference_changed(state_value, metadata):
                items = metadata[0]["items"]
                if items:
                    sam3_masks.start_preview_warmup(state_value)
                return object_picker.picked_keys(state_value, get_model_type(state_value), items)

            metadata_events.bind([picker.gallery.change, self.reference_ready.click], [(picker.gallery, "gallery")],
                                 reference_changed, state, self.picked_keys)
            self.picked_keys.change(fn=None, inputs=self.picked_keys, queue=False, show_progress="hidden", js=f"""keys => {{
                const gallery = document.getElementById('{self.trigger.elem_id}')?.closest('.amg-reference-images');
                window.__wangpMagicMaskNS.refreshObjectPicker(gallery, keys);
            }}""")
        elif self.trigger_mode == "editor" and color_inputs:
            # The two popups share one form. Bind once and read presence only,
            # including when switching to masking with a guide already loaded.
            prompt_type = color_inputs[0]
            sources = [(image_mode, "value"), (prompt_type, "value"), (image_mask_guide, "editor"),
                       (image_guide, "presence"), (video_guide, "presence")]
            metadata_events.bind([field.change for field, _ in sources] + [image_mask_guide.upload],
                                 sources, _warm_control_media, state, None)

        def show(draft, limit, negative):
            layers = draft.layers
            return (draft, *preview(draft, limit, negative),
                    gr.update(interactive=not layers, visible=draft.frame_count > 1, maximum=max(2, draft.frame_count), value=draft.frame_idx + 1),
                    gr.update(interactive=bool(draft.history)), gr.update(interactive=bool(layers)))

        view = [self.draft, self.preview, self.summary, self.frame, self.undo, self.clear]
        options = [self.max_objects, self.negative_mask]
        common = [self.draft, *options]
        ordered = dict(show_progress="hidden", concurrency_id="matanyone")

        def open_panel(state_value, mode, video, editor, image, image_value, video_value, previous, limit, negative):
            source = _image_source(editor, image)
            if (mode > 0 and source is None) or (mode <= 0 and not video):
                gr.Info("Magic Mask needs a control image." if mode > 0 else "Magic Mask needs a control video.")
                return [gr.skip()] * len(open_outputs)
            definition = current_model(state_value) or {}
            pick = mode > 0 and definition.get("control_image_object_picker", False)
            palette = _magic_mask_object_colors(definition) or None
            try:
                draft = _open_draft(previous, source, None if mode > 0 else video, editor,
                                    image_value if mode > 0 else video_value, palette, object_picker=pick)
            except ValueError as exc:
                gr.Info(str(exc))
                return [gr.skip()] * len(open_outputs)
            if draft is not previous or pick:
                negative = False
            if draft is not previous and pick:
                limit = "all"
            title = "Magic Object Picker" if pick else "Colored Magic Mask" if palette else "Magic Mask"
            state_value["_magic_mask_open"] = True
            return (*show(draft, limit, negative), gr.update(visible=True), f'<div class="wmm-heading">{title}</div>',
                    gr.update(visible=mode <= 0), gr.update(visible=not pick, value=negative), "",
                    "Select by Keyword" if pick else "Add Keyword Masks", "Apply Selection" if pick else "Apply Mask",
                    gr.update(visible=not pick), limit)

        open_outputs = [*view, self.panel, self.title, self.max_time, self.negative_mask, self.keywords]
        open_inputs = [state, image_mode, video_guide, image_mask_guide, image_guide, image_mask, video_mask, *common]
        if picker is not None:
            def open_picker(state_value, gallery, items, *values):
                try:
                    draft, original, limit = object_picker.open_reference(
                        state_value, get_model_type(state_value), gallery, items, load_image)
                except ValueError as exc:
                    gr.Info(str(exc))
                    return [gr.skip()] * len(open_outputs)
                state_value["_magic_mask_open"] = True
                return (*show(draft, limit, False), gr.update(visible=True), '<div class="wmm-heading">Magic Object Picker</div>',
                        gr.update(visible=False), False, "", (original, resolve_color(current_model(state_value), *values)), limit)

            open_outputs.extend([self.original, self.max_objects])
            opened = self.trigger.click(open_picker, [state, picker.state, picker.gallery, *color_inputs], open_outputs, **ordered)
        else:
            open_outputs.extend([self.add, self.apply, self.reset, self.max_objects])
            opened = self.trigger.click(open_panel, open_inputs, open_outputs, **ordered)
        opened.then(fn=None, js="() => window.__wangpMagicMaskNS.open()")
        opened.success(_prepare_preview, [state, self.draft], None, show_progress="hidden", concurrency_id="magic_mask_prepare")
        self.keywords.focus(_prepare_keywords, [state], None, show_progress="hidden", concurrency_id="magic_mask_prepare")
        self.expand.click(fn=None, js="""() => {
            const mask = window.__wangpMagicMaskNS;
            mask.expand(!mask.activePanel().classList.contains('is-expanded'));
        }""", queue=False, show_progress="hidden")

        def close(state_value):
            _finish_preview(state_value)
            updates = (gr.update(visible=False), None, "", "")
            return (*updates, None, None) if picker is not None else updates

        # Retain only this session's last draft. Recheck both inputs before reusing it.
        closed = [self.panel, self.preview, self.keywords, self.summary]
        if picker is not None:
            closed.extend([self.original, self.draft])
            gr.on([self.close_btn.click, self.cancel_btn.click], close, [state], closed, **ordered)
        else:
            def cancel(state_value, draft):
                # Discard uncommitted changes. The saved control mask is authoritative.
                return *close(state_value), None if draft is not None and draft.object_picker else gr.skip()

            gr.on([self.close_btn.click, self.cancel_btn.click], cancel, [state, self.draft], [*closed, self.draft], **ordered)

        def reset(draft):
            draft = draft.undo(clear=True)
            if draft.frame_idx:
                draft = draft.seek(1)
            return *show(draft, "all", False), "", "all", False, ""

        if picker is None:
            self.reset.click(reset, [self.draft], [*view, self.keywords, *options, self.max_time], **ordered)

        def remove(mask_ids, draft, *opts):
            if draft is None:
                return [gr.skip()] * (len(view) + 1)
            for mask_id in mask_ids.split(","):
                draft = draft.remove(mask_id)
            return *show(draft, *opts), ""

        self.remove_id.input(remove, [self.remove_id, *common], [*view, self.remove_id], trigger_mode="multiple", **ordered)
        self.summary.change(fn=None, js="() => window.__wangpMagicMaskNS.activePanel()?.refreshMaskHover?.()", queue=False, show_progress="hidden")
        self.undo.click(lambda draft, *opts: show(draft.undo(), *opts), common, view, **ordered)
        self.clear.click(lambda draft, *opts: (*show(draft.undo(clear=True), *opts), ""), common, [*view, self.keywords], **ordered)
        self.frame.release(lambda n, draft, *opts: show(draft.seek(n), *opts), [self.frame, *common], view, **ordered)
        gr.on([control.input for control in options], preview, common, [self.preview, self.summary], **ordered)

        @contextmanager
        def gpu(state_value, progress):
            from shared.utils.process_locks import main_generation_running

            sam3_masks.interrupt_warmup()
            progress(0, desc="Preparing Mask Model")
            download_assets(magic_mask.query_download_def())
            progress.check_cancelled()
            acquire_gpu(state_value, magic_mask.PROCESS_ID, magic_mask.PROCESS_NAME)
            try:
                progress.check_cancelled()
                yield
            finally:
                # A paused generation resumes directly, without another GPU acquisition.
                keep = not main_generation_running(state_value)
                try:
                    if not keep:
                        sam3_masks.suspend()
                finally:
                    release_gpu(state_value, magic_mask.PROCESS_ID, keep_resident=keep,
                                process_name=magic_mask.PROCESS_NAME, release_vram_callback=sam3_masks.suspend)

        def extend(state_value, draft, prompts, progress):
            with gpu(state_value, progress):
                return draft.extend(prompts, _report(progress, "Selecting Objects", "masks"))

        def click(state_value, draft, limit, negative, payload, progress=WangpProgress()):
            try:
                action = json.loads(payload)
                height, width = draft.frame.shape[:2]
                if not (0 <= action["x"] < 1 and 0 <= action["y"] < 1):
                    raise ValueError("Click inside the image.")
                point = [int(action["x"] * width), int(action["y"] * height)]
                mode = action["mode"]
                prompt = draft.click(point, exclude=mode == "exclude", refine=mode != "new", mask_id=action["target"])
            except (ValueError, KeyError, TypeError) as exc:
                gr.Info(str(exc))
                return [gr.skip()] * len(view)
            return show(extend(state_value, draft, [prompt], progress), limit, negative)

        def keywords(state_value, draft, limit, negative, text, progress=WangpProgress()):
            prompts = draft.keywords(text)
            if not prompts:
                gr.Info("Enter one or more keywords separated by commas.")
                return [gr.skip()] * (len(view) + 1)
            return *show(extend(state_value, draft, prompts, progress), limit, negative), ""

        def apply(state_value, draft, limit, negative, text, max_time, progress=WangpProgress()):
            pending = draft.keywords(text)
            if not draft.layers and not pending and not draft.object_picker:
                gr.Info("Click an object or enter a keyword first.")
                return [gr.skip()] * len(applied)
            limit = _max_objects_limit(limit)
            settings = get_model_settings(state_value)
            if draft.video_path is None:
                if pending:
                    draft = extend(state_value, draft, pending, progress)
                background = Image.fromarray(draft.frame)
                mask = magic_mask.mask_to_image(draft.selection(limit, negative))
                editor = magic_mask.build_image_editor_value(background, mask)
                progress.check_cancelled()
                if isinstance(settings, dict):
                    settings.update(image_guide=background, image_mask=mask)
                saved = None if draft.object_picker and limit is not None else replace(draft, mask_key=_image_mask_key(editor))
                return editor, mask, gr.skip(), saved, *close(state_value)

            try:
                seconds = _max_time_seconds(max_time)
            except ValueError:
                gr.Info("Max Time must be a positive number of seconds.")
                return [gr.skip()] * len(applied)
            with gpu(state_value, progress):
                progress(0, desc="Reading Control Video")
                path, frames, fps = magic_mask.prepare_video_mask_input(draft.video_path, seconds)
                if draft.frame_idx >= len(frames):
                    gr.Info("Max Time ends before the reference frame. Increase it or leave it blank.")
                    return [gr.skip()] * len(applied)
                progress.check_cancelled()
                # Direct Apply can include keywords that have no preview yet.
                # Keep their reference masks from this tracking pass.
                prompts = draft.video_prompts() + pending
                pending_ids = {p["mask_id"] for p in pending}
                references = []

                def remember(prompt, outputs):
                    if prompt["mask_id"] in pending_ids:
                        references.append((prompt, sam3_masks.preview_output(draft.frame, outputs)))

                masks = sam3_masks.track(frames, prompts, palette=draft.palette, limit=limit, on_reference=remember if pending else None,
                                         progress=_report(progress, "Tracking Objects", "frames", frames_per_pass=len(frames)))
                if pending:
                    draft = draft.add_results(references)
            progress(0, desc="Saving Video Mask")
            names = [p["keyword"] for p in prompts if p["type"] == "keyword"]
            output = magic_mask.save_mask_video(path, magic_mask.finalize_masks(masks, negative_mask=negative), fps, names,
                                                background_color=current_model(state_value).get("video_mask_background_color"),
                                                abort_callback=progress.check_cancelled)
            if isinstance(settings, dict):
                settings["video_mask"] = output
            return gr.skip(), gr.skip(), output, replace(draft, mask_key=_video_key(output, mask=True)), *close(state_value)

        binding = dict(component=self.progress, concurrency_id="matanyone")
        # Cover the time before the first progress update and until the new
        # image is ready. then also runs on rejected clicks, errors and aborts.
        selected = WangpProgress.bind(self.point.input, click, inputs=[state, *common, self.point], outputs=view, **binding)
        selected.then(fn=None, js="""async () => {
            const card = window.__wangpMagicMaskNS.activePanel()?.querySelector('.wmm-card');
            if (!card) return;
            await card.querySelector('.wmm-preview img')?.decode().catch(() => {});
            card.classList.remove('wmm-selecting');
        }""", queue=False, show_progress="hidden")
        for event in (self.add.click, self.keywords.submit):
            WangpProgress.bind(event, keywords, inputs=[state, *common, self.keywords], outputs=[*view, self.keywords], **binding)
        if picker is not None:
            removal = [background_removal] if background_removal is not None else []
            applied = [picker.gallery, picker.state, *closed, *removal]
            gallery_inputs = [state, picker.state, picker.gallery, self.original, self.draft]

            def commit(state_value, gallery, items, source, draft, limit=None, mask=None, remove_background=None):
                original, color = source
                try:
                    result, updated = object_picker.update_reference(
                        state_value, get_model_type(state_value), gallery, items, draft, original, limit, mask, color)
                except ValueError as exc:
                    gr.Info(str(exc))
                    return [gr.skip()] * len(applied)
                settings = state_value.get("edit_state") if state_value.get("active_form") == "edit" else get_model_settings(state_value)
                if isinstance(settings, dict):
                    settings["image_refs"] = updated["items"]
                updates = [result, updated, *close(state_value)]
                if background_removal is not None:
                    updates.append(0 if remove_background else gr.skip())
                return updates

            def apply_selection(state_value, gallery, items, source, draft, limit, text, remove_background=None, progress=WangpProgress()):
                pending = draft.keywords(text)
                if pending:
                    draft = extend(state_value, draft, pending, progress)
                if not draft.layers:
                    gr.Info("Click an object or enter a keyword first.")
                    return [gr.skip()] * len(applied)
                mask = draft.selection(_max_objects_limit(limit), False)
                progress.check_cancelled()
                return commit(state_value, gallery, items, source, draft, limit, mask, remove_background)

            self.reset.click(commit, gallery_inputs, applied, **ordered)
            WangpProgress.bind(self.apply.click, apply_selection,
                               inputs=[*gallery_inputs, self.max_objects, self.keywords, *removal], outputs=applied, **binding)
            return
        applied = [image_mask_guide, image_mask, video_mask, self.draft, *closed]
        completed = WangpProgress.bind(self.apply.click, apply, inputs=[state, *common, self.keywords, self.max_time], outputs=applied, **binding)
        completed.then(fn=None, js=MagicMaskUI.focus_image_editor_javascript())
