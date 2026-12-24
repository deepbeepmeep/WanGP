# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Session-local edits for the reference gallery. Only the rendered reference leaves the editor."""
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from shared import magic_mask
from shared.gradio.gallery import get_list, get_gradio_file_path
from shared.gradio.gradio_save_image_cache_patch import save_image_by_content


@dataclass(frozen=True)
class ReferenceEdit:
    original: Image.Image | None
    draft: magic_mask.MaskDraft
    limit: str | int


def _scope(state, model):
    return state.get("active_form", "add"), model


def _key(item):
    path = get_gradio_file_path(item)
    return Path(path).name if path else None


def retain_references(state, model, items):
    """Release edits when references have been removed or replaced in the saved form."""
    edits = state.get("reference_edits", {})
    scope = _scope(state, model)
    if scope in edits:
        entries = edits[scope]
        edits[scope] = {key: entries[key] for key in map(_key, items or []) if key in entries}


def picked_keys(state, model, items):
    """Identify edits in gallery order."""
    entries = state.get("reference_edits", {}).get(_scope(state, model), {})
    if not entries:
        return []
    return [key for key in map(_key, items or []) if key in entries]


def selected_pixels(mask):
    return mask.any(-1) if mask.ndim == 3 else mask.astype(bool, copy=False)


def composite(frame, selection, color):
    result = np.empty_like(frame)
    result[:] = color
    result[selection] = frame[selection]
    return Image.fromarray(result)


def open_reference(state, model, gallery, items, load_image):
    items = get_list(items)
    index = gallery.get("selected")
    if len(items) == 1:
        index = 0
    if index is None or not 0 <= index < len(items):
        raise ValueError("Select a reference image first.")
    scope = _scope(state, model)
    item = items[index]
    edits = state.get("reference_edits", {}).get(scope, {})
    entry = edits.get(_key(item))
    if entry is None:
        original = ImageOps.exif_transpose(load_image(item))
        draft = magic_mask.MaskDraft.open(original, None, None)
        # RGB originals are already present in the draft. Keep a second representation only for alpha, palettes, etc.
        entry = ReferenceEdit(None if original.mode == "RGB" else original, draft, "all")
    source = (scope, index, get_gradio_file_path(item))
    return replace(entry.draft, source_key=source), entry.original, entry.limit


def update_reference(state, model, gallery, items, draft, original, limit, selection, color):
    items = get_list(items)
    scope, index, path = draft.source_key
    if scope != _scope(state, model) or index >= len(items) or get_gradio_file_path(items[index]) != path:
        raise ValueError("The reference changed. Reopen Magic Object Picker.")
    edits = state.setdefault("reference_edits", {})
    # Use an opaque name per edit. Identical results can come from different originals.
    # Gradio can copy the file to its own cache, but keeps this filename.
    current = edits.setdefault(scope, {})
    if selection is None:
        source = original if original is not None else Image.fromarray(draft.frame)
        items[index] = save_image_by_content(source, gr.utils.get_upload_folder())
    else:
        selected = selected_pixels(selection)
        if not selected.any():
            raise ValueError("No matching objects. Click an object or try another keyword.")
        output = composite(draft.frame, selected, color)
        items[index] = gr.processing_utils.save_pil_to_cache(
            output, gr.utils.get_upload_folder(), name=f"picked-{uuid4().hex}", format="png")
        # Keep the active selections for the next edit, dropping the discarded undo history.
        saved = replace(draft, source_key=None, history=tuple(draft.layers))
        current[_key(items[index])] = ReferenceEdit(original, saved, limit)
    retain_references(state, model, items)
    return gr.update(value=items, selected_index=index), dict(gallery, items=items, selected=index)
