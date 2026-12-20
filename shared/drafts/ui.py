# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Workspace-scoped draft gallery. Only playable previews leave the private cache."""
from datetime import datetime
from pathlib import Path
import time

import gradio as gr
from PIL import Image, ImageDraw, ImageFont

from shared.gradio.gradio_media_response_patch import allow_listed_media
from .contract import DraftError
from .service import H3, LTX


def _available(info):
    return info.status in ("ready", "pending") and info.model_type in H3 | LTX


def _playable(info):
    return info.can_finalize and info.preview_path and Path(info.preview_path).is_file()


def _placeholder():
    """A pending checkpoint has no video for Gradio to thumbnail yet."""
    tile = Image.new("RGB", (320, 180), "#263348")
    draw = ImageDraw.Draw(tile)
    draw.rounded_rectangle((129, 58, 191, 104), 7, outline="#bacbe4", width=3)
    draw.polygon([(154, 71), (154, 91), (171, 81)], fill="#bacbe4")
    draw.text((160, 126), "Recreate preview", anchor="mm", font=ImageFont.load_default(size=19), fill="white")
    return tile


def _caption(info):
    model = "H3" if info.model_type in H3 else ("LTX 2.5 Distilled" if info.model_type.endswith("_distilled") else "LTX 2.5 Dev")
    created = datetime.fromtimestamp(info.created_at).strftime("%d %b %H:%M:%S")
    return f"{model} · {created}" + (" · Pinned" if info.pinned else "")


def _token(info):
    return (info.id, info.preview_path, info.status)


def _current(store, token):
    if not token:
        raise gr.Error("Select a draft first.")
    try:
        info = store.get(token[0])
    except DraftError as exc:
        raise gr.Error("This draft is unavailable in the current workspace. Refresh the gallery.") from exc
    if not _available(info) or token != _token(info):
        raise gr.Error("This draft has changed or expired. Refresh the gallery.")
    return info


def submit(store, gen, token, crop, style):
    info = _current(store, token)
    preview = style == "preview"
    if not preview:
        if not info.can_finalize:
            raise gr.Error("Recreate the preview before finalising this draft.")
        if info.model_type in H3 and style not in ("precise", "creative"):
            raise gr.Error("Choose Precise or Creative for this draft.")
        if info.model_type in LTX and style is not None:
            raise gr.Error("Use Finalise for an LTX draft.")
    if gen.get("inline_queue") is not None:
        raise gr.Error("Another submission is in progress. Retry in a moment.")
    intent = dict(draft_mode="preview" if preview else "finalize", draft_id=info.id,
                  delivery_crop="" if preview else crop.strip())
    if not preview and style:
        intent["draft_style"] = style
    gen["inline_queue"] = intent
    return str(time.time_ns())


def browser(state, get_store, get_gen, load_trigger, tab):
    entries = gr.State([])
    selected = gr.State(None)
    with gr.Row():
        summary = gr.Markdown("Select a draft to review it.", elem_classes=["draft-summary"])
        refresh = gr.Button("Refresh", size="sm", scale=0, min_width=90)
    gallery = gr.Gallery(label="Drafts", show_label=False, elem_id="draft-gallery",
                         columns=3, rows=2, height=390, object_fit="contain",
                         interactive=False, preview=False, show_download_button=True)
    with gr.Group(visible=False) as actions:
        detail = gr.Markdown()
        with gr.Row():
            precise = gr.Button("Precise", variant="primary")
            creative = gr.Button("Creative")
            finish = gr.Button("Finalise", variant="primary", visible=False)
            recreate = gr.Button("Recreate preview", visible=False)
        with gr.Accordion("Options and storage", open=False):
            crop = gr.Textbox(label="Optional final crop", placeholder="1920x1080")
            storage = gr.Markdown()
            with gr.Row():
                pin = gr.Button("Pin")
                discard = gr.Button("Discard cached data")
            gr.Markdown("Discarding removes the checkpoint permanently. Saved videos are kept.")

    controls = [selected, actions, detail, precise, creative, finish, recreate, crop, storage, pin]

    def details(info=None):
        if info is None:
            return None, gr.update(visible=False), *[gr.skip()] * (len(controls) - 2)
        h3 = info.model_type in H3
        ready = info.can_finalize
        label = f"**Finalise draft** · {info.preview_resolution} → {info.target_resolution}"
        if not ready:
            label = "**Preview pending.** Recreate it from the saved first pass."
        elif h3:
            label += ("  \n**Precise** keeps likeness and motion closer. It requires Ref2VA, even for FL2VA drafts. "
                      "**Creative** uses the draft’s model and allows more variation.")
        else:
            label += "  \nLTX 2.5 upscales 2× in two steps and keeps the draft audio."
        if ready and not _playable(info):
            label += "  \nThe preview file is missing. You can recreate it or finalise directly."
        expiry = "Pinned" if info.pinned else datetime.fromtimestamp(info.expires_at).strftime("Expires %d %b %Y, %H:%M")
        description = f"{expiry} · {info.cache_bytes / 1_048_576:.1f} MB"
        return (_token(info), gr.update(visible=True), label,
                gr.update(visible=ready and h3), gr.update(visible=ready and h3),
                gr.update(visible=ready and not h3), gr.update(visible=not _playable(info)),
                gr.update(visible=ready, value=""), description, "Unpin" if info.pinned else "Pin")

    def render(state, focus=None):
        records = [info for info in get_store(state).list() if _available(info)]
        paths, items, tokens = [], [], []
        index = None
        for i, info in enumerate(records):
            if info.id == focus:
                index = i
            if _playable(info):
                paths.append(info.preview_path)
                media = info.preview_path
            else:
                media = _placeholder()
            caption = _caption(info)
            items.append((media, caption))
            tokens.append((_token(info), caption))
        allow_listed_media(paths)
        count = len(records)
        text = (f"**{count} draft{'s' if count != 1 else ''}** · Select a thumbnail to review or finalise."
                if count else "No drafts in this workspace. Choose **Draft First** in **Phases** or apply a Draft First preset.")
        return (tokens, gr.update(value=items, visible=bool(items), selected_index=index, preview=index is not None),
                text, *details(records[index] if index is not None else None))

    def select(state, entries, event: gr.SelectData):
        if not event.selected or not isinstance(event.index, int) or not 0 <= event.index < len(entries):
            return details()
        token, caption = entries[event.index]
        if isinstance(event.value, dict) and event.value.get("caption") != caption:
            return details()
        return details(_current(get_store(state), token))

    def queue(state, selected, crop, style):
        return submit(get_store(state), get_gen(state), selected, crop, style)

    def modify(state, selected, delete):
        store = get_store(state)
        info = _current(store, selected)
        if delete:
            store.delete(info.id)
            return render(state)
        store.pin(info.id, not info.pinned)
        return render(state, info.id)

    outputs = [entries, gallery, summary, *controls]
    options = dict(show_progress="hidden", api_name=False)
    def open_tab(state):
        return render(state, state.pop("draft_on_open", None))

    tab.select(open_tab, [state], outputs, **options)
    refresh.click(render, [state], outputs, **options)
    gallery.select(select, [state, entries], controls, **options)
    gallery.preview_close(lambda: details(), outputs=controls, **options)
    for button, style in ((precise, "precise"), (creative, "creative"), (finish, None), (recreate, "preview")):
        button.click(queue, [state, selected, crop, gr.State(style)], load_trigger, **options)
    pin.click(modify, [state, selected, gr.State(False)], outputs, **options)
    discard.click(modify, [state, selected, gr.State(True)], outputs, **options)

    def sync(state):
        focus = state.pop("draft_refresh", None)
        if focus is None:
            return gr.skip()
        return render(state, focus)

    def bind_selection(selection):
        selection.change(sync, [state], outputs, **options)
    return bind_selection
