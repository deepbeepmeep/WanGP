# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Deepy's Memory tab: the Shared Memory switch (saved with Apply Changes) and the notes Deepy Prime keeps across sessions, read, edited and
deleted in place. Their folder is the only record: Deepy and the tab work on the same files."""
import hashlib
import html
import os
from datetime import datetime

from shared.deepy import memory

INTRO = """Deepy Prime keeps **memory notes**: short Markdown files whose first line sums the note up.

- **Session memory** is always on. Each session keeps its own notes in its folder, so Prime holds on to decisions, chosen settings and your corrections through long conversations, even after its context is compacted. They are copied, exported, reset and deleted with their session.
- **Shared memory** keeps notes across all your sessions: lasting preferences, recurring characters, corrections. Prime sees the first line of every note when a session starts and reads a note when it needs the details. Apps that drive Deepy, such as Showrunner, use it only when they ask for it, and may keep notes of their own elsewhere instead.

Ask Deepy to remember or forget something, or edit and delete the shared notes below. They are stored in `{folder}`. Edit and Delete act at once; turning shared memory on or off takes effect at Deepy's next request after **Apply Changes**."""
DELETE_NOTE_JS = """async (name) => {
    if (!name) return [null];
    const confirmed = await window.wangpConfirm({title: "Delete Note", danger: true, confirmText: "Delete Note",
        message: `Delete ${name}? Deepy will no longer see this note. This cannot be undone.`});
    return [confirmed ? name : null];
}"""


def _cell(text):
    return html.escape(" ".join(str(text).split())).replace("|", "&#124;")


def _listing(rows):
    if not rows:
        return "No shared notes yet."
    lines = ["| Note | First Line (What Prime Sees) | Size | Changed |", "|---|---|---|---|"]
    lines += [f"| **{_cell(row['name'])}** | {_cell(row['summary']) or '**No summary line**'} | {row['size'] / 1024:.1f} KB | {datetime.fromtimestamp(row['changed']):%Y-%m-%d %H:%M} |" for row in rows]
    tokens = len("\n".join(memory.index_lines("@memory", rows[:memory.INDEX_NOTES]))) // 4
    listed = f" (the {memory.INDEX_NOTES} most recently changed notes are listed)" if len(rows) > memory.INDEX_NOTES else ""
    return "\n".join(lines) + f"\n\nWhile shared memory is on, their first lines add about {tokens:,} tokens to every Deepy Prime session{listed}."


def memory_tab(gr, *, visible: bool, enabled: bool, lock_config: bool):
    """Build the Memory tab inside Deepy's settings tabs; returns the tab, for the Prime-only visibility toggle, and the Shared Memory checkbox."""
    root = memory.shared_root()

    def note_path(name):
        path = (root / name).resolve()
        if path.parent != root.resolve() or path.suffix.lower() != ".md":
            raise ValueError(f"{name} is not a shared memory note.")
        return path

    def state(name=None):
        rows = memory.notes(root)
        names = [row["name"] for row in rows]
        return rows, names, name if name in names else (names[0] if names else None)

    def text_of(name):
        path = note_path(name) if name else None
        return path.read_bytes().decode("utf-8", errors="replace") if path is not None and path.is_file() else ""

    rows, names, name = state()
    with gr.Tab("Memory", id="memory", visible=visible, elem_id="deepy_memory_tab") as tab:
        editing = gr.JSON(value=None, visible=False)
        gr.Markdown(INTRO.format(folder=root))
        enabled_choice = gr.Checkbox(value=enabled, label="Enable Shared Memory", info="Off by default. Lets Deepy Prime keep notes across sessions in the folder above, and see their first lines in every session. Each session's own notes are always on.")
        listing = gr.Markdown(_listing(rows))
        with gr.Row(elem_classes=["wangp-bottom-aligned-row"]):
            selected = gr.Dropdown(choices=names, value=name, label="Note", show_label=False, container=False, scale=4)
            delete = gr.Button("Delete Note", scale=0, min_width=110, interactive=bool(name) and not lock_config)
        content = gr.Textbox(value=text_of(name), interactive=False, label="Note Text", lines=12, max_lines=16, autoscroll=False, show_copy_button=True, elem_id="deepy_memory_note")
        with gr.Row():
            edit = gr.Button("Edit Note", scale=0, interactive=bool(name) and not lock_config)
            save = gr.Button("Save Note", variant="primary", scale=0, visible=False, interactive=not lock_config)
            discard = gr.Button("Cancel Editing", scale=0, visible=False)
        status = gr.Markdown()

    def view(name=None, message=""):
        rows, names, name = state(name)
        return {listing: _listing(rows), selected: gr.update(choices=names, value=name, interactive=True), content: gr.update(value=text_of(name), interactive=False),
                delete: gr.update(interactive=bool(name) and not lock_config), edit: gr.update(visible=True, interactive=bool(name) and not lock_config),
                save: gr.update(visible=False), discard: gr.update(visible=False), editing: None, status: message}

    def refresh(name, snapshot):
        # Deepy may have written notes meanwhile; a draft being edited stays as it is.
        return {listing: _listing(memory.notes(root))} if snapshot else view(name)

    def start_edit(name):
        if lock_config or not name:
            return {status: gr.skip()}
        data = note_path(name).read_bytes()
        return {editing: {"name": name, "revision": hashlib.sha256(data).hexdigest()}, content: gr.update(value=data.decode("utf-8", errors="replace"), interactive=True),
                selected: gr.update(interactive=False), delete: gr.update(interactive=False), edit: gr.update(visible=False), save: gr.update(visible=True),
                discard: gr.update(visible=True), status: "The first line is what Prime sees in every session; details go on the next lines."}

    def save_edit(snapshot, text):
        if lock_config or not snapshot:
            return {status: "**Could not save:** reopen the note with Edit Note before saving."}
        path, data = note_path(snapshot["name"]), text.encode("utf-8")
        try:
            memory.check_note(data)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != snapshot["revision"]:
                raise ValueError("Deepy changed or deleted this note while you were editing it. Copy your draft, then Cancel Editing to see the current note.")
            temporary = path.with_name(f".{path.name}.tmp")
            temporary.write_bytes(data)
            os.replace(temporary, path)
        except (OSError, ValueError) as exc:
            return {status: f"**Could not save the note:** {html.escape(str(exc))}"}
        return view(snapshot["name"], f"Saved **{html.escape(snapshot['name'])}**.")

    def remove(name):
        if lock_config or not name:
            return {status: gr.skip()}
        try:
            note_path(name).unlink()
        except OSError as exc:
            return view(name, f"**Could not delete {html.escape(name)}:** {html.escape(str(exc))}")
        return view(None, f"Deleted **{html.escape(name)}**.")

    outputs = [listing, selected, content, delete, edit, save, discard, editing, status]
    tab.select(refresh, inputs=[selected, editing], outputs=outputs, show_progress="hidden")
    selected.input(view, inputs=[selected], outputs=outputs, show_progress="hidden", queue=False)
    edit.click(start_edit, inputs=[selected], outputs=outputs, show_progress="hidden")
    save.click(save_edit, inputs=[editing, content], outputs=outputs, show_progress="hidden")
    discard.click(view, inputs=[selected], outputs=outputs, show_progress="hidden")
    delete.click(remove, inputs=[selected], outputs=outputs, js=DELETE_NOTE_JS, show_progress="hidden")
    return tab, enabled_choice
