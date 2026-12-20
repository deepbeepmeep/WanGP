# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Drafts live in the scoped cache, independently of the shared gallery selection."""
import tempfile
import unittest
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from shared.drafts.store import DraftStore
from shared.drafts.ui import browser, submit


class GalleryDraftTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = DraftStore(self.root / "cache", "workspace", "owner")
        self.gen = {"file_list": [], "selected": -1}
        self.state = {}
        with gr.Blocks() as self.demo:
            state = gr.State(self.state)
            trigger = gr.Textbox()
            with gr.Tab("Drafts") as tab:
                bind = browser(state, lambda s: self.store, lambda s: self.gen, trigger, tab)
            bind(gr.Textbox())
        self.callbacks = {fn.fn.__name__: fn.fn for fn in self.demo.fns.values() if fn.fn}

    def stage(self, model="minimax_h3_fl2va", name="scene [Shot 1].mp4"):
        draft_id = self.store.stage(dict(model_type=model, preview_resolution="32x32",
                                        target_resolution="64x64", adapter_version=1),
                                    {"video": torch.zeros(1)}, {})
        if name:
            path = self.root / name
            path.write_bytes(b"synthetic preview")
            self.store.publish(draft_id, path)
        return draft_id

    def render(self):
        return self.callbacks["open_tab"](self.state)

    def select(self, entries, index):
        event = gr.SelectData(None, {"index": index, "value": {"caption": entries[index][1]}})
        return self.callbacks["select"](self.state, entries, event)

    def test_restart_shows_all_available_thumbnails_without_main_gallery(self):
        h3 = self.stage()
        ltx = self.stage("ltx2_25_22B_distilled", "ltx.mp4")
        other = self.stage(name="discard.mp4")
        self.store.delete(other)
        self.store = DraftStore(self.root / "cache", "workspace", "owner")
        entries, gallery, _, selected, actions, *_ = self.render()
        self.assertEqual([token[0] for token, _ in entries], [ltx, h3])
        self.assertEqual(len(gallery["value"]), 2)
        self.assertEqual(self.gen["file_list"], [])
        self.assertIsNone(selected)
        self.assertFalse(actions["visible"])
        self.assertFalse(any(isinstance(c, gr.Dropdown) for c in self.demo.blocks.values()))
        h3_controls = self.select(entries, 1)
        self.assertTrue(h3_controls[3]["visible"] and h3_controls[4]["visible"])
        self.assertFalse(h3_controls[5]["visible"])
        for style in ("precise", "creative"):
            self.callbacks["queue"](self.state, h3_controls[0], " 64x32 ", style)
            self.assertEqual(self.gen.pop("inline_queue"), dict(
                draft_mode="finalize", draft_id=h3, delivery_crop="64x32", draft_style=style))
        ltx_controls = self.select(entries, 0)
        self.assertFalse(ltx_controls[3]["visible"] or ltx_controls[4]["visible"])
        self.assertTrue(ltx_controls[5]["visible"])
        self.callbacks["queue"](self.state, ltx_controls[0], "", None)
        self.assertEqual(self.gen.pop("inline_queue"), dict(
            draft_mode="finalize", draft_id=ltx, delivery_crop=""))

    def test_ltx_dev_and_distilled_have_one_finish_and_distinct_captions(self):
        self.stage("ltx2_25_22B", "dev.mp4")
        self.stage("ltx2_25_22B_distilled", "distilled.mp4")
        entries, *_ = self.render()
        for i, name in enumerate(("Distilled", "Dev")):
            self.assertIn(name, entries[i][1])
            controls = self.select(entries, i)
            self.assertIn("keeps the draft audio", controls[2])
            self.assertEqual([c["visible"] for c in controls[3:6]], [False, False, True])

    def test_pending_and_missing_files_have_recovery_tiles(self):
        missing = self.stage()
        Path(self.store.get(missing).preview_path).unlink()
        pending = self.stage(name=None)
        entries, gallery, *_ = self.render()
        self.assertTrue(all(isinstance(media, Image.Image) for media, _ in gallery["value"]))
        for index, draft_id in enumerate([pending, missing]):
            controls = self.select(entries, index)
            self.assertEqual(controls[3]["visible"], draft_id == missing)
            self.assertTrue(controls[6]["visible"])
            self.callbacks["queue"](self.state, controls[0], "ignored", "preview")
            self.assertEqual(self.gen.pop("inline_queue"), dict(
                draft_mode="preview", draft_id=draft_id, delivery_crop=""))
        with self.assertRaises(gr.Error):
            submit(self.store, self.gen, entries[0][0], "", "creative")

    def test_new_and_recreated_drafts_select_by_id_on_open_and_while_open(self):
        first = self.stage()
        second = self.stage(name="second.mp4")
        self.state["draft_on_open"] = first
        opened = self.render()
        self.assertEqual(opened[3][0], first)
        self.assertEqual(opened[1]["selected_index"], 1)
        self.state["draft_refresh"] = second
        sync = self.callbacks["sync"]
        self.assertEqual(sync(self.state)[3][0], second)
        self.assertEqual(sync(self.state), gr.skip())

    def test_stale_workspace_changed_preview_expiry_and_invalid_actions(self):
        draft_id = self.stage()
        entries = self.render()[0]
        token = self.select(entries, 0)[0]
        other = DraftStore(self.root / "cache", "other", "owner")
        with self.assertRaises(gr.Error):
            submit(other, self.gen, token, "", "precise")
        with self.assertRaises(gr.Error):
            submit(self.store, self.gen, token, "", None)
        self.gen["inline_queue"] = {"existing": True}
        with self.assertRaises(gr.Error):
            submit(self.store, self.gen, token, "", "creative")
        self.assertEqual(self.gen.pop("inline_queue"), {"existing": True})
        path = self.root / "replacement.mp4"
        path.write_bytes(b"recreated")
        self.store.publish(draft_id, path)
        with self.assertRaises(gr.Error):
            submit(self.store, self.gen, token, "", "creative")
        token = self.select(self.render()[0], 0)[0]
        self.store.clock = lambda: 10**12
        self.assertFalse(self.render()[0])
        with self.assertRaises(gr.Error):
            submit(self.store, self.gen, token, "", "creative")
        self.assertNotIn("inline_queue", self.gen)

    def test_storage_actions_follow_selected_thumbnail(self):
        draft_id = self.stage()
        token = self.select(self.render()[0], 0)[0]
        modify = self.callbacks["modify"]
        result = modify(self.state, token, False)
        self.assertTrue(self.store.get(draft_id).pinned)
        self.assertEqual(result[-1], "Unpin")
        self.assertFalse(modify(self.state, token, True)[0])
        self.assertTrue(Path(token[1]).is_file())
        with self.assertRaises(gr.Error):
            submit(self.store, self.gen, token, "", "precise")
