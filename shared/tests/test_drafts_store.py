# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""CPU-only persistence, lifecycle, isolation and shared-cache regression checks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from shared.drafts.contract import DraftError
from shared.drafts.store import DraftStore


class DraftStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "private"
        self.now = 1000.0
        self.store = self.make_store()
        self.recipe = dict(model_type="synthetic", preview_resolution="32x32",
                           target_resolution="64x64", adapter_version=1)
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        self.tensors = dict(video=base.T, alias=base, scalar=torch.tensor(0.5),
                            audio=torch.tensor([1, -1], dtype=torch.bfloat16),
                            rng=torch.Generator().manual_seed(17).get_state(),
                            empty=torch.empty(0, 2, dtype=torch.float16))
        self.metadata = {"adapter": 1, "nested": [True, None, "value"]}
        self.preview = Path(self.temp.name) / "preview.mp4"
        self.preview.write_bytes(b"synthetic media")

    def make_store(self, **kwargs):
        return DraftStore(self.root, "workspace", "owner", clock=lambda: self.now, **kwargs)

    def stage(self):
        return self.store.stage(self.recipe, self.tensors, self.metadata)

    def ready(self):
        id = self.stage()
        self.store.publish(id, self.preview)
        return id

    def assert_code(self, code, call, *args, **kwargs):
        with self.assertRaises(DraftError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.code, "draft_" + code)

    def test_exact_native_precision_independent_copies_and_windows_delete(self):
        id = self.ready()
        before = {k: t.contiguous().reshape(-1).view(torch.uint8).clone() for k, t in self.tensors.items()}
        self.tensors["alias"].zero_()
        with self.store.reserve(id) as reservation:
            tensors, metadata = reservation.load()
            self.assertEqual(metadata, self.metadata)
            self.assertEqual(reservation.recipe, self.recipe)
            for name, tensor in tensors.items():
                self.assertEqual(tensor.device.type, "cpu")
                self.assertEqual(tensor.dtype, self.tensors[name].dtype)
                self.assertEqual(tensor.shape, self.tensors[name].shape)
                self.assertTrue(torch.equal(tensor.reshape(-1).view(torch.uint8), before[name]))
            self.assert_code("busy", self.store.delete, id)
        # Returned tensors must not keep the underlying checkpoint mapped.
        self.assertEqual(self.store.delete(id).status, "discarded")
        self.assertTrue(tensors["video"].numel())
        self.assertTrue(self.preview.exists())

    def test_pending_restart_recovery_and_abort(self):
        id = self.stage()
        restarted = self.make_store()
        self.assertEqual(restarted.get(id).status, "pending")
        self.assertFalse(restarted.get(id).can_finalize)
        self.assert_code("busy", restarted.reserve, id)
        with restarted.reserve(id, allow_pending=True) as lease:
            self.assertEqual(lease.load()[1], self.metadata)
        self.assertTrue(restarted.publish(id, self.preview).can_finalize)
        pending = self.stage()
        self.store.abort(pending)
        self.store.abort(pending)
        self.assertEqual(self.store.get(pending).cache_bytes, 0)

    def test_cold_process_load_without_preview(self):
        id = self.ready()
        self.preview.unlink()
        code = ("from shared.drafts.store import DraftStore; "
                "s=DraftStore(__import__('sys').argv[1],'workspace','owner',clock=lambda:1000); "
                "r=s.reserve(__import__('sys').argv[2]); t,m=r.load(); "
                "assert t['rng'].device.type=='cpu' and t['video'].shape==(4,3); r.close()")
        result = subprocess.run([sys.executable, "-c", code, str(self.root), id],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_repeated_final_links_do_not_mutate_checkpoint(self):
        id = self.ready()
        files = list((self.store.bundles / id).iterdir())
        hashes = {p.name: hashlib.sha256(p.read_bytes()).digest() for p in files}
        for number in range(2):
            final = Path(self.temp.name) / f"final{number}.mp4"
            final.write_bytes(b"final")
            with self.store.reserve(id) as lease:
                lease.load()
                self.store.link(id, final)
        self.assertEqual(len(self.store.get(id).final_paths), 2)
        self.assertEqual(hashes, {p.name: hashlib.sha256(p.read_bytes()).digest() for p in files})
        self.store.delete(id)
        self.assertTrue(all(Path(p).exists() for p in self.store.get(id).final_paths))

    def test_expiry_pin_and_fresh_unpin_retention(self):
        id = self.ready()
        self.assertIsNone(self.store.pin(id).expires_at)
        self.now += 15 * 86400
        self.store.sweep()
        self.assertTrue(self.store.get(id).can_finalize)
        info = self.store.pin(id, False)
        self.assertEqual(info.expires_at, self.now + 14 * 86400)
        self.now = info.expires_at
        self.store.sweep()
        self.assertEqual(self.store.get(id).status, "expired")
        self.assert_code("expired", self.store.reserve, id)
        self.assertTrue(self.preview.exists())

    def test_lru_quota_pins_and_leases(self):
        first = self.ready()
        size = self.store.get(first).cache_bytes
        self.now += 1
        second = self.ready()
        self.store.pin(first)
        self.store.max_bytes = 2 * size
        with self.store.reserve(second):
            self.assert_code("capacity", self.stage)
            self.assertTrue((self.store.bundles / first).exists())
            self.assertTrue((self.store.bundles / second).exists())
        third = self.ready()
        self.assertEqual(self.store.get(second).status, "expired")
        self.assertTrue(self.store.get(first).pinned)
        self.assertTrue(self.store.get(third).can_finalize)

    def test_renewable_and_stale_crashed_leases(self):
        id = self.ready()
        reservation = self.store.reserve(id)
        self.addCleanup(reservation.close)
        self.now += 200
        reservation.renew()
        self.now += 200
        self.assert_code("busy", self.store.delete, id)
        self.now += 301
        self.assert_code("expired", reservation.load)
        self.store.sweep()
        self.assertEqual(self.store.delete(id).status, "discarded")

    def test_scope_and_untrusted_ids(self):
        id = self.ready()
        for workspace, owner in (("other", "owner"), ("workspace", "other")):
            other = DraftStore(self.root, workspace, owner, clock=lambda: self.now)
            self.assertEqual(other.list(), [])
            for operation in (other.get, other.reserve, other.delete, other.pin):
                self.assert_code("missing", operation, id)
        for id in ("../preview.mp4", str(self.preview), "f" * 32):
            self.assert_code("missing", self.store.get, id)

    def test_corrupt_tensor_and_manifest_rejected_before_load(self):
        for name in ("state.safetensors", "manifest.json"):
            id = self.ready()
            path = self.store.bundles / id / name
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
            self.assert_code("corrupt", self.store.reserve, id)

    def test_interrupted_write_cleanup_and_failed_eviction_rollback(self):
        id = self.ready()
        self.store.max_bytes = self.store.get(id).cache_bytes
        with patch("shared.drafts.store.save_file", side_effect=OSError("disk full")):
            self.assert_code("capacity", self.stage)
        self.assertTrue(self.store.get(id).can_finalize)
        with self.store.reserve(id) as lease:
            lease.load()
        self.assertFalse(list(self.store.bundles.glob(".stage-*")))
        orphan = self.store.bundles / (".stage-" + "a" * 32)
        orphan.mkdir()
        (orphan / "partial").write_bytes(b"partial")
        self.make_store()
        self.assertFalse(orphan.exists())

    def test_two_workers_share_admission_and_read_leases(self):
        second = self.make_store()
        with ThreadPoolExecutor(max_workers=2) as pool:
            ids = list(pool.map(lambda store: store.stage(self.recipe, self.tensors, self.metadata),
                                (self.store, second)))
        self.assertEqual(len(set(ids)), 2)
        for id in ids:
            self.store.publish(id, self.preview)
        with second.reserve(ids[0]) as lease:
            self.assert_code("busy", self.store.delete, ids[0])
            lease.load()
        self.assertEqual(len(second.list()), 2)

    def test_lru_uses_latest_reservation(self):
        first = self.ready()
        self.now += 1
        second = self.ready()
        self.now += 1
        with self.store.reserve(first):
            pass
        self.store.max_bytes = self.store.get(first).cache_bytes * 2
        self.ready()
        self.assertEqual(self.store.get(second).status, "expired")
        self.assertTrue(self.store.get(first).can_finalize)

    def test_header_bounds_versions_and_required_paths(self):
        for change, code in ((lambda m: m.update(format_version=999), "incompatible"),
                             (lambda m: m.update(required_files=["../outside"]), "corrupt"),
                             (lambda m: m["tensors"]["video"].update(bytes=2**60), "corrupt")):
            id = self.ready()
            path = self.store.bundles / id / "manifest.json"
            manifest = json.loads(path.read_bytes())
            change(manifest)
            path.write_text(json.dumps(manifest), encoding="utf-8")
            # Simulate an indexed future/malformed bundle, beyond hash failures.
            with closing(sqlite3.connect(self.store.database)) as db:
                with db:
                    db.execute("UPDATE drafts SET manifest_hash=? WHERE id=?",
                               (hashlib.sha256(path.read_bytes()).hexdigest(), id))
            self.assert_code(code, self.store.reserve, id)

    def test_hard_link_to_external_tensor_is_rejected(self):
        id = self.ready()
        path = self.store.bundles / id / "state.safetensors"
        external = Path(self.temp.name) / "external.safetensors"
        path.rename(external)
        os.link(external, path)
        self.assert_code("corrupt", self.store.reserve, id)
        self.store.delete(id)
        self.assertTrue(external.exists())

    def test_process_crash_reconciles_rename_before_sql_commit(self):
        id = self.ready()
        code = """
import os, sys
from shared.drafts.store import DraftStore
s = DraftStore(sys.argv[1], 'workspace', 'owner', clock=lambda:1000)
original = os.replace
def crash(source, dest):
    original(source, dest)
    if str(dest).split(os.sep)[-1].startswith('.trash-'):
        os._exit(23)
os.replace = crash
s.delete(sys.argv[2])
"""
        result = subprocess.run([sys.executable, "-c", code, str(self.root), id],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 23, result.stderr)
        restarted = self.make_store()
        with restarted.reserve(id) as lease:
            lease.load()
        self.assertFalse(list(restarted.bundles.glob(".trash-*")))

    def test_missing_bundle_is_not_ready_after_restart(self):
        id = self.ready()
        import shutil
        shutil.rmtree(self.store.bundles / id)
        self.assertEqual(self.make_store().get(id).status, "corrupt")

    def test_invalid_input_and_missing_media_leave_no_ready_draft(self):
        self.assert_code("unsupported", self.store.stage, self.recipe, {}, {})
        self.assert_code("unsupported", self.store.stage, self.recipe, self.tensors, {"bad": object()})
        id = self.stage()
        self.preview.unlink()
        self.assert_code("unsupported", self.store.publish, id, self.preview)
        self.assertEqual(self.store.get(id).status, "pending")

    def test_reduced_budget_still_allows_managing_pinned_drafts(self):
        id = self.ready()
        self.store.pin(id)
        reduced = self.make_store(max_bytes=1)
        self.assertTrue(reduced.get(id).pinned)
        self.assert_code("capacity", reduced.stage, self.recipe, self.tensors, self.metadata)
        self.assertEqual(reduced.delete(id).status, "discarded")

    def test_private_checkpoint_cannot_be_exposed_as_media_link(self):
        id = self.stage()
        private = self.store.bundles / id / "state.safetensors"
        self.assert_code("unsupported", self.store.publish, id, private)
        self.store.publish(id, self.preview)
        self.assert_code("unsupported", self.store.link, id, private)


if __name__ == "__main__":
    unittest.main()
