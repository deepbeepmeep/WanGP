# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Private, transactional CPU checkpoint storage. Media paths are links, never owned.

The root must be a private local directory, outside served/media directories. All
writers and collectors serialize through SQLite, including filesystem mutations.
"""
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import struct
import threading
import time
import uuid

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .contract import DraftError, DraftInfo


_ID = re.compile(r"[0-9a-f]{32}\Z")
_JSON_LIMIT = 16 * 1024 * 1024
_LEASE_SECONDS = 300


class _Connection(sqlite3.Connection):
    pass


def _json(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_digest(tensor):
    return hashlib.sha256(memoryview(tensor.reshape(-1).view(torch.uint8).numpy())).hexdigest()


def _is_link(path):
    if not path.exists():
        return path.is_symlink()
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) &
                                     getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _flush(path):
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def _sync_dir(path):
    # Windows has no portable directory fsync; file flush + same-volume rename
    # is the strongest portable commit available there.
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class DraftStore:
    def __init__(self, root, workspace, owner, *, max_bytes=25_000_000_000,
                 days=14, clock=time.time):
        if max_bytes < 0 or not math.isfinite(days) or days < 0:
            raise ValueError("Invalid draft retention limits")
        self.root = Path(root).absolute()
        self.workspace, self.owner = str(workspace), str(owner)
        self.max_bytes, self.days, self.clock = int(max_bytes), days, clock
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.bundles = self.root / "bundles"
        self.bundles.mkdir(exist_ok=True, mode=0o700)
        if _is_link(self.root) or _is_link(self.bundles):
            raise DraftError("draft_unsupported", "Draft root must not be a link")
        self.database = self.root / "index.sqlite3"
        if _is_link(self.database):
            raise DraftError("draft_unsupported", "Draft index must not be a link")
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS drafts (
                id TEXT PRIMARY KEY, workspace TEXT NOT NULL, owner TEXT NOT NULL,
                status TEXT NOT NULL, created REAL NOT NULL, expires REAL,
                used REAL NOT NULL, pinned INTEGER NOT NULL, bytes INTEGER NOT NULL,
                manifest_hash TEXT NOT NULL, recipe TEXT NOT NULL,
                preview TEXT, finals TEXT NOT NULL DEFAULT '[]')""")
            db.execute("""CREATE TABLE IF NOT EXISTS leases (
                token TEXT PRIMARY KEY, id TEXT NOT NULL, expires REAL NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS leases_draft ON leases(id)")
            # A writer holds this same transaction while staging: anything not
            # indexed here is an interrupted write, never a live writer.
            known = {r[0] for r in db.execute("SELECT id FROM drafts WHERE bytes > 0")}
            for path in self.bundles.glob(".trash-*"):
                id = path.name.split("-")[1]
                dest = self.bundles / id
                if id in known and not dest.exists():
                    os.replace(path, dest)
                else:
                    self._remove(path)
            for path in self.bundles.iterdir():
                if (_ID.fullmatch(path.name) or path.name.startswith(".stage-")) and path.name not in known:
                    self._remove(path)
            for id in known:
                if not self._path(id).is_dir():
                    db.execute("UPDATE drafts SET status='corrupt',bytes=0 WHERE id=?", (id,))
        self.sweep()

    @contextmanager
    def _transaction(self):
        db = sqlite3.connect(self.database, timeout=60, isolation_level=None, factory=_Connection)
        db.moves = []
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
            for source, trash in db.moves:
                try:
                    self._remove(trash)
                except (OSError, DraftError):
                    # Already logically removed; startup retries garbage removal.
                    pass
        except sqlite3.Error as exc:
            for source, trash in reversed(db.moves):
                if trash.exists():
                    os.replace(trash, source)
            db.rollback()
            raise DraftError("draft_capacity", "Draft index transaction failed") from exc
        except BaseException:
            if db.in_transaction:
                for source, trash in reversed(db.moves):
                    if trash.exists():
                        os.replace(trash, source)
            db.rollback()
            raise
        finally:
            db.close()

    def _row(self, db, id):
        if not isinstance(id, str) or not _ID.fullmatch(id):
            raise DraftError("draft_missing", "Draft not found")
        row = db.execute("SELECT * FROM drafts WHERE id=? AND workspace=? AND owner=?",
                         (id, self.workspace, self.owner)).fetchone()
        if row is None:
            raise DraftError("draft_missing", "Draft not found")
        return row

    def _info(self, row):
        recipe = json.loads(row["recipe"])
        status = row["status"]
        if status in ("ready", "pending") and not row["pinned"] and row["expires"] <= self.clock():
            status = "expired"
        return DraftInfo(
            id=row["id"], status=status, model_type=recipe["model_type"],
            preview_resolution=recipe["preview_resolution"],
            target_resolution=recipe["target_resolution"], created_at=row["created"],
            expires_at=row["expires"], cache_bytes=row["bytes"], pinned=bool(row["pinned"]),
            can_finalize=status == "ready", preview_path=row["preview"],
            final_paths=tuple(json.loads(row["finals"])),
            code={"expired": "draft_expired", "discarded": "draft_missing", "corrupt": "draft_corrupt"}.get(status))

    def _path(self, id):
        path = self.bundles / id
        if _is_link(path) or path.resolve().parent != self.bundles.resolve():
            raise DraftError("draft_corrupt", "Unsafe checkpoint directory")
        return path

    @staticmethod
    def _remove(path):
        # Never follow a substituted directory link/junction during collection.
        if _is_link(path):
            raise DraftError("draft_corrupt", "Unsafe checkpoint directory")
        if path.exists():
            shutil.rmtree(path)

    def _protected(self, db, id):
        return db.execute("SELECT 1 FROM leases WHERE id=? AND expires>?",
                          (id, self.clock())).fetchone() is not None

    def _discard(self, db, row, status):
        source = self._path(row["id"])
        if source.exists():
            trash = self.bundles / (".trash-" + row["id"] + "-" + uuid.uuid4().hex)
            os.replace(source, trash)
            db.moves.append((source, trash))
        db.execute("UPDATE drafts SET status=?, bytes=0 WHERE id=?", (status, row["id"]))

    def _sweep(self, db, required=0):
        now = self.clock()
        db.execute("DELETE FROM leases WHERE expires<=?", (now,))
        rows = db.execute("SELECT * FROM drafts WHERE bytes>0 ORDER BY used,created,id").fetchall()
        for row in rows:
            if not row["pinned"] and row["expires"] <= now and not self._protected(db, row["id"]):
                self._discard(db, row, "expired")
        total = db.execute("SELECT COALESCE(SUM(bytes),0) FROM drafts").fetchone()[0]
        for row in rows:
            if total + required <= self.max_bytes:
                break
            current = db.execute("SELECT * FROM drafts WHERE id=?", (row["id"],)).fetchone()
            if current["bytes"] and not current["pinned"] and not self._protected(db, current["id"]):
                self._discard(db, current, "expired")
                total -= current["bytes"]
        if required and total + required > self.max_bytes:
            raise DraftError("draft_capacity", "Protected drafts fill the checkpoint cache")

    def sweep(self):
        with self._transaction() as db:
            self._sweep(db)

    def stage(self, recipe: dict, tensors: dict, metadata: dict, *, hold=False):
        try:
            if not isinstance(recipe, dict) or not isinstance(metadata, dict) or not isinstance(tensors, dict) or not tensors:
                raise ValueError("Expected recipe, nonempty tensors, and metadata dictionaries")
            for key in ("model_type", "preview_resolution", "target_resolution"):
                if not isinstance(recipe.get(key), str) or not recipe[key]:
                    raise ValueError("Recipe identity fields must be nonempty strings")
            recipe = json.loads(_json(recipe))
            metadata = json.loads(_json(metadata))
            if len(_json(recipe)) + len(_json(metadata)) > _JSON_LIMIT // 2:
                raise ValueError("Recipe/metadata too large")
            copies = {}
            for name, tensor in tensors.items():
                if not isinstance(name, str) or not name or name == "__metadata__" or not isinstance(tensor, torch.Tensor):
                    raise ValueError("Invalid tensor entry")
                if tensor.layout != torch.strided or tensor.ndim > 32 or any(d > 2**31 for d in tensor.shape):
                    raise ValueError("Unsupported tensor layout or dimensions")
                copies[name] = tensor.detach().to(device="cpu", copy=True).contiguous()
        except (ValueError, TypeError, RuntimeError) as exc:
            raise DraftError("draft_unsupported", "Invalid checkpoint data") from exc
        id = uuid.uuid4().hex
        temp, dest = self.bundles / (".stage-" + id), self.bundles / id
        try:
            with self._transaction() as db:
                # Admit a lower bound before writing, then charge measured bytes.
                raw_bytes = sum(t.numel() * t.element_size() for t in copies.values())
                self._sweep(db, raw_bytes)
                temp.mkdir(mode=0o700)
                state = temp / "state.safetensors"
                save_file(copies, str(state))
                _flush(state)
                specs = {name: {"shape": list(t.shape), "dtype": str(t.dtype),
                                "bytes": t.numel() * t.element_size(), "sha256": _tensor_digest(t)}
                         for name, t in copies.items()}
                manifest = {"format_version": 1, "id": id, "workspace": self.workspace,
                            "owner": self.owner, "recipe": recipe, "metadata": metadata,
                            "required_files": ["state.safetensors"], "tensors": specs,
                            "state_bytes": state.stat().st_size, "state_sha256": _digest(state)}
                payload = _json(manifest)
                if len(payload) > _JSON_LIMIT:
                    raise DraftError("draft_unsupported", "Checkpoint manifest too large")
                (temp / "manifest.json").write_bytes(payload)
                _flush(temp / "manifest.json")
                actual = len(payload) + state.stat().st_size
                self._sweep(db, actual)
                # Verify the bytes written before making the directory visible.
                self._verify(temp, hashlib.sha256(payload).hexdigest(), id)
                _sync_dir(temp)
                os.replace(temp, dest)
                _sync_dir(self.bundles)
                now = self.clock()
                db.execute("INSERT INTO drafts(id,workspace,owner,status,created,expires,used,pinned,bytes,manifest_hash,recipe) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                           (id, self.workspace, self.owner, "pending", now, now + self.days * 86400,
                            now, 0, actual, hashlib.sha256(payload).hexdigest(),
                            _json({k: recipe[k] for k in ("model_type", "preview_resolution", "target_resolution")}).decode()))
                if hold:
                    token = uuid.uuid4().hex
                    db.execute("INSERT INTO leases VALUES(?,?,?)", (token, id, now + _LEASE_SECONDS))
        except BaseException as exc:
            self._remove(temp)
            self._remove(dest)
            if isinstance(exc, OSError):
                raise DraftError("draft_capacity", "Checkpoint write failed") from exc
            if isinstance(exc, (ValueError, TypeError, RuntimeError)) and not isinstance(exc, DraftError):
                raise DraftError("draft_unsupported", "Unsupported checkpoint data") from exc
            raise
        return _Reservation(self, id, token, recipe) if hold else id

    def _verify(self, path, manifest_hash, id, *, manifest_only=False):
        try:
            for name in ("manifest.json", "state.safetensors"):
                file = path / name
                if _is_link(file) or not file.is_file() or file.stat().st_nlink != 1 or file.resolve().parent != path.resolve():
                    raise ValueError("Unsafe or missing checkpoint file")
            file = path / "manifest.json"
            if file.stat().st_size > _JSON_LIMIT or _digest(file) != manifest_hash:
                raise ValueError("Manifest integrity mismatch")
            manifest = json.loads(file.read_bytes())
            if manifest["format_version"] != 1:
                raise DraftError("draft_incompatible", "Unsupported checkpoint format")
            if (manifest["id"], manifest["workspace"], manifest["owner"]) != (id, self.workspace, self.owner):
                raise ValueError("Checkpoint identity mismatch")
            if manifest["required_files"] != ["state.safetensors"]:
                raise ValueError("Invalid required components")
            state = path / "state.safetensors"
            size = state.stat().st_size
            if size != manifest["state_bytes"] or (not manifest_only and _digest(state) != manifest["state_sha256"]):
                raise ValueError("Tensor integrity mismatch")
            with state.open("rb") as stream:
                length = struct.unpack("<Q", stream.read(8))[0]
                if length > _JSON_LIMIT or length > size - 8:
                    raise ValueError("Unbounded tensor header")
                header = json.loads(stream.read(length))
            header.pop("__metadata__", None)
            specs = manifest["tensors"]
            if not specs or header.keys() != specs.keys():
                raise ValueError("Tensor names mismatch")
            for name, item in header.items():
                spec = specs[name]
                shape, offsets = item["shape"], item["data_offsets"]
                dtype = getattr(torch, spec["dtype"].removeprefix("torch."), None)
                if not isinstance(dtype, torch.dtype) or len(shape) > 32 or any(type(d) is not int or d < 0 or d > 2**31 for d in shape):
                    raise ValueError("Unbounded tensor dimensions")
                nbytes = math.prod(shape) * torch.empty((), dtype=dtype, device="cpu").element_size()
                if shape != spec["shape"] or nbytes != spec["bytes"] or len(offsets) != 2 or not (0 <= offsets[0] <= offsets[1] <= size - 8 - length) or offsets[1] - offsets[0] != nbytes:
                    raise ValueError("Tensor size mismatch")
            return manifest
        except DraftError:
            raise
        except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error) as exc:
            raise DraftError("draft_corrupt", "Checkpoint integrity validation failed") from exc

    def _usable(self, db, id, allow_pending=False):
        row = self._row(db, id)
        if row["status"] not in (("ready", "pending") if allow_pending else ("ready",)):
            code = {"discarded": "missing", "pending": "busy"}.get(row["status"], row["status"])
            raise DraftError("draft_" + code, "Draft is not available for this operation")
        if not row["pinned"] and row["expires"] <= self.clock() and not self._protected(db, id):
            raise DraftError("draft_expired", "Draft has expired")
        return row

    def publish(self, id, preview_path):
        path = Path(preview_path).absolute()
        if not path.is_file() or path.resolve().is_relative_to(self.root.resolve()):
            raise DraftError("draft_unsupported", "Preview file does not exist")
        with self._transaction() as db:
            row = self._usable(db, id, True)
            self._verify(self._path(id), row["manifest_hash"], id)
            db.execute("UPDATE drafts SET status='ready',preview=?,used=? WHERE id=?", (str(path), self.clock(), id))
            return self._info(self._row(db, id))

    def abort(self, id):
        with self._transaction() as db:
            row = self._row(db, id)
            if row["status"] == "discarded":
                return
            if row["status"] != "pending" or self._protected(db, id):
                raise DraftError("draft_busy", "Only an unreserved pending draft can be aborted")
            self._discard(db, row, "discarded")

    def get(self, id):
        with self._transaction() as db:
            return self._info(self._row(db, id))

    def list(self):
        with self._transaction() as db:
            return [self._info(row) for row in db.execute(
                "SELECT * FROM drafts WHERE workspace=? AND owner=? ORDER BY created DESC,id",
                (self.workspace, self.owner))]

    def pin(self, id, pinned=True):
        with self._transaction() as db:
            self._usable(db, id, True)
            db.execute("UPDATE drafts SET pinned=?,expires=? WHERE id=?",
                       (bool(pinned), None if pinned else self.clock() + self.days * 86400, id))
            return self._info(self._row(db, id))

    def delete(self, id):
        with self._transaction() as db:
            row = self._row(db, id)
            if self._protected(db, id):
                raise DraftError("draft_busy", "Draft is reserved")
            self._discard(db, row, "discarded")
            return self._info(self._row(db, id))

    def link(self, id, final_path):
        path = Path(final_path).absolute()
        if not path.is_file() or path.resolve().is_relative_to(self.root.resolve()):
            raise DraftError("draft_unsupported", "Final file does not exist")
        with self._transaction() as db:
            row = self._usable(db, id)
            links = json.loads(row["finals"])
            if str(path) not in links:
                links.append(str(path))
            db.execute("UPDATE drafts SET finals=?,used=? WHERE id=?", (json.dumps(links), self.clock(), id))
            return self._info(self._row(db, id))

    def reserve(self, id, allow_pending=False, *, manifest_only=False):
        with self._transaction() as db:
            row = self._usable(db, id, allow_pending)
            manifest = self._verify(self._path(id), row["manifest_hash"], id, manifest_only=manifest_only)
            token = uuid.uuid4().hex
            db.execute("INSERT INTO leases VALUES(?,?,?)", (token, id, self.clock() + _LEASE_SECONDS))
            db.execute("UPDATE drafts SET used=? WHERE id=?", (self.clock(), id))
        return _Reservation(self, id, token, manifest["recipe"])


class _Reservation:
    """A renewable cross-process lease. Close explicitly (or use a with block)."""
    def __init__(self, store, id, token, recipe):
        self.store, self.id, self.token = store, id, token
        self.recipe = copy.deepcopy(recipe)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()

    def _heartbeat(self):
        while not self._stop.wait(_LEASE_SECONDS / 3):
            try:
                self.renew()
            except DraftError:
                self._stop.set()

    def _renew(self, db):
        if self._stop.is_set():
            raise DraftError("draft_expired", "Reservation is closed")
        now = self.store.clock()
        updated = db.execute("UPDATE leases SET expires=? WHERE token=? AND expires>?",
                             (now + _LEASE_SECONDS, self.token, now)).rowcount
        if not updated:
            raise DraftError("draft_expired", "Reservation has expired")

    def renew(self):
        with self.store._transaction() as db:
            self._renew(db)
        return self

    def load(self):
        with self.store._transaction() as db:
            self._renew(db)
            row = self.store._row(db, self.id)
            path = self.store._path(self.id)
            manifest = self.store._verify(path, row["manifest_hash"], self.id)
            tensors = {}
            try:
                with safe_open(str(path / "state.safetensors"), framework="pt", device="cpu") as reader:
                    for name, spec in manifest["tensors"].items():
                        # MMGP's safe_open returns a length-one vector for scalars.
                        tensor = reader.get_tensor(name).reshape(spec["shape"]).clone().contiguous()
                        if str(tensor.dtype) != spec["dtype"] or _tensor_digest(tensor) != spec["sha256"]:
                            raise ValueError("Tensor content mismatch")
                        tensors[name] = tensor
            except Exception as exc:
                raise DraftError("draft_corrupt", "Could not load checkpoint tensors") from exc
            self._renew(db)
            return tensors, copy.deepcopy(manifest["metadata"])

    def close(self):
        self._stop.set()
        with self.store._transaction() as db:
            db.execute("DELETE FROM leases WHERE token=?", (self.token,))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
