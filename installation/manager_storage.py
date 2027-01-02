# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Manager-owned previews and caches. Environment and rollback cleanup stays in environment_storage."""

import os
from pathlib import Path
import re
import shutil
import stat
import time

from .disk_usage import measure
from .execute import Cancelled
from .state import InstallError, InstallationLock, atomic_json, digest, inside, plain_path, read_json
from .transactions import identifier


PREVIEW_AGE = 7 * 86400
PREVIEW_FILES = {"resolution", "release", "transaction.json", "preview.json"}


def _receipt(data, key):
    return inside(data, f"preview-index/{identifier(key)}.json")


def _folder(root, key):
    return inside(root, f".manager/previews/{identifier(key)}")


def save_preview(data, folder, plan):
    # The destination may be writable by others. Bind Apply to the exact plan returned for review.
    atomic_json(folder / "transaction.json", plan)
    atomic_json(_receipt(data, folder.name), {"root": plan["installation_root"], "digest": digest(plan)})


def load_preview(data, key):
    receipt = _receipt(data, key)
    if not receipt.exists():  # Pre-0.1.26 plans lived entirely in Manager's private data directory.
        folder = inside(data, f"previews/{key}")
        return folder, read_json(folder / "transaction.json")
    saved = read_json(receipt)
    folder = _folder(saved["root"], key)
    plan = read_json(folder / "transaction.json")
    if plan.get("installation_root") != saved["root"] or digest(plan) != saved["digest"]:
        raise InstallError("changed_input", "This installation plan has changed. Prepare it again.")
    return folder, plan


def _check_tree(folder):
    """Never cross a mount, junction or link when discarding a preview."""
    device = plain_path(folder).stat().st_dev
    pending = [folder]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                    raise InstallError("unsafe_path", f"Unexpected link in preview at {entry.path}")
                if stat.S_ISDIR(info.st_mode):
                    if os.name != "nt" and info.st_dev != device:
                        raise InstallError("unsafe_path", f"Unexpected mount in preview at {entry.path}")
                    pending.append(entry.path)


def discard_preview(data, folder, emit, *, manual=False):
    try:
        key = identifier(folder.name)
        legacy = folder == data / "previews" / key
        if not legacy and folder != _folder(folder.parents[2], key):
            raise InstallError("unsafe_path", "Unknown Manager preview location")
        _check_tree(folder)
        if any(child.name not in PREVIEW_FILES for child in folder.iterdir()):
            raise InstallError("unknown_files", f"Unexpected files in preview at {folder}")
        shutil.rmtree(folder)
        if not legacy:
            _receipt(data, key).unlink(missing_ok=True)
    except (OSError, InstallError) as error:
        if manual:
            raise
        # A failed housekeeping operation cannot invalidate a committed installation.
        emit({"type": "notice", "title": "Preview Cleanup Incomplete", "message": str(error)})


def obsolete_previews(parent, protected=()):
    if not parent.is_dir():
        return
    cutoff = time.time() - PREVIEW_AGE
    for folder in parent.iterdir():
        if folder.name in protected or not re.fullmatch("[0-9a-f]{32}", folder.name):
            continue
        try:
            marker = inside(folder, "preview.json")
            transaction = inside(folder, "transaction.json")
            if max(folder.stat().st_mtime, (transaction if transaction.exists() else marker).stat().st_mtime) > cutoff:
                continue
            if any(child.name not in PREVIEW_FILES for child in folder.iterdir()):
                continue
            if marker.exists():
                if read_json(marker) != {"manager_preview": folder.name}:
                    continue
            else:  # Older versions didn't write a marker.
                plan = read_json(transaction)
                if not isinstance(plan, dict) or plan.get("schema_version") != 1 or not plan.get("installation_root"):
                    continue
                identifier(plan.get("operation_id"))
            yield folder
        except (OSError, ValueError, InstallError):
            continue


def start_preview(data, root, key, protected, emit):
    folder = _folder(root, key)
    for parent in (data / "previews", folder.parent):
        try:
            for old in obsolete_previews(plain_path(parent), protected):
                discard_preview(data, old, emit)
        except (OSError, InstallError) as error:
            emit({"type": "notice", "title": "Preview Cleanup Incomplete", "message": str(error)})
    folder.mkdir(parents=True, exist_ok=False)
    atomic_json(folder / "preview.json", {"manager_preview": key})
    return folder


def manager_storage(data, registrations, args, runtime, runner, emit):
    """Scan only fixed locations. A cleanup request identifies a category, never a caller-supplied path."""
    root = args.get("root")
    if root and not any(item["root"] == root for item in registrations):
        raise InstallError("unknown_installation", "Select a registered installation to check its storage.")
    locations = [
        ("old_previews", "Earlier Manager previews", data / "previews", "previews"),
        ("runtime_uv", "Manager package cache", data / "runtime/cache/uv", "prune"),
        ("logs", "Manager logs", data / "logs", None),
        ("python", "Managed Python runtimes", data / "runtime/python", None),
    ]
    if (data / "runtime/git").is_dir():
        locations.append(("git", "Git for Windows", data / "runtime/git", None))
    if root:
        base = Path(root) / ".manager"
        locations.extend([
            ("previews", "Installation previews", base / "previews", "previews"),
            ("uv", "Installation package cache", base / "cache/uv", "prune"),
            ("sources", "Downloaded releases", base / "cache/sources", None),
        ])
    target = args.get("clean")
    if target is not None and not any(key == target and action for key, _, _, action in locations):
        raise InstallError("invalid_cleanup", "Choose a Manager cache or preview category.")
    rows = []
    for key, label, path, action in locations:
        runner.check_cancelled()
        row = {"key": key, "label": label, "path": str(path), "bytes": 0}
        rows.append(row)
        try:
            if key in ("previews", "uv", "sources") and not Path(root).is_dir():
                raise InstallError("installation_unavailable", "Installation is unavailable.")
            if not plain_path(path).is_dir():
                continue
            if action == "prune" and not inside(path, "CACHEDIR.TAG").is_file():
                action = None
            if key == target:
                if not action:
                    raise InstallError("invalid_cleanup", "This folder is not a recognized package cache.")
                with InstallationLock(root if key in ("previews", "uv") else data):
                    if action == "previews":
                        for folder in obsolete_previews(path, args.get("protected", [])):
                            runner.check_cancelled()
                            discard_preview(data, folder, emit, manual=True)
                    else:
                        runner.run(runtime.command("cache", "prune", "--cache-dir", path), env=runtime.environment())
            sizes, _ = measure([path], emit, runner.check_cancelled)
            row["bytes"] = sizes[path]
            if action == "previews":
                row["expired"] = sum(1 for _ in obsolete_previews(path, args.get("protected", [])))
                if not row["expired"]:
                    action = None
            row["action"] = action
        except Cancelled:
            raise
        except (OSError, InstallError) as error:
            if key == target:
                raise
            row.update(bytes=None, error=str(error))
    return {"root": root, "rows": rows}
