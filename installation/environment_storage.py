# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Show who uses each environment and review disk recovery before retiring versions."""

from contextlib import ExitStack
from pathlib import Path
import re
import shutil

from . import checkpoints, disk_usage, kernel_wheels, transactions
from .state import InstallError, digest, inside, plain_path


def _references(root, item, current):
    refs = list(checkpoints.environment_references(root, current))
    if item.get("python"):
        # A venv's executable may be a symlink to a different Python.
        folder = Path(item["python"]).parent.resolve()
        if folder.name.lower() in ("scripts", "bin"):
            folder = folder.parent
        if not any(path == folder and kind == "active" for path, kind, *_ in refs):
            refs.append((folder, "registered" if current else "active", item.get("release") or "Existing checkout", None))
    return refs


def _candidates(root, current, local):
    # Only the selected installation can offer its own checkpoints and
    # directories for removal. Other installations supply references only.
    paths = dict.fromkeys(path for path, kind, *_ in local if kind != "cli")
    managed = current and current["ownership"] == "managed"
    parent = inside(root, "environments" if managed else ".manager/conda-envs")
    pattern = r"[0-9a-f]{32}" if managed else r"[0-9a-f]{12}"
    if parent.is_dir():
        for path in sorted(parent.iterdir()):
            if not re.fullmatch(pattern, path.name) or not path.is_dir():
                continue
            if checkpoints.owned_environment(root, current, {"environment": str(path)}, include_failed=True):
                paths[path.resolve()] = transactions.directory_identity(path)
    return paths


def _instances(path, installations):
    instances = []
    for root, (name, refs) in installations.items():
        uses = []
        for location, kind, label, key in refs:
            if not location.is_relative_to(path):
                continue
            if kind == "cli" and label in ("WanGP", "WanGP Manager") and any(
                    p == location and k == "active" for p, k, *_ in refs):
                continue
            uses.append({"kind": kind, "label": label, "checkpoint": key})
        if uses:
            instances.append({"name": name, "root": str(root), "uses": uses})
    return instances


def _group(root, path, identity, installations):
    instances = _instances(path, installations)
    uses = [use for instance in instances for use in instance["uses"]]
    return {"path": str(path), "owned": bool(identity), "missing": not path.is_dir(),
            "active": any(use["kind"] == "active" for use in uses),
            "shared": len(instances) > 1 or sum(use["kind"] in ("saved", "active") for use in uses) > 1,
            "unused": bool(identity) and not instances, "instances": instances,
            "id": digest([str(root), str(path), identity])}


def _scan(root, current, groups, emit, check_cancelled):
    # One traversal even when dozens of checkpoints share the same environment.
    # The footprint includes shared files. The savings exclude every other user's links.
    versions, owners, folders = {}, {}, {}
    if current:
        versions[None] = current["active"]
        versions.update((key, checkpoints.saved_version(root, current, key)) for key in current["history"])
    for group in groups:
        if group["missing"]:
            continue
        path = Path(group["path"])
        uses = [(instance["root"], use) for instance in group["instances"] for use in instance["uses"]]
        keys = [use["checkpoint"] for location, use in uses if location == str(root) and use["kind"] in ("saved", "active")]
        folders[path] = keys
        if group["owned"] and len(keys) == len(uses) == 1 and keys[0] is not None:
            owners[path] = keys[0]
    if current:
        for folder, _, _, keys in kernel_wheels.backup_references(root, current, versions):
            if folder.is_dir():
                folders[folder] = keys
                if len(keys) == 1 and keys[0] is not None:
                    owners[folder] = keys[0]
    savings = {key: 0 for key in versions if key}
    sizes, _ = disk_usage.measure(folders, emit, check_cancelled, owners=owners, savings=savings)
    for group in groups:
        group["bytes"] = sizes.get(Path(group["path"]))
    usage = {key: {"bytes": 0, "freed": freed} for key, freed in savings.items()}
    usage["current"] = {"bytes": 0}
    for path, keys in folders.items():
        for key in keys:
            usage[key or "current"]["bytes"] += sizes[path]
    return usage


def _review(root, current, groups, selection, emit, check_cancelled):
    keys, unused = selection.get("checkpoints", []), selection.get("unused", [])
    if current and set(keys).intersection(current.get("retention", {}).get("pinned", [])):
        raise InstallError("pinned_checkpoint", "Unpin saved versions before removing them.")
    if (not (keys or unused) or len(set(keys)) != len(keys) or len(set(unused)) != len(unused)
            or not set(keys).issubset(current["history"] if current else ())
            or not set(unused).issubset(group["id"] for group in groups if group["unused"])):
        raise InstallError("stale_cleanup", "The selection is no longer available. Refresh environments and retry.")
    remove, keep, releases, affected = [], [], [], []
    for group in groups:
        path = Path(group["path"])
        selected = remaining = False
        for instance in group["instances"]:
            for use in instance["uses"]:
                if instance["root"] == str(root) and use["kind"] == "saved" and use["checkpoint"] in keys:
                    selected = True
                    releases.append(use)
                else:
                    remaining = True
        if selected or group["id"] in unused:
            affected.append(group)
            if group["owned"] and not remaining:
                remove.append(path)
            else:
                keep.append(str(path))
    if len(releases) != len(keys):
        raise InstallError("invalid_checkpoint", "Cannot uniquely match the selected versions to their environments")
    backups = []
    if keys and current.get("kernel_wheels"):
        retained = [current["active"]] + [checkpoints.saved_version(root, current, key) for key in current["history"] if key not in keys]
        backups = [folder for folder, _, _ in kernel_wheels.unused_backups(root, current, retained) if folder.is_dir()]
    sizes, freed = disk_usage.measure(remove + backups, emit, check_cancelled)
    review = {"versions": releases, "remove": list(map(str, remove)), "keep": keep,
              "backups": len(backups), "freed": freed}
    review["confirmation"] = digest([current, selection, affected, review,
                                     [(str(path), transactions.directory_identity(path), size) for path, size in sizes.items()]])
    return review


def environment_usage(root, registrations, *, scan=False, selection=None, confirmation=None, after_update=None,
                      emit=lambda event: None, check_cancelled=lambda: None):
    root = plain_path(root)
    with ExitStack() as stack:
        # A read-only view works while another instance runs. Review and
        # confirmation take all leases and reconstruct the selection from IDs.
        locks = stack if selection is not None or after_update else None
        current = checkpoints.registered_installation(root, locks)
        if after_update:
            keys = checkpoints.expired_checkpoints(current, after_update)
            if not keys:
                return None
            selection = {"checkpoints": keys}
        emit({"type": "progress", "title": "Checking Environment References", "message": str(root)})
        items = {plain_path(item["root"]): item for item in registrations}
        if not current and root not in items:
            raise InstallError("unknown_installation", "Select a registered installation to view its environments.")
        if current and current.get("removing_checkpoint"):
            raise InstallError("cleanup_pending", "Finish the incomplete removal in Saved versions and rollback first.")
        # Immediately after activation, the registry still describes the old interpreter.
        local = _references(root, {} if after_update else items.get(root, {}), current)
        candidates = _candidates(root, current, local)
        installations = {root: (items.get(root, {}).get("name") or root.name, local)}
        warnings = []
        for other, item in items.items():
            check_cancelled()
            if other == root:
                continue
            try:
                record = checkpoints.registered_installation(other, locks)
                refs = _references(other, item, record)
            except (InstallError, OSError, ValueError, KeyError) as error:
                if selection is not None:
                    raise
                warnings.append(f"{other} — {error}")
                continue
            installations[other] = (item.get("name") or other.name, refs)
        groups = [_group(root, path, identity, installations) for path, identity in candidates.items()]
        if selection is None:
            result = {"root": str(root), "environments": groups, "warnings": warnings,
                      "pinned": current.get("retention", {}).get("pinned", []) if current else []}
            if scan:
                usage = _scan(root, current, groups, emit, check_cancelled)
                if not warnings:
                    result["version_usage"] = usage
            return result

        review = _review(root, current, groups, selection, emit, check_cancelled)
        if not after_update and confirmation is None:
            return review
        if not after_update and confirmation != review["confirmation"]:
            raise InstallError("stale_cleanup", "Environment usage changed. Review the removal again.")
        check_cancelled()
        emit({"type": "progress", "title": "Removing Selected Versions and Unused Environments"})
        # Each checkpoint retirement has its own durable retry marker. If
        # interrupted, remaining versions stay valid and can be reselected.
        for key in selection.get("checkpoints", []):
            checkpoints.remove_locked(root, current, key, lambda path: str(path) in review["remove"])
        for group in groups:
            if group["id"] in selection.get("unused", []):
                path = plain_path(group["path"])
                if transactions.directory_identity(path) != candidates[path] or checkpoints.references_environment(root, current, path):
                    raise InstallError("stale_cleanup", "An environment changed during cleanup. Refresh environments and retry.")
                shutil.rmtree(path)
        return {"status": "succeeded", "versions_removed": len(review["versions"]),
                "environments_removed": len(review["remove"])}
