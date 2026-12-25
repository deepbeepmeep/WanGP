# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Move Avatar's data once, before WanGP indexes its dedicated workspaces."""
import json
import os
from pathlib import Path
import re
import stat
import tempfile

from tqdm import tqdm


_PENDING = ".migrating-from-avatar"
_TOOLS = re.compile(r"\bavatar_(say|show|listen|photos|table)\b")


def _update(path, rebase):
    """Only replace changed records. Session order depends on the original file times."""
    if not path.is_file() or path.is_symlink():
        return
    stat = path.stat()
    original = path.read_bytes()
    if b"avatar" not in original.lower():
        return
    changed = False

    def visit(value, key=""):
        nonlocal changed
        if isinstance(value, dict):
            return {k: visit(v, "tool_result" if k == "content" and value.get("role") == "tool" else k)
                    for k, v in value.items()}
        if isinstance(value, list):
            return [visit(v, key) for v in value]
        if not isinstance(value, str):
            return value
        if key in ("text", "content", "speech", "brief", "story", "personality"):
            return value
        if key == "path_key" and value.startswith(("app:", "preview:")):
            prefix, rest = value.split(":", 1)
            result = prefix + ":" + rebase(rest)
        else:
            result = rebase(value)
        if path.name == "context.json":
            # Keep the original dialogue intact. Only rename structured calls and
            # the tool instructions that Deepy sees when it resumes the session.
            if key == "plugin" and value == "avatar":
                result = "soulmancer"
            elif key in ("model_content", "note", "tool_result") or (key in ("name", "tool") and _TOOLS.fullmatch(value)):
                result = _TOOLS.sub(r"soulmancer_\1", result)
        changed |= result != value
        return result

    def record(raw):
        nonlocal changed
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError):
            # A journal can end with an incomplete line. Leave recovery to its reader.
            return raw
        changed = False
        data = visit(data)
        # The workspace provider recognizes automatic names after rebasing.
        # A prefix alone can belong to a custom label. Chat titles refresh on open.
        if not changed:
            return raw
        if path.suffix == ".jsonl":
            return json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n"
        return json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")

    updated = b"".join(map(record, original.splitlines(keepends=True))) if path.suffix == ".jsonl" else record(original)
    if updated != original:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            out.write(updated)
        try:
            os.utime(temp, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _empty_layout(folder):
    """Return only the empty directories the store creates on startup, or None if there is anything to keep."""
    def plain_directory(path):
        info = path.lstat()
        return stat.S_ISDIR(info.st_mode) and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT

    if not plain_directory(folder):
        return None
    children = list(folder.iterdir())
    for child in children:
        if child.name not in ("portraits", "voices", "sessions", "media") or not plain_directory(child) or any(child.iterdir()):
            return None
    return children


def migrate_data(settings_root, workspaces_root=None, *, report_conflict=False):
    old, new = settings_root / "avatar", settings_root / "soulmancer"
    marker = new / _PENDING
    if old.is_dir() and not marker.is_file():
        if new.exists():
            if old.samefile(new) or _empty_layout(old) is not None:
                return new
            empty = _empty_layout(new)
            if empty is None:
                # The two installations can have different recordings and workspaces with the same IDs.
                if report_conflict:
                    tqdm.write(f"[Soulmancer] Using {new}. Existing data in {old} was left untouched and will not appear in Soulmancer.")
                return new
            for child in empty:
                child.rmdir()
            new.rmdir()
        # The marker moves with the recordings. A restart can finish the metadata
        # changes after an interruption without ever duplicating the media.
        (old / _PENDING).touch()
        old.rename(new)
    if not marker.is_file():
        return new

    roots = {str(old.absolute()), str(old.resolve()), str(old)}
    if old.absolute().is_relative_to(Path.cwd()):
        roots.add(str(old.absolute().relative_to(Path.cwd())))
    roots = {os.path.normcase(p.replace("\\", "/")) for p in roots}

    def rebase(value):
        normalized = os.path.normcase(value.replace("\\", "/"))
        for root in roots:
            if normalized == root or normalized.startswith(root + os.sep):
                return value[:len(root) - len("avatar")] + "soulmancer" + value[len(root):]
        return value

    _update(new / "config.json", rebase)
    for session in (new / "sessions").glob("*"):
        if not session.is_dir() or session.is_symlink():
            continue
        for path in session.glob("*.json*"):
            if path.suffix in (".json", ".jsonl") and path.name != "cards.jsonl":
                _update(path, rebase)
        # Deepy keeps separate sessions for planning, performing and rewinds.
        for directory in (*session.glob("deepy*"), *session.glob("writing/*")):
            if directory.is_dir() and not directory.is_symlink():
                _update(directory / "context.json", rebase)
                _update(directory / "session.json", rebase)
    catalog = Path(workspaces_root) if workspaces_root else settings_root.parent / "workspaces"
    for directory in (catalog, catalog / "archives"):
        for path in directory.glob("*.json"):
            _update(path, rebase)
    marker.unlink()
    return new
