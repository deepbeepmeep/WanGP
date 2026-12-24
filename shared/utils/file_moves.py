# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Move completed files without replacing another writer's destination; write files whose replacement survives a crash."""
import os
import shutil
import tempfile
from pathlib import Path


def _move_on_volume(source, target):
    try:
        if os.name == "nt":
            source.rename(target)
            return True
        # POSIX rename can overwrite a file that appeared after the existence check.
        os.link(source, target)
    except FileExistsError:
        return False
    source.unlink()
    return True


def write_synced(path, data: bytes) -> None:
    """Writes the file and has the system put its bytes on disk before returning. A file renamed over another one (os.replace) is otherwise
    renamed at once but written later: a crash or a power loss in between leaves a file of the right size full of NUL bytes."""
    with open(path, "wb") as writer:
        writer.write(data)
        writer.flush()
        os.fsync(writer.fileno())


def move_file_if_absent(source: Path, target: Path) -> bool:
    """Return False on a name collision, leaving both entries intact."""
    if os.path.lexists(target):
        return False
    if source.stat().st_dev == target.parent.stat().st_dev:
        return _move_on_volume(source, target)

    # A separate volume needs a local copy before the complete file can be published.
    with tempfile.TemporaryDirectory(dir=target.parent) as work_dir:
        staged = Path(work_dir) / source.name
        shutil.copy2(source, staged)
        if not _move_on_volume(staged, target):
            return False
    source.unlink()
    return True
