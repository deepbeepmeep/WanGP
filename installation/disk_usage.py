# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Allocated file bytes and last-link savings for a set of disjoint directories."""

import os
import stat
import time

from .state import InstallError, plain_path


if os.name == "nt":
    import ctypes as ct
    from ctypes import wintypes as win

    class _FileStandardInfo(ct.Structure):
        _fields_ = [("allocation", ct.c_longlong), ("size", ct.c_longlong), ("links", win.DWORD),
                    ("pending", ct.c_ubyte), ("directory", ct.c_ubyte)]

    _kernel = ct.WinDLL("kernel32", use_last_error=True)
    _open = _kernel.CreateFileW
    _open.argtypes = [win.LPCWSTR, win.DWORD, win.DWORD, win.LPVOID, win.DWORD, win.DWORD, win.HANDLE]
    _open.restype = win.HANDLE
    _query = _kernel.GetFileInformationByHandleEx
    _query.argtypes = [win.HANDLE, ct.c_int, win.LPVOID, win.DWORD]
    _query.restype = win.BOOL
    _close = _kernel.CloseHandle
    _close.argtypes = [win.HANDLE]
    _close.restype = win.BOOL

    def _allocation(entry, info):
        # Metadata only, share read/write/delete, OPEN_EXISTING, OPEN_REPARSE_POINT.
        handle = _open(entry.path, 0, 7, None, 3, 0x00200000, None)
        if handle == win.HANDLE(-1).value:
            raise ct.WinError(ct.get_last_error())
        try:
            data = _FileStandardInfo()
            if not _query(handle, 1, ct.byref(data), ct.sizeof(data)):  # FileStandardInfo
                raise ct.WinError(ct.get_last_error())
            # Windows DirEntry.stat() can omit the file ID and link count.
            if data.links > 1:
                info = os.stat(entry.path, follow_symlinks=False)
            return data.allocation, data.links, (info.st_dev, info.st_ino)
        finally:
            _close(handle)
else:
    def _allocation(entry, info):
        return info.st_blocks * 512, info.st_nlink, (info.st_dev, info.st_ino)


def measure(paths, emit, check_cancelled, *, owners=None, savings=None):
    """Credit a checkpoint only when removing it alone would unlink every copy."""
    sizes, links = {}, {}
    freed = count = 0
    last = 0
    for path in paths:
        owner = owners.get(path) if owners else None
        plain_path(path)
        device = path.stat().st_dev
        sizes[path] = 0
        seen = set()
        stack = [path]
        while stack:
            check_cancelled()
            with os.scandir(stack.pop()) as entries:
                for entry in entries:
                    count += 1
                    if count % 256 == 1:
                        check_cancelled()
                        if time.monotonic() - last >= .3:
                            last = time.monotonic()
                            emit({"type": "progress", "title": "Checking Disk Usage",
                                  "message": f"{path.name} · {count:,} entries checked"})
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        if os.name != "nt" and info.st_dev != device:
                            raise InstallError("unsafe_path", f"Cannot clean an environment containing a mounted volume at {entry.path}")
                        stack.append(entry.path)
                    elif stat.S_ISREG(info.st_mode):
                        size, copies, identity = _allocation(entry, info)
                        if copies > 1:
                            count_seen, first_owner = links.get(identity, (0, owner))
                            exclusive = first_owner if first_owner == owner else None
                            links[identity] = count_seen + 1, exclusive
                            if identity not in seen:
                                seen.add(identity)
                                sizes[path] += size
                            if count_seen + 1 == copies:
                                freed += size
                                if exclusive is not None:
                                    savings[exclusive] += size
                        else:
                            sizes[path] += size
                            freed += size
                            if owner is not None:
                                savings[owner] += size
    return sizes, freed
