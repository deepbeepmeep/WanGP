# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Windows unbuffered I/O into sector-aligned parts of a caller's staging slot."""
import ctypes
from collections import deque
from ctypes import byref, c_size_t, c_ulong, c_void_p


class _Overlapped(ctypes.Structure):
    _fields_ = [('internal', c_size_t), ('internal_high', c_size_t), ('offset', c_ulong), ('offset_high', c_ulong), ('event', c_void_p)]


_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_event = _kernel.CreateEventW
_event.argtypes, _event.restype = [c_void_p, ctypes.c_int, ctypes.c_int, c_void_p], c_void_p
_close = _kernel.CloseHandle
_close.argtypes = [c_void_p]
_read = _kernel.ReadFile
_read.argtypes = [c_void_p, c_void_p, c_ulong, ctypes.POINTER(c_ulong), ctypes.POINTER(_Overlapped)]
_result = _kernel.GetOverlappedResult
_result.argtypes = [c_void_p, ctypes.POINTER(_Overlapped), ctypes.POINTER(c_ulong), ctypes.c_int]


def _submit(handle, op, dst, size):
    if not _read(handle, dst, size, None, byref(op)):
        error = ctypes.get_last_error()
        if error != 997:  # ERROR_IO_PENDING is a successful submission
            raise ctypes.WinError(error)


def _complete(handle, op):
    done = c_ulong()
    if not _result(handle, byref(op), byref(done), True):
        raise ctypes.WinError(ctypes.get_last_error())
    return done.value


def read(jobs, depth):
    """The handle can be shared across slots. Each outstanding operation needs its own event and offset.
    Drain even after a failure, before the caller can retry or reuse the destination."""
    pending = deque()

    def finish():
        handle, op, required = pending.popleft()
        try:
            if _complete(handle, op) < required:
                raise OSError("short overlapped checkpoint read")
        finally:
            _close(op.event)

    try:
        for handle, dst, position, size, required in jobs:
            if len(pending) == depth:
                finish()
            op = _Overlapped(0, 0, position & 0xFFFFFFFF, position >> 32, _event(None, True, False, None))
            if not op.event:
                raise ctypes.WinError(ctypes.get_last_error())
            pending.append((handle, op, required))
            try:
                _submit(handle, op, dst, size)
            except OSError:
                pending.pop()
                _close(op.event)
                raise
        while pending:
            finish()
    finally:
        while pending:
            try:
                finish()
            except OSError:
                pass  # keep the original failure
