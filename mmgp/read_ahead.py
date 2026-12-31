# Copyright (c) 2024-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read ahead of mapped weights that a drive must read, before copies that split them across threads: cold_ranges finds them,
prefetch_ranges reads them with large requests, read_later on a thread of its own while other blocks are copied (ahead_bytes: how far).
Then the reads of the weights from their checkpoint files themselves, by the drive (direct) or through the file cache (buffered), and the
modes that choose between them. Windows and Linux each have their system calls behind the same functions."""
import atexit
import ctypes
import itertools
import json
import mmap
import os
import platform
import random
import re
import string
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from tqdm import tqdm

_random = random.Random()  # its own: draws from the global generator would change the seeds a program draws after them
_LINUX = sys.platform.startswith("linux")


MAX_RANGES = 128  # ranges per prefetch call, and per pinning batch
COLD_SEGMENT = 16 * 2**20  # cold_ranges checks one page of each segment of this size
SEGMENT_SAMPLES = 8  # pages drawn per segment by disk_runs, one per eighth: a segment is in RAM only if they all are
VERIFY_SEGMENTS = 8  # disk_runs: once the drive read a page, a page is touched again every this many segments (128 MiB): what follows may be in the file cache
COLD_TOUCH_NS = 40_000  # a first touch slower than this was read from a drive (soft faults: a few microseconds)
COLD_PIECE = 64 * 2**20  # cold copies read ahead one piece of this size at a time
READ_LATER_PIECE = 256 * 2**20  # read_later's requests: on a 5 GB/s NVMe drive, one 512 MB prefetch read at 6.6 GB/s, 64 MB ones in sequence at 4.6 GB/s
READ_AHEAD_SECONDS = 0.5  # blocks read ahead of their copies: what the drive reads in this time (ahead_bytes)
PROBE_REQUEST = 8 * 2**20  # the drive's speed: unbuffered reads of this size (4.8-5.1 GB/s on that drive, 2.3-2.7 GB/s with 1 MiB reads),
PROBE_DEPTH = 4  # this many at a time,
PROBE_BYTES = 512 * 2**20  # over this much of a checkpoint
PROBE_SECONDS = 0.5  # or for this long on a slow drive


class _Range(ctypes.Structure):
    _fields_ = [('address', ctypes.c_void_p), ('size', ctypes.c_size_t)]


def _windows_prefetch():
    if sys.platform != 'win32':
        return None
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    try:
        hint = kernel.PrefetchVirtualMemory
    except AttributeError:
        return None
    hint.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(_Range), ctypes.c_ulong]
    hint.restype = ctypes.c_int
    def prefetch(ranges):
        array = (_Range * len(ranges))(*(_Range(address, size) for address, size in ranges))
        if not hint(ctypes.c_void_p(-1), len(array), array, 0):
            raise ctypes.WinError(ctypes.get_last_error())
    return prefetch


class _WorkingSetEntry(ctypes.Structure):
    _fields_ = [('address', ctypes.c_void_p), ('attributes', ctypes.c_size_t)]


def _windows_cold_hints():
    # resident: in this process' working set (QueryWorkingSetEx). A page outside it may still be in RAM (standby list, e.g. read by an
    # earlier process): on_disk touches a byte of the first and last such pages, a soft fault takes a few microseconds, a read from a drive
    # 100 us and more, so that a prefetch is only asked for data that a drive must read (on standby pages it costs 40 us per MB for nothing)
    prefetch = _windows_prefetch()
    if prefetch is None:
        return None
    query = ctypes.WinDLL('kernel32', use_last_error=True).K32QueryWorkingSetEx
    query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    query.restype = ctypes.c_int
    def resident(addresses):
        entries = (_WorkingSetEntry * len(addresses))(*(_WorkingSetEntry(address, 0) for address in addresses))
        if not query(ctypes.c_void_p(-1), entries, ctypes.sizeof(entries)):
            raise ctypes.WinError(ctypes.get_last_error())
        return [entry.attributes & 1 for entry in entries]
    def on_disk(addresses):
        for address in addresses:
            start = time.perf_counter_ns()
            ctypes.c_char.from_address(address).value
            if time.perf_counter_ns() - start > COLD_TOUCH_NS:
                return True
        return False
    return resident, prefetch, on_disk


def _linux_cold_hints():
    # resident: in the page cache (mincore on the mapped file), whatever process read it: Linux counts those pages as available, and a
    # page outside it is on a drive (on_disk: always). For a file that this user neither owns nor may write, the kernel answers "in RAM"
    # for every page (register_view leaves such files out). No prefetch: the copies from a mapping keep the kernel's own read-around
    # (asking for the ranges with madvise first read a real drive at 3.6 GB/s against 5.6 GB/s for the faults alone, 8 MiB of read-ahead)
    libc = ctypes.CDLL(None, use_errno=True)
    mincore = libc.mincore
    mincore.argtypes, mincore.restype = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)], ctypes.c_int
    page = mmap.PAGESIZE
    def resident(addresses):
        flag, found = ctypes.c_ubyte(), []
        for address in addresses:
            if mincore(address // page * page, page, ctypes.byref(flag)):
                raise OSError(ctypes.get_errno(), f"mincore: {os.strerror(ctypes.get_errno())}")
            found.append(flag.value & 1)
        return found
    return resident, lambda ranges: None, lambda addresses: True


_cold_hints = None  # (resident, prefetch, on_disk) of this system, False when it has none or after an error

# Windows: threads faulting in the same mapped file read it 64 KiB at a time, ten times slower than one sequential reader on a hard disk and
# twice on an NVMe drive, which made the weights that RAM cannot keep (a model larger than the RAM left to it) slow to stage at each step.
# Copies split across threads first read what a drive must read with prefetch_ranges (large requests), then the threads copy from RAM. Where
# RAM is short, the copy follows the prefetch closely (pieces of COLD_PIECE): data read too far ahead would lose its pages before being copied.
# Linux reads around each fault (several hundred KiB per request with the same three threads) and keeps its own behavior for the copies from a
# mapping: cold_ranges finds nothing there, prefetch_ranges and read_later do nothing. Its hints only tell what is in the page cache (disk_runs),
# for the weights read from their file itself (direct and buffered reads, below).


def _hints():
    global _cold_hints
    if _cold_hints is None:
        _cold_hints = (_windows_cold_hints() if sys.platform == 'win32' else _linux_cold_hints() if _LINUX and not _direct_off else None) or False
    return _cold_hints


def _disable(error):  # an optional hint: the copies remain valid without it
    global _cold_hints
    _cold_hints = False
    tqdm.write(f"[MMGP] Prefetch of the weights not in RAM disabled after an error of the system: {error}")


def cold_ranges(ranges):
    """The parts of ranges ((address, byte count), in copy order) that a drive must read, as page-aligned [start, end] lists: empty when all
    of them are in RAM or the system offers no hints. Costs a query of one page per COLD_SEGMENT, and one first touch when some are not
    in the working set (Windows)."""
    hints = not _LINUX and _hints()
    if not hints:
        return []
    page = mmap.PAGESIZE
    segments = []
    for address, size in ranges:
        start, end = address // page * page, address + size
        for segment in range(start, end, COLD_SEGMENT):
            segments.append((segment, min(end, segment + COLD_SEGMENT)))
    if not segments:
        return []
    resident, _, on_disk = hints
    try:
        cold = []
        for (start, end), present in zip(segments, resident([start for start, _ in segments])):
            if present:
                continue
            end = (end + page - 1) // page * page
            if cold and start <= cold[-1][1]:
                cold[-1][1] = max(cold[-1][1], end)
            else:
                cold.append([start, end])
        return cold if cold and on_disk({cold[0][0], cold[-1][1] - page}) else []
    except OSError as error:
        _disable(error)
        return []


def resident_bytes(ranges, *, segment=COLD_SEGMENT):
    """About how many bytes of ranges ([start, end] address pairs of mapped weights) are in this process' working set: RAM counted as used,
    not as available, that the system takes back like the file cache. Sample inside each segment: the first page can be resident just
    because the neighboring expert was copied to VRAM. Zero without the system's hints, and
    elsewhere than on Windows: the available RAM already counts the pages of mapped files."""
    if sys.platform != "win32":
        return 0
    hints = _hints()
    if not hints:
        return 0
    segments = ((start, min(end, start + segment)) for first, end in ranges for start in range(first, end, segment))
    total = 0
    try:
        while batch := list(itertools.islice(segments, 32768)):
            flags = hints[0]([(start + end) // 2 for start, end in batch])
            total += sum(end - start for (start, end), present in zip(batch, flags) if present)
        return total
    except OSError as error:
        _disable(error)
        return 0


def ram_short():
    """Whether the pages of mapped weights should leave the working set: the available RAM is under the floor of the pinned pool. Elsewhere than on Windows the available RAM already counts them."""
    if sys.platform != "win32":
        return False
    import psutil
    from . import offload
    return psutil.virtual_memory().available < offload.POOL_RAM_FLOOR


def drop_behind(ranges):
    """Mapped weights (address, byte count) just copied elsewhere and not read again soon, when RAM is short: their pages go from the working set to the standby list, available to the system and to the next read without
    the drive. Without this they stay, counted as used, until Windows trims the working set, recent pages included. About 75 ms per GiB, on the thread that copied them.
    On a GPU sharing the system's memory they go at once: their copies in VRAM are the same chips, the pages kept would hold the RAM twice."""
    from . import runtime
    if ram_short() or sys.platform == "win32" and runtime.shared_memory():
        from . import offload
        offload._drop_mapped_pages(offload._mapped_pages(ranges))


def prefetch_ranges(ranges):
    """Reads ranges ([start, end] address pairs) into RAM with large requests."""
    hints = not _LINUX and _hints()
    if not hints or not ranges:
        return
    page = mmap.PAGESIZE
    ranges = [(start // page * page, (end + page - 1) // page * page) for start, end in ranges]
    try:
        for index in range(0, len(ranges), MAX_RANGES):
            hints[1]([(start, end - start) for start, end in ranges[index:index + MAX_RANGES]])
    except OSError as error:
        _disable(error)


# Blocks loaded one after another (a shared-memory GPU's blocks reaching VRAM at their first run) are read by 16 MB staging chunks, each
# read then copied: the drive waits during each copy and gets one request at a time (2 GB/s from a 5 GB/s NVMe drive). read_later reads the
# blocks after the next one on a thread of its own, in large requests, while the blocks before them are copied: their pages wait on the
# standby list, available RAM, and the copies take them without the drive. How far ahead follows the drive: what it reads in
# READ_AHEAD_SECONDS, measured once per volume of this PC and kept in ~/.triton/autotune/mmgp_drive_speed.json

_SPEED_PATH = Path.home() / ".triton" / "autotune" / "mmgp_drive_speed.json"
_SPEED_VERSION = 3  # 3: the direct reads probe no longer runs beside a load's reads ahead, on weights they had brought to RAM (_probe_gain)
_speeds = None  # volume name -> {"drive": letter, "bytes_per_second": speed, and the direct reads probe's "direct" (bool), "direct_bytes_per_second",
# "mapped_bytes_per_second"}, False when its measure failed in this session; None until loaded
_devices = {}  # NT device name (\Device\HarddiskVolume3) -> drive letter (C:)
_reader = None  # the thread of read_later
_reads = {}  # owner -> its reads not done, the ones not started dropped by cancel_reads
_reads_lock = threading.Lock()  # read_later is called by the threads that run models (a generation, Deepy's worker)


def _windows_volumes():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    mapped_name, dos_device, volume_name = kernel.K32GetMappedFileNameW, kernel.QueryDosDeviceW, kernel.GetVolumeNameForVolumeMountPointW
    mapped_name.argtypes, mapped_name.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong], ctypes.c_ulong
    dos_device.argtypes, dos_device.restype = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_ulong], ctypes.c_ulong
    volume_name.argtypes, volume_name.restype = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_ulong], ctypes.c_int
    return mapped_name, dos_device, volume_name


_linux_drives = {}  # checkpoint path -> (name of its drive, mount point, path)


def _linux_drive(path):
    # (name of its drive, mount point, path) of a checkpoint file: the mount that holds it (the longest mount point of the mount table that
    # is a parent of it, the last one mounted there) names the drive in the messages, and with its device in the measures kept from a
    # session to the next
    found = _linux_drives.get(path)
    if found is None:
        mount, device = "/", ""
        try:
            with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as table:
                for line in table:
                    fields = [re.sub(r"\\([0-7]{3})", lambda code: chr(int(code.group(1), 8)), field) for field in line.split()]  # a space is written \040
                    if (path == fields[4] or path.startswith(fields[4].rstrip("/") + "/")) and len(fields[4]) >= len(mount):
                        mount, device = fields[4], fields[fields.index("-") + 2]
        except (OSError, ValueError, IndexError):
            return None
        found = _linux_drives[path] = (f"linux:{device}:{mount}", mount, path)
    return found


def _linux_drive_of(address):
    view = _view_of(address, 1)  # of a registered view
    return None if view is None else _linux_drive(view[2])


def _drive_of(address):
    """(volume name, drive letter, file path) of the checkpoint file mapped at address, None when it is not a mapped file of a lettered drive.
    Linux: (a name of its mount point, the mount point, file path) of a registered view."""
    if _LINUX:
        return _linux_drive_of(address)
    mapped_name, dos_device, volume_name = _windows_volumes()
    buffer = ctypes.create_unicode_buffer(1024)
    if not mapped_name(ctypes.c_void_p(-1), ctypes.c_void_p(address), buffer, 1024):
        return None
    name = buffer.value
    for attempt in range(2):
        for device, letter in _devices.items():
            if name.startswith(device + "\\"):
                if not volume_name(letter + "\\", buffer, 1024):
                    return None
                return buffer.value, letter, letter + name[len(device):]
        if attempt == 0:  # the drives, read again for one mounted since
            for letter in string.ascii_uppercase:
                if dos_device(letter + ":", buffer, 1024):
                    _devices[buffer.value] = letter + ":"
    return None


def _linux_measure(path):
    size = Path(path).stat().st_size // PROBE_REQUEST * PROBE_REQUEST
    if size < PROBE_REQUEST * PROBE_DEPTH:
        return None
    offsets, read, errors, lock, deadline = iter(range(0, min(size, PROBE_BYTES), PROBE_REQUEST)), [0], [], threading.Lock(), time.perf_counter() + PROBE_SECONDS

    def reads():
        try:
            file = os.open(path, os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
        except OSError as error:
            errors.append(error)
            return
        buffer = mmap.mmap(-1, PROBE_REQUEST)  # aligned on a page, as unbuffered reads need
        try:
            while time.perf_counter() < deadline:
                with lock:
                    offset = next(offsets, None)
                if offset is None:
                    return
                done = os.preadv(file, [buffer], offset)
                with lock:
                    read[0] += done
        except OSError as error:
            errors.append(error)
        finally:
            os.close(file)
            buffer.close()
    threads = [threading.Thread(target=reads) for _ in range(PROBE_DEPTH)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return read[0] / (time.perf_counter() - started)


def _measure(path):
    # sequential reads of the drive itself (unbuffered: whatever the file cache holds), PROBE_DEPTH at a time on threads with handles of their own
    if _LINUX:
        return _linux_measure(path)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.restype, kernel.CreateFileW.argtypes = ctypes.c_void_p, [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    kernel.VirtualAlloc.restype, kernel.VirtualAlloc.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
    kernel.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]

    class Overlapped(ctypes.Structure):  # its offsets give each read's position
        _fields_ = [('internal', ctypes.c_size_t), ('internal_high', ctypes.c_size_t), ('offset', ctypes.c_ulong), ('offset_high', ctypes.c_ulong), ('event', ctypes.c_void_p)]

    size = Path(path).stat().st_size // PROBE_REQUEST * PROBE_REQUEST
    if size < PROBE_REQUEST * PROBE_DEPTH:
        return None
    invalid = ctypes.c_void_p(-1).value
    offsets, read, errors, lock = iter(range(0, min(size, PROBE_BYTES), PROBE_REQUEST)), [0], [], threading.Lock()
    handles = [kernel.CreateFileW(path, 0x80000000, 7, None, 3, 0x20000000, None) for _ in range(PROBE_DEPTH)]  # read, shared, existing, no buffering
    buffers = [kernel.VirtualAlloc(None, PROBE_REQUEST, 0x3000, 4) for _ in range(PROBE_DEPTH)]
    try:
        if any(handle in (None, invalid) for handle in handles) or not all(buffers):
            raise ctypes.WinError(ctypes.get_last_error())
        deadline = time.perf_counter() + PROBE_SECONDS

        def reads(handle, buffer):
            done = ctypes.c_ulong()
            while time.perf_counter() < deadline:
                with lock:
                    offset = next(offsets, None)
                if offset is None:
                    return
                if not kernel.ReadFile(handle, buffer, PROBE_REQUEST, ctypes.byref(done), ctypes.byref(Overlapped(0, 0, offset & 0xFFFFFFFF, offset >> 32, None))):
                    errors.append(ctypes.WinError(ctypes.get_last_error()))
                    return
                with lock:
                    read[0] += done.value
        threads = [threading.Thread(target=reads, args=pair) for pair in zip(handles, buffers)]
        started = time.perf_counter()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return read[0] / (time.perf_counter() - started)
    finally:
        for handle in handles:
            if handle not in (None, invalid):
                kernel.CloseHandle(handle)
        for buffer in buffers:
            if buffer:
                kernel.VirtualFree(buffer, 0, 0x8000)


def drive_speed(address):
    """Bytes per second that the drive of the checkpoint mapped at address reads in large sequential requests: measured once per volume of
    this PC (at most PROBE_SECONDS, on the calling thread) and kept in ~/.triton/autotune/mmgp_drive_speed.json. None when address is not
    in a checkpoint file of a lettered drive, or its drive could not be measured."""
    speeds = _load_speeds()
    drive = _drive_of(address)
    if drive is None:
        return None
    volume, letter, path = drive
    known = speeds.get(volume)
    if known is None or known and "bytes_per_second" not in known:  # not measured yet (the direct reads probe may have its own entry)
        started = time.time()
        try:
            speed = _measure(path)
        except OSError as error:
            tqdm.write(f"[MMGP] The read speed of drive {letter} could not be measured, its weights are not read ahead of their copies: {error}")
            speed = None
        if speed is None:
            if not known:
                speeds[volume] = False
            return None
        known = speeds[volume] = {**(known or {}), "drive": letter, "bytes_per_second": speed}
        _save_speeds(letter)
        tqdm.write(f"[MMGP] Drive {letter} reads {speed / 1e9:.1f} GB/s in large requests (measured once in {time.time() - started:.2f} s): "
                   f"weights read ahead of their copies up to {speed * READ_AHEAD_SECONDS / 2**20:.0f} MB")
    return known["bytes_per_second"] if known else None


def ahead_bytes(address):
    """How much of the weights mapped from the checkpoint at address to read ahead of their copies (read_later): what its drive reads in
    READ_AHEAD_SECONDS. 0 without the system's hints, where RAM is short (pages read too early would leave RAM before their copies) or
    when its drive is unknown."""
    if _LINUX or not _hints() or ram_short():
        return 0
    speed = drive_speed(address)
    return 0 if speed is None else int(speed * READ_AHEAD_SECONDS)


def _read(ranges):
    if ram_short():
        return
    for start, end in cold_ranges([(start, end - start) for start, end in ranges]):
        for piece in range(start, end, READ_LATER_PIECE):
            prefetch_ranges([(piece, min(end, piece + READ_LATER_PIECE))])


def read_later(ranges, owner=None):
    """Reads ranges ([start, end] address pairs of mapped weights) on read_ahead's thread, after the reads asked before, in large requests:
    the parts in RAM already are skipped. owner: who cancels them (cancel_reads)."""
    global _reader
    if _LINUX or not _hints() or not ranges:
        return
    with _reads_lock:
        if _reader is None:
            _reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_read_ahead")
        reads = _reads.setdefault(owner, [])
        reads[:] = [future for future in reads if not future.done()]
        reads.append(_reader.submit(_read, ranges))


def cancel_reads(owner=None, wait=False):
    """The reads of owner (read_later) not started yet are dropped (their blocks no longer come next); wait: and its read in progress is
    waited for (before the views it reads are closed)."""
    with _reads_lock:
        reads = _reads.pop(owner, [])
        for future in reads:
            future.cancel()
    if wait:
        for future in reads:
            if not future.cancelled():
                future.result()


class Ahead:
    """Read ahead of a sequence of items copied in order (experts, batches of experts): before item index is copied, at(index) asks
    read_later for the items after it, up to ahead_bytes beyond it, by groups of READ_LATER_PIECE; topped up once half of it was copied.
    spans(i): the (address, bytes) of item i; sizes: their bytes; owner: as for read_later."""

    def __init__(self, count, spans, sizes, owner):
        self.count, self.spans, self.owner, self.asked, self.budget = count, spans, owner, 0, None
        self.ends = [0, *itertools.accumulate(sizes)]  # ends[i]: the bytes of the items before item i

    def _send(self, spans):
        from .offload import _mapped_pages
        read_later(_mapped_pages(spans), self.owner)

    def at(self, index):
        if self.budget is None:
            first = next((span for item in range(index, self.count) for span in self.spans(item)), None)
            self.budget = 0 if first is None else ahead_bytes(first[0])
        self.asked = max(self.asked, index + 1)
        if self.budget <= 0 or self.ends[self.asked] - self.ends[index + 1] > self.budget // 2:
            return
        group, start = [], self.ends[self.asked]
        while self.asked < self.count and self.ends[self.asked] - self.ends[index + 1] < self.budget:
            group += self.spans(self.asked)
            self.asked += 1
            if self.ends[self.asked] - start >= READ_LATER_PIECE:
                self._send(group)
                group, start = [], self.ends[self.asked]
        if group:
            self._send(group)


# Direct reads: weights mapped from a checkpoint and not in RAM are read by the drive straight into the locked staging slots,
# unbuffered: no page of the file cache, no CPU copy and no fault per 4 KB page. On Windows, 5.1-5.3 GB/s from a 5 GB/s NVMe drive with
# 64 MB slots (4.2 GB/s with 16 MB ones), against 2.5-2.8 GB/s for the mapped copy (3.5 GB/s with read_later). The views of the
# checkpoints mapped read-only are registered (register_view): their file and offset. An unbuffered read covers whole sectors: the data
# lands at an address whose sector-aligned start is the read's, the bytes before and after it in its sectors written too.
# Linux: the same reads with O_DIRECT, where the file system of the checkpoint takes them (_takes_direct: not a network or virtual one, in
# which case its weights go through the page cache as before). What differs from Windows is the memory accounting, not the reads: the
# pages of a mapped file are reclaimed by the kernel like the rest of the page cache and already count as available (no working set to
# keep them out of: resident_bytes is 0, drop_behind does nothing, a weight in RAM is copied from its mapping whatever the mode).

DIRECT_MIN = 4 * 2**20  # tensors read directly: this size or more
DIRECT_CHUNK = 64 * 2**20 - 2 * 4096  # data per slot read directly (the slot: 64 MB with a sector before and after)
DIRECT_PART = 16 * 2**20  # a read is split into parts of this size, read at the same time
MIXED_PART = 1 << 20  # Windows: buffered requests sharing a file with direct I/O
DIRECT_DEPTH = 4  # by this many threads, each with its handles
SECTOR = 4096  # the alignment of unbuffered reads (sectors of 512 or 4096 bytes)

_views = []  # (address, end, path, file offset) of the registered views, by address
_views_lock = threading.Lock()
_handles = {}  # (thread id or shared role, path, buffered) -> file handle
_direct_drives = {}  # path -> (volume, letter) for Windows Auto reads approved by direct_gain
_direct_plans = {}  # volume -> (part bytes, queue depth), or None for synchronous reads
_plan_lock = threading.Lock()
_PLAN_KEY = "overlapped_v1"
_CANDIDATES = ((16 * 2**20, 4), (32 * 2**20, 4), (64 * 2**20, 4), (16 * 2**20, 8))
_stream_plans = {}
_stream_reader = threading.local()
_STREAM_WINDOW = 768 << 20
_stream_reads = sys.platform == "win32" and os.environ.get("MMGP_STREAM_READS", "1") == "1"
_native_cache = sys.platform == "win32" and os.environ.get("MMGP_MMAP_BACKEND", "").strip().lower() == "cpp"
# Several expert batches can be in flight. A cached read must not queue behind a whole batch of direct requests.
# Executors start their threads on first submission. Keep one stable set of per-thread file handles for each path.
_direct_pool = ThreadPoolExecutor(max_workers=DIRECT_DEPTH, thread_name_prefix="mmgp_direct_read")
_cached_pool = ThreadPoolExecutor(max_workers=DIRECT_DEPTH, thread_name_prefix="mmgp_cached_read")
_active_direct = {}  # resolved checkpoint path -> concurrent Auto batches, including the native row reader
_active_lock = threading.Lock()
_env_mode = os.environ.get("MMGP_DIRECT_READS", "").strip().lower()
# Linux: on x86-64, where it was validated; elsewhere (ARM: the GPUs sharing the system's memory, DGX Spark, Jetson) only when MMGP_DIRECT_READS asks for a mode
_direct_off = not (sys.platform == "win32" or _LINUX and hasattr(os, "O_DIRECT") and hasattr(os, "preadv")
                   and (platform.machine().lower() in ("x86_64", "amd64") or _env_mode in ("auto_cache", "auto_direct", "always")))
_no_direct = {}  # Linux: mount point -> whether its file system refused an unbuffered read
_untold = set()  # Linux: the folders of checkpoints whose pages in RAM the kernel does not tell and the mounts without a file cache that a message named
_cacheless = {}  # Linux: mount point -> whether its file system keeps nothing of a file read in the page cache

# Where direct reads are used. On a GPU sharing the system's memory, everywhere: a weight in VRAM is already in RAM, a file cache copy would
# hold it twice. Elsewhere the callers decide, weight by weight (offload._reads_drive):
# The two automatic modes share this: of the weights with no reserved RAM behind them, those the file cache can keep until their next read
#   (the next pass of a streamed block, the next load of what stays in VRAM) are read through it, which leaves them there; the others are
#   read by the drive at each use and never enter the cache, which then keeps the first ones (offload._plan_cached). A drive is used directly
#   only when it reads clearly faster so than through the file cache (DIRECT_GAIN, probed once per drive: direct_gain).
# "auto_direct" (direct first): what reserved RAM keeps (pinned buffers, pinned pool entries) is read by the drive straight into it: the
#   fastest first load, and no second copy in the file cache; loaded again after a release (another model took its reserved RAM, the
#   program started again), it is read by the drive again.
# "auto_cache" (cache first, the default): what reserved RAM keeps is read through the file cache as well while the
#   RAM can keep it there beside its locked copy (set_cache_kept), so that a later load finds it in RAM as with direct reads off; by the
#   drive itself only where the RAM cannot.
# "always": every weight not in RAM is read by its drive, every drive; "off": none.
# The environment variable MMGP_DIRECT_READS (one of these names) takes precedence over set_direct_mode.
#
# Buffered reads (read_cached): where direct reads are in use, the weights read through the file cache are read by ordinary file reads
# rather than copied from their mapping. What the cache holds is copied from it, what it does not hold is read by the drive into it, where
# it stays, and nothing enters this process' working set: a copy from the mapping costs a soft fault per page, then pages that count as
# used until the system trims them (with the older pages of every program, private ones included, which go to the page file). Measured on
# a 6.4 GiB checkpoint: in the cache, 13-17 GB/s on 3 threads against 8 GB/s for its first copy from the mapping; not in it, 2.7 GB/s
# against 1.3-1.6 GB/s for the mapping read ahead. The mapping stays the fastest source of pages already in the working set (24 GB/s): the
# callers keep it for the blocks read again at every pass (offload._mapped).
DIRECT_MODES = ("auto_cache", "auto_direct", "always", "off")
_MODES = {"auto_cache": ("auto", True), "auto_direct": ("auto", False), "always": ("always", False), "off": ("off", False)}  # name -> (mode, cache first)
CACHED_MIN = 2**16  # buffered reads: this size or more (smaller weights stay memory copies from the mapping)
_mapped_copies = os.environ.get("MMGP_NO_MMAP_READS", "0").strip() in ("", "0")
_cached_off = False
DIRECT_GAIN = 1.1  # auto: weights without a plan for the file cache are read directly from a drive that reads this much faster so than through it (none today)
DIRECT_TIE = float(os.environ.get("MMGP_DIRECT_TIE", "0.75"))  # (the variable: a comparison switch, 99 = through the file cache as before) auto: what the plan does not keep in the file cache (offload._plan_cached: the weights going to VRAM that it cannot keep until their next
# read, those reserved RAM keeps and it cannot keep as well) is read directly unless its drive reads less than this share of its buffered speed that way:
# through the cache it would only push out what the plan keeps there, whatever the speeds
DIRECT_PROBE_BYTES = 2 * 2**30  # the probe of a drive: up to this much read, half each way,
DIRECT_PROBE_SECONDS = 0.5  # or for about twice this long on a slow drive
DIRECT_PROBE_CALL = 128 * 2**20  # the pieces the two ways take in turn
_direct_mode, _cache_first = _MODES.get(_env_mode, ("auto", True))  # auto, always or off; of auto: cache first or direct first
_cache_kept, _kept_spans = {}, []  # cache first: owner -> the (start, end) spans of weights that reserved RAM keeps and the file cache can keep too; all of them, by address
_gains = {}  # volume name -> whether its drive is read directly (auto), this session; (volume, path) -> False: no part of path out of RAM to probe
_probe_lock = threading.Lock()


def set_direct_mode(mode):
    """One of DIRECT_MODES (see above): the names "auto" and "on" of earlier versions meant other things and are refused. MMGP_DIRECT_READS,
    when set to one of them, takes precedence."""
    global _direct_mode, _cache_first
    mode = str(mode).strip().lower()
    if mode not in _MODES:
        raise ValueError(f"direct reads mode must be one of {DIRECT_MODES}, not {mode!r}")
    if _env_mode not in _MODES:
        _direct_mode, _cache_first = _MODES[mode]


def direct_mode():
    """auto (either automatic mode), always or off."""
    return "off" if _direct_off else _direct_mode


def cache_first():
    """Whether the automatic mode in use keeps in the file cache what reserved RAM keeps too (auto_cache) rather than read it by the drive (auto_direct)."""
    return _cache_first and direct_mode() == "auto"


def set_cache_kept(owner, spans):
    """Cache first: the (start, end) spans of owner's weights that reserved RAM keeps and that the file cache can keep beside it (the
    plan of offload._plan_cached): direct_source answers None for them, so that every read of theirs goes through the file cache."""
    with _views_lock:
        if spans:
            _cache_kept[owner] = sorted(spans)
        else:
            _cache_kept.pop(owner, None)
        _merge_kept()


def _merge_kept():
    # all the owners' spans as one sorted list of spans apart from each other, which _cache_keeps searches: a block's range of pages may
    # hold a small tensor of another block (the small modules kept with the base), whose own span would hide the rest of the range
    global _kept_spans
    merged = []
    for start, end in sorted(span for kept in _cache_kept.values() for span in kept):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    _kept_spans = merged


def _cache_keeps(address):
    import bisect
    spans = _kept_spans
    index = bisect.bisect_right(spans, (address, float("inf"))) - 1
    return index >= 0 and address < spans[index][1]


def set_mapped_copies(allowed):
    """False (a test switch, as MMGP_NO_MMAP_READS=1): no weight of a registered view is copied from its mapping any more, whatever the
    direct reads mode: all are read through the file cache (buffered reads) or by their drive, so that the working set holds none."""
    global _mapped_copies
    _mapped_copies = bool(allowed)


def mapped_copies():
    return _mapped_copies


def warm_mapped():
    """Linux: what is in RAM of a mapped checkpoint is copied from its mapping whatever the mode (it sits in the page cache, which the
    mapping reads, and no working set grows with it); only what a drive must read is read from the file. Not with the test switch."""
    return _LINUX and _mapped_copies


def cached_reads():
    """Whether the weights read through the file cache are read by buffered reads rather than copied from their mapping: where direct reads
    are in use (not off; a GPU sharing the system's memory keeps its copies, whose pages it drops at once), or everywhere with the test
    switch (set_mapped_copies)."""
    if _direct_off or _cached_off:
        return False
    if not _mapped_copies:
        return True
    from . import runtime
    return _direct_mode != "off" and not runtime.shared_memory()


def _view_of(address, nbytes):
    import bisect
    with _views_lock:
        index = bisect.bisect_right(_views, (address, float("inf"))) - 1
        return _views[index] if index >= 0 and address + nbytes <= _views[index][1] else None


def file_source(address, nbytes):
    """(path, file offset) of nbytes at address when they lie in a registered view and are worth a buffered read (CACHED_MIN; any size with
    the test switch that forbids mapped copies), else None."""
    if _direct_off or nbytes < (CACHED_MIN if _mapped_copies else 1):
        return None
    view = _view_of(address, nbytes)
    return None if view is None else (view[2], view[3] + address - view[0])


def _linux_tells(path):
    # the kernel tells which pages of a mapped file are in RAM only to the file's owner and to who may write it (to the others it answers
    # "all of them": no weight would ever be found to read from the drive): the views of the other files are not registered, and their
    # weights are copied from the mapping as with direct reads off
    try:
        user = os.geteuid()
        if user == 0 or os.stat(path).st_uid == user or os.access(path, os.W_OK):
            return True
    except OSError:
        return False
    folder = os.path.dirname(path)
    if folder not in _untold and _direct_mode != "off":
        _untold.add(folder)
        tqdm.write(f"[MMGP] Direct reads are not used for the checkpoints of {folder}: Linux tells which of their weights are in RAM only for files that this user owns or may write")
    return False


def _linux_caches(address, path, file_offset):
    # whether the file system of a view's file keeps what is read of it in the page cache, tried once per mount: its first page read through
    # the cache must then be in RAM. Some keep nothing (9p as WSL mounts the drives of Windows, network and virtual ones mounted without a
    # cache): every weight would look out of RAM for ever and be read from the file at each pass, where a mapping keeps the pages it has
    # read. Their views are not registered: their weights are copied from the mapping as with direct reads off
    hints, drive = _hints(), _linux_drive(path)
    if not hints or drive is None:
        return False
    mount = drive[1]
    cacheless = _cacheless.get(mount)
    if cacheless is None:
        try:
            file = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
            try:
                os.pread(file, mmap.PAGESIZE, file_offset)
            finally:
                os.close(file)
            cacheless = _cacheless[mount] = not hints[0]([address])[0]
        except OSError:
            return False
    if cacheless and mount not in _untold and _direct_mode != "off":
        _untold.add(mount)
        tqdm.write(f"[MMGP] The file system of {mount} keeps nothing of the files read in the file cache: the weights of its checkpoints are copied from their mapping, as with direct reads off")
    return not cacheless


def _takes_direct(view):
    # Linux: whether the file system of a view's file takes unbuffered reads (some network and virtual ones refuse them, tmpfs on older
    # kernels): one sector read once per mount; the weights of one that refuses are read through the file cache
    drive = _linux_drive(view[2])
    if drive is None:
        return False
    mount = drive[1]
    refused = _no_direct.get(mount)
    if refused is None:
        with _probe_lock:
            refused = _no_direct.get(mount)
            if refused is None:
                try:
                    file = os.open(view[2], os.O_RDONLY | os.O_DIRECT | os.O_CLOEXEC)
                    try:
                        with mmap.mmap(-1, SECTOR) as sector:
                            os.preadv(file, [sector], 0)
                    finally:
                        os.close(file)
                    refused = False
                except OSError as error:
                    refused = True
                    tqdm.write(f"[MMGP] The file system of {mount} does not take direct reads, its weights are read through the file cache: {error}")
                _no_direct[mount] = refused
    return not refused


def register_view(address, size, path, file_offset):
    """A read-only view of a checkpoint file (the bytes of path from file_offset at address): its weights may be read directly (where and by
    which uses: see DIRECT_MODES)."""
    if _direct_off:
        return
    path = str(Path(path).resolve())
    if _LINUX and not (_linux_tells(path) and _linux_caches(address, path, file_offset)):
        return
    import bisect
    with _views_lock:
        _views[:] = [view for view in _views if view[1] <= address or view[0] >= address + size]  # a view whose address was reused
        bisect.insort(_views, (address, address + size, path, file_offset))


def unregister_view(address):
    """A registered view closed: the handles of its file go with its last view."""
    with _views_lock:
        closed = [view for view in _views if view[0] == address]
        paths = {view[2] for view in closed}
        _cold.clear()  # (its addresses may be another file's next)
        _views[:] = [view for view in _views if view[0] != address]
        if closed and _kept_spans:  # the spans kept for the file cache that lay in it
            inside = lambda span: any(view[0] <= span[0] < view[1] for view in closed)
            for owner in list(_cache_kept):
                _cache_kept[owner] = [span for span in _cache_kept[owner] if not inside(span)]
            _merge_kept()
    for path in paths:
        close_direct(path)


def in_view(address):
    """Whether address lies in a registered view with direct reads not turned off (its drive may still keep the file cache: direct_source)."""
    if _direct_off or _direct_mode == "off":
        return False
    import bisect
    with _views_lock:
        index = bisect.bisect_right(_views, (address, float("inf"))) - 1
        return index >= 0 and address < _views[index][1]


def direct_source(address, nbytes, uncached=False):
    """(path, file offset) of nbytes at address when they lie in a registered view and direct reads are on for its drive, else None.
    uncached: weights that the plan does not keep in the file cache (auto: read directly unless the drive is clearly slower so; cache first:
    those of reserved RAM that it keeps there too were left out before, _cache_keeps)."""
    if _direct_off or nbytes < DIRECT_MIN or _direct_mode == "off":
        return None
    view = _view_of(address, nbytes)
    if view is None or _LINUX and not _takes_direct(view) or _direct_mode == "auto" and (_cache_first and _cache_keeps(address) or not direct_gain(view, uncached)):
        return None
    return view[2], view[3] + address - view[0]


def direct_gain(view, uncached=False):
    """auto mode: whether the drive of view (a registered view) reads data not in RAM clearly faster directly than through the file cache
    (DIRECT_GAIN), or, for weights that the file cache cannot keep (uncached), not clearly slower (DIRECT_TIE). Always on a GPU sharing the
    system's memory. Elsewhere probed once per drive of this PC (on the first thread asking: at most twice DIRECT_PROBE_SECONDS), kept in
    ~/.triton/autotune/mmgp_drive_speed.json with the drive's speeds: its ratio of the two decides."""
    from . import runtime
    if runtime.shared_memory():
        return True
    address, end, path, _ = view
    # A registered Windows file keeps its volume until its last view closes. Asking the
    # filesystem again for every tensor can wait behind a concurrent unbuffered read.
    # Still apply the appropriate threshold for each range, including changes in the plan.
    known = _direct_drives.get(path) if _stream_reads else None
    if known is not None:
        gain = _gains.get(known[0])
        if gain is not None:
            return gain >= (DIRECT_TIE if uncached else DIRECT_GAIN)
    drive = _drive_of(address)
    if drive is None:
        return False
    volume, letter, _ = drive
    found = _gains.get(volume)
    if found is None and _gains.get((volume, path)) is None:
        with _probe_lock:
            found = _gains.get(volume)
            if found is None and _gains.get((volume, path)) is None:
                found = _gains[volume] = _known_gain(volume)
                if found is None:
                    found = _quiet(_probe_gain, view, volume, letter)
                    if found is None:
                        _gains[(volume, path)] = False  # all of this file in RAM: another file of the drive probes it
                    else:
                        _gains[volume] = found
    allowed = found is not None and found is not False and found >= (DIRECT_TIE if uncached else DIRECT_GAIN)
    if allowed and sys.platform == "win32":
        _direct_drives[path] = (volume, letter)
    return allowed


def _load_speeds():
    global _speeds
    if _speeds is None:
        try:
            saved = json.loads(_SPEED_PATH.read_text(encoding="utf-8"))
            _speeds = saved["drives"] if saved.get("version") == _SPEED_VERSION else {}
        except (OSError, ValueError, KeyError):
            _speeds = {}
    return _speeds


def _save_speeds(letter):
    try:
        _SPEED_PATH.parent.mkdir(parents=True, exist_ok=True)
        _SPEED_PATH.write_text(json.dumps({"version": _SPEED_VERSION, "drives": {name: entry for name, entry in _speeds.items() if entry}}, indent=1), encoding="utf-8")
    except OSError as error:
        tqdm.write(f"[MMGP] Could not save the measures of drive {letter} in {_SPEED_PATH}: {error}")


def _known_gain(volume):
    # the drive's speed read directly over its speed through the file cache, None if not probed yet
    entry = _load_speeds().get(volume)
    return entry["direct_bytes_per_second"] / entry["cached_bytes_per_second"] if entry and entry.get("cached_bytes_per_second") and "direct_bytes_per_second" in entry else None


def _cold_pieces(view):
    """Pieces of DIRECT_PROBE_CALL bytes of view that a drive must read, as addresses, from the end of its largest run not in RAM (disk_runs)
    backwards: what a load reads last, far from its own reads ahead, and where the file cache's read-ahead of one buffered piece never
    reaches the next ones. Each is checked as it is asked, four of its pages touched (most of them read by the drive: a fast drive may
    answer one under COLD_TOUCH_NS): a run outside this process' working set may be in the file cache (read ahead a moment ago), where a
    buffered read would time the RAM."""
    address, end, _, _ = view
    hints, runs = _hints(), disk_runs(address, end - address)
    start, stop = max(runs, key=lambda run: run[1] - run[0], default=(0, 0))
    start, page = -(-start // SECTOR) * SECTOR, mmap.PAGESIZE
    stop = start + (stop - start) // DIRECT_PROBE_CALL * DIRECT_PROBE_CALL
    for position in range(stop - DIRECT_PROBE_CALL, start - 1, -DIRECT_PROBE_CALL):
        samples = [(position + DIRECT_PROBE_CALL * part // 8) // page * page for part in (1, 3, 5, 7)]
        if not any(hints[0](samples)) and sum(hints[2]([sample]) for sample in samples) >= 3:
            yield position


def _quiet(function, *args):
    """function(*args) on read_ahead's thread, once the read it has in progress ended: none of the reads asked with read_later (a load's
    reads ahead) runs meanwhile."""
    global _reader
    if _LINUX:  # (read_later reads nothing there)
        return function(*args)
    with _reads_lock:
        if _reader is None:
            _reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_read_ahead")
        future = _reader.submit(function, *args)
    return future.result()


def _probe_gain(view, volume, letter):
    """Times, on parts of view not in RAM, a direct read (read_into, into RAM of its own) and a buffered read through the file cache
    (read_cached), the two ways such weights are read: the speed of the first over that of the second. None when no part of view is out
    of RAM (nothing to time), 0 after an error. A load asks for it in its middle: run through _quiet, on pieces its own reads did not bring to RAM (_cold_pieces).
    Beside its reads ahead, on the weights they were reading, a 4 GB/s drive timed 15 GB/s 'through the file cache' (the RAM), or both
    ways slowed with the cache ahead: its direct reads were then turned off for good."""
    started = time.time()
    pieces = _cold_pieces(view)
    first = next(pieces, None)
    if first is None:
        return None
    if _LINUX:
        block = mmap.mmap(-1, DIRECT_PROBE_CALL)
        anchor = ctypes.c_char.from_buffer(block)
        scratch = ctypes.addressof(anchor)
    else:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.VirtualAlloc.restype, kernel.VirtualAlloc.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
        kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
        scratch = kernel.VirtualAlloc(None, DIRECT_PROBE_CALL, 0x3000, 4)
    if not scratch:
        return None
    # pieces of one run taken in turn by each way: the parts of a drive do not all read at the same speed (old data, a full drive), and
    # two runs apart would time them as much as the ways
    try:
        ctypes.memset(scratch, 0, DIRECT_PROBE_CALL)  # its pages made now: their first touch would be timed with the first piece, a direct read
        times, sizes, deadline = [0.0, 0.0], [0, 0], time.perf_counter() + 2 * DIRECT_PROBE_SECONDS
        for index, position in enumerate(itertools.chain([first], pieces)):
            size = DIRECT_PROBE_CALL
            began = time.perf_counter()
            if not (read_into, read_cached_into)[index % 2](scratch, (view[2], view[3] + position - view[0]), size):
                return 0.0
            times[index % 2] += time.perf_counter() - began
            sizes[index % 2] += size
            if (time.perf_counter() > deadline or sizes[0] + sizes[1] >= DIRECT_PROBE_BYTES) and index % 2:
                break
        if not sizes[1]:
            return None
        direct, cached = sizes[0] / times[0], sizes[1] / times[1]
    except OSError as error:
        tqdm.write(f"[MMGP] Direct reads of drive {letter} could not be probed, its weights are read through the file cache: {error}")
        return 0.0
    finally:
        if _LINUX:
            del anchor
            block.close()
        else:
            kernel.VirtualFree(scratch, 0, 0x8000)
    gain = direct / cached
    entry = _speeds.get(volume) or {"drive": letter}
    entry.update(drive=letter, direct=gain >= DIRECT_GAIN, direct_bytes_per_second=direct, cached_bytes_per_second=cached)
    _speeds[volume] = entry
    _save_speeds(letter)
    tqdm.write(f"[MMGP] Drive {letter} reads weights not in RAM at {direct / 1e9:.1f} GB/s directly, {cached / 1e9:.1f} GB/s through the file cache "
               f"(probed once in {time.time() - started:.1f} s): " + ("direct reads used where the weights are kept" if gain >= DIRECT_GAIN else
               "direct reads used for the weights that RAM cannot keep cached" if gain >= DIRECT_TIE else "the file cache is used (direct reads off)"))
    return gain


def _windows_handle(path, flags):
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.restype, kernel.CreateFileW.argtypes = ctypes.c_void_p, [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    handle = kernel.CreateFileW(path, 0x80000000, 7, None, 3, flags, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def _direct_handle(path, buffered=False, *, overlapped=False):
    if buffered and hasattr(path, "buffered_handle"):
        return path.buffered_handle()
    key = ("overlapped" if overlapped else threading.get_ident(), path, buffered)
    handle = _handles.get(key)
    if handle is not None:
        return handle
    with _views_lock:
        if key in _handles:
            return _handles[key]
        if _LINUX:
            handle = os.open(path, os.O_RDONLY | os.O_CLOEXEC | (0 if buffered else os.O_DIRECT))  # through the page cache, or unbuffered
        else:
            # One companion per file, shared by every direct reader. Never leave only unbuffered handles open, even
            # during mapping teardown: Windows can purge the cached weights. Actual synchronous buffered I/O still
            # needs independent file positions on its worker threads. close_direct closes the direct handles first.
            companion = (None, path, True)
            if not buffered and companion not in _handles:
                _handles[companion] = _windows_handle(path, 0x80)
            # Streamed weights are read again on the next pass. FILE_FLAG_SEQUENTIAL_SCAN
            # lets Windows reclaim the pages behind us first, even with ample standby RAM.
            flags = 0x80 if buffered else 0x20000000  # FILE_ATTRIBUTE_NORMAL or FILE_FLAG_NO_BUFFERING
            handle = _windows_handle(path, flags | (0x40000000 if overlapped else 0))  # FILE_FLAG_OVERLAPPED
        _handles[key] = handle
    return handle


class _Overlapped(ctypes.Structure):  # its offsets give a synchronous read's position
    _fields_ = [('internal', ctypes.c_size_t), ('internal_high', ctypes.c_size_t), ('offset', ctypes.c_ulong), ('offset_high', ctypes.c_ulong), ('event', ctypes.c_void_p)]


_read_file = None


def _read_part(path, dst, position, size, buffered=False):
    global _read_file
    if _LINUX:  # the bytes read: fewer than asked at the end of the file only (an unbuffered read), or as the page cache gives them
        return os.preadv(_direct_handle(path, buffered), [(ctypes.c_char * size).from_address(dst)], position)
    if _read_file is None:
        _read_file = ctypes.WinDLL('kernel32', use_last_error=True).ReadFile
        _read_file.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
    done = ctypes.c_ulong()
    if not _read_file(_direct_handle(path, buffered), dst, size, ctypes.byref(done), ctypes.byref(_Overlapped(0, 0, position & 0xFFFFFFFF, position >> 32, None))):
        raise ctypes.WinError(ctypes.get_last_error())
    return done.value


def _disk_segments(resident, address, end, size=COLD_SEGMENT):
    """Draw fresh pages inside the span. Subdivide only mixed segments, so a partially trimmed bank does not go
    back to the drive in 16 MiB pieces for a few missing pages. A fully cold batch still takes a single query."""
    page = mmap.PAGESIZE
    segments = [(start, min(end, start + size)) for start in range(address, end, size)]
    samples = []
    for start, stop in segments:
        first, last = (start + page - 1) // page, (stop - 1) // page + 1
        count = min(SEGMENT_SAMPLES, last - first)
        cuts = [first + (last - first) * i // count for i in range(count + 1)] if count else []
        samples.append([_random.randrange(a, b) * page for a, b in zip(cuts, cuts[1:])] or [start])
    flags = iter(resident([sample for drawn in samples for sample in drawn]))
    for (start, stop), drawn in zip(segments, samples):
        outside = [sample for sample in drawn if not next(flags)]
        if size == COLD_SEGMENT and stop - start > size // SEGMENT_SAMPLES and 0 < len(outside) < len(drawn):
            yield from _disk_segments(resident, start, stop, size // SEGMENT_SAMPLES)
        else:
            yield start, stop, outside, size == COLD_SEGMENT


def disk_runs(address, nbytes):
    """Runs of checkpoint bytes that need the drive. A page outside the working set may still be cached:
    time first touches to distinguish standby pages from hard faults. Draw new samples on each call since
    a touch itself brings a page into RAM. Merge adjacent cold pieces for the actual read."""
    hints = _hints()
    if not hints or nbytes <= 0:
        return []
    resident, _, on_disk = hints
    try:
        runs, cold, since = [], False, 0
        for start, stop, outside, coarse in _disk_segments(resident, address, address + nbytes):
            if not outside:
                cold = False
                continue
            # a touch of a cold page waits behind the drive's other reads (2 ms during a placement): once one was read by the drive, the
            # next pages out of the working set are taken as on the drive too (the file cache keeps or drops a file's pages by long runs),
            # for VERIFY_SEGMENTS segments: then one is touched again, so that no long part the file cache holds is read by the drive
            if not coarse or not cold or since >= VERIFY_SEGMENTS:
                # two pages read by the drive (a single slow touch may be this thread losing its turn: 128 MiB of the file cache went to the drive)
                slow = 0
                for sample in outside:
                    slow += on_disk([sample])
                    if slow == min(2, len(outside)):
                        break
                cold, since = slow == min(2, len(outside)), 0
            if not cold:
                continue
            since += 1
            if not coarse:
                cold = False  # never carry a cold result across a mixed region
            if runs and runs[-1][1] == start:
                runs[-1][1] = stop
            else:
                runs.append([start, stop])
        return runs
    except OSError as error:
        _disable(error)
        return []


def read_direct(dst, source, nbytes):
    """The nbytes of source ((path, file offset): direct_source) read by the drive to dst, whose sector-aligned start (dst less the
    offset's place in its sector) is where the read starts: the bytes of their sectors before and after are written too. False when
    direct reads were turned off by an error of the system (the caller copies them)."""
    return read_many([(dst, source, nbytes)], padded=True)


# A destination laid out for other needs (a pinned block's buffer, aligned for the GPU) does not give each tensor its file offset's place in a
# sector: read_into reads each part into an aligned bounce buffer of its read thread, which then copies it to its place (a RAM copy, at
# several times the drive's speed, made by the DIRECT_DEPTH threads while the others read)
_bounce = threading.local()


def _bounce_buffer():
    buffer = getattr(_bounce, "address", None)
    if buffer is None and _LINUX:
        _bounce.block = mmap.mmap(-1, DIRECT_PART)  # aligned on a page: kept for the thread's later reads
        _bounce.anchor = ctypes.c_char.from_buffer(_bounce.block)
        buffer = _bounce.address = ctypes.addressof(_bounce.anchor)
    if buffer is None:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.VirtualAlloc.restype, kernel.VirtualAlloc.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
        buffer = kernel.VirtualAlloc(None, DIRECT_PART, 0x3000, 4)  # committed, aligned on a page: kept for the thread's later reads
        if not buffer:
            raise ctypes.WinError(ctypes.get_last_error())
        _bounce.address = buffer
    return buffer


def _read_into_part(path, dst, position, size, skip, take, padded):
    direct = (padded or take == size) and (dst - skip) % SECTOR == 0
    buffer = dst - skip if direct else _bounce_buffer()
    if _read_part(path, buffer, position, size) < skip + take:
        raise OSError(f"short read of {path} at {position}")
    if not direct:
        ctypes.memmove(dst, buffer + skip, take)


def _read_jobs(pool, function, jobs):
    # A fallback copy (or the next use of a slot) must never race a worker still writing to it after another read failed.
    futures = []
    try:
        for job in jobs:
            futures.append(pool.submit(function, *job))
        for future in futures:
            future.result()
    except BaseException:
        wait(futures)
        raise


def read_into(dst, source, nbytes):
    """The nbytes of source ((path, file offset): direct_source) read by the drive to dst, any address: nothing
    written outside [dst, dst + nbytes). False when direct reads were turned off by an error of the system (the caller copies them)."""
    return read_many([(dst, source, nbytes)])


def _read_sync(reads, padded):
    jobs = []
    for dst, (path, file_offset), nbytes in reads:
        start, end = file_offset // SECTOR * SECTOR, -(-(file_offset + nbytes) // SECTOR) * SECTOR
        for position in range(start, end, DIRECT_PART):
            size = min(DIRECT_PART, end - position)
            first, last = max(position, file_offset), min(position + size, file_offset + nbytes)
            jobs.append((path, dst + first - file_offset, position, size, first - position, last - first, padded))
    _read_jobs(_direct_pool, _read_into_part, jobs)


def _read_overlapped(reads, plan):
    if _native_cache:
        from . import checkpoint_cache
        if checkpoint_cache.read(reads, plan, _direct_handle):
            return
    from . import windows_reads
    part, depth = plan

    def jobs():
        for dst, (path, offset), nbytes in reads:
            handle = _direct_handle(path, overlapped=True)
            end = offset + nbytes
            for position in range(offset // SECTOR * SECTOR, end, part):
                take = min(part, end - position)
                # The last sector can straddle EOF. Only the bytes through the end of the tensor must exist.
                yield handle, dst + position - offset, position, -(-take // SECTOR) * SECTOR, take

    windows_reads.read(jobs(), depth)


def _tune_direct(reads, padded, letter):
    """Compare the same cold file ranges in the caller's slot. No new staging, no cache population. The
    original direct-vs-buffered probe still decides which ranges to send here, independently of this tuning."""
    sample, left = [], DIRECT_PROBE_CALL
    for dst, source, size in reads:
        take = min(size, left)
        sample.append((dst, source, take))
        left -= take
        if not left:
            break
    total = DIRECT_PROBE_CALL - left
    plans = [None] + [plan for plan in _CANDIDATES if plan[1] <= 4 or total > 4 * plan[0]]
    times = {plan: 0. for plan in plans}
    started = time.perf_counter()
    for passes, order in enumerate((plans, plans[::-1]), 1):
        for plan in order:
            begin = time.perf_counter()
            if passes == 1 and begin - started > DIRECT_PROBE_SECONDS:
                return None  # avoid repeated probes on slow drives
            if plan is None:
                _read_sync(sample, padded)
            else:
                _read_overlapped(sample, plan)
            times[plan] += time.perf_counter() - begin
        if time.perf_counter() - started > DIRECT_PROBE_SECONDS / 2:
            break  # use the complete first pass if a second would exceed the time budget
    best = min(times, key=times.get)
    if times[best] >= 0.97 * times[None]:  # no clear advantage
        best = None
    way = f"overlapped, {best[0] // 2**20} MiB at depth {best[1]}" if best else "synchronous"
    tqdm.write(f"[MMGP] Drive {letter} direct reads: {way} ({passes * total / times[best] / 1e9:.2f} GB/s, synchronous {passes * total / times[None] / 1e9:.2f} GB/s)")
    return best


class _StreamProbe:
    """Compare sustained reads while doing useful work. Alternate the order on successive sweeps to
    spread faster and slower parts of the file across the candidates. No barrier between readers.
    Charge each of N overlapping calls 1/N of elapsed time. The sum is exactly the busy time,
    including when the last reads of one window overlap the first reads of the next."""
    def __init__(self, initial):
        plans = list(dict.fromkeys([initial, (32 << 20, 4), (64 << 20, 4)]))
        self.order = (plans + plans[::-1]) * 3
        self.sizes = dict.fromkeys(plans, 0)
        self.times = dict.fromkeys(plans, 0.)
        self.active = self.window = self.count = self.peak = 0
        self.clock = self.last = 0.

    def _tick(self):
        now = time.perf_counter()
        if self.active:
            self.clock += (now - self.last) / self.active
        self.last = now
        return self.clock

    def begin(self, nbytes):
        if self.window == len(self.order):
            return None  # the last window is still draining
        plan = self.order[self.window]
        self.count += nbytes
        if self.count >= _STREAM_WINDOW:
            self.count = 0
            self.window += 1
        stamp = self._tick()
        self.active += 1
        self.peak = max(self.peak, self.active)
        return plan, nbytes, stamp

    def end(self, ticket):
        plan, size, stamp = ticket
        self.times[plan] += self._tick() - stamp
        self.sizes[plan] += size
        self.active -= 1
        if self.active or self.window < len(self.order):
            return
        rates = {p: n / max(self.times[p], 1e-9) for p, n in self.sizes.items()}
        best = max(rates, key=rates.get)
        initial = self.order[0]
        if rates[best] < rates[initial] * 1.01:
            best = initial
        return best, rates


def _stream_read(reads, padded, drive, initial):
    volume, letter = drive
    # A single block loader and the parallel readers of a long stream can prefer different sizes.
    key = "stream_parallel_v1" if getattr(_stream_reader, "parallel", False) else "stream_single_v1"
    if _native_cache:
        key += "_cpp"
    index = volume, key
    ticket = None
    plan = initial
    with _plan_lock:
        if index not in _stream_plans:
            saved = _load_speeds().get(volume, {}).get(key)
            if saved == "sync":
                _stream_plans[index] = None
            elif isinstance(saved, (tuple, list)) and tuple(saved) in _CANDIDATES:
                _stream_plans[index] = tuple(saved)
            else:
                _stream_plans[index] = _StreamProbe(initial)
        probe = _stream_plans[index]
        if isinstance(probe, _StreamProbe):
            ticket = probe.begin(sum(n for _, _, n in reads))
            if ticket is not None:
                plan = ticket[0]
        else:
            plan = probe
    if plan is None:
        _read_sync(reads, padded)
    else:
        _read_overlapped(reads, plan)
    if ticket is not None:
        with _plan_lock:
            result = probe.end(ticket)
            if result and _stream_plans.get(index) is probe:
                best, rates = result
                _stream_plans[index] = best
                entry = _load_speeds().setdefault(volume, {"drive": letter})
                entry[key] = best or "sync"
                label = lambda p: f"{p[0] >> 20} MiB x {p[1]}" if p else "sync"
                entry[key + "_GBs"] = {label(p): round(rate / 1e9, 4) for p, rate in rates.items()}
                _save_speeds(letter)
                tqdm.write(f"[MMGP] Drive {letter} sustained reads ({probe.peak} concurrent): {label(best)}, {entry[key + '_GBs']} GB/s")


def _auto_overlapped(reads, padded):
    drive = _direct_drives.get(reads[0][1][0])
    if drive is None:
        return False
    volume, letter = drive
    for dst, (path, offset), size in reads:
        # An unaligned packed destination needs the existing worker's bounce buffer. Never write into a neighbour's bytes.
        if (_direct_drives.get(path) != drive or (dst - offset) % SECTOR or
                not padded and (offset % SECTOR or size % SECTOR)):
            return False
    try:
        if volume not in _direct_plans:
            with _plan_lock:
                if volume not in _direct_plans:
                    speeds = _load_speeds()
                    entry = speeds.get(volume) or {"drive": letter}
                    saved = entry.get(_PLAN_KEY)
                    if saved == "sync":
                        plan = None
                    elif isinstance(saved, (list, tuple)) and tuple(saved) in _CANDIDATES:
                        plan = tuple(saved)
                    else:
                        if sum(size for _, _, size in reads) < 2 * DIRECT_PART:
                            return False  # wait for a representative read
                        plan = _tune_direct(reads, padded, letter)
                        entry[_PLAN_KEY] = plan or "sync"
                        speeds[volume] = entry
                        _save_speeds(letter)
                    _direct_plans[volume] = plan
        plan = _direct_plans[volume]
        if _stream_reads and any(size > 32 << 20 for _, _, size in reads):
            _stream_read(reads, padded, drive, plan)
            return True
        if plan is None:
            return False
        _read_overlapped(reads, plan)
        return True
    except OSError as error:
        # All outstanding operations have completed. Retry the whole batch before resorting to mapped copies.
        _direct_plans[volume] = None
        with _plan_lock:
            for key in list(_stream_plans):
                if key[0] == volume:
                    _stream_plans[key] = None
        tqdm.write(f"[MMGP] Overlapped reads of drive {letter} failed, using synchronous direct reads: {error}")
        return False


@contextmanager
def direct_batch(reads):
    """Track only outstanding Windows Auto reads. Both mapped and native sources store resolved paths."""
    if sys.platform != "win32" or direct_mode() != "auto":
        yield
        return
    paths = {getattr(path, "path", path) for _, (path, _), _ in reads}
    with _active_lock:
        for path in paths:
            _active_direct[path] = _active_direct.get(path, 0) + 1
    try:
        yield
    finally:
        with _active_lock:
            for path in paths:
                _active_direct[path] -= 1
                if not _active_direct[path]:
                    del _active_direct[path]


def read_many(reads, *, padded=False):
    """Read several (dst, source, nbytes) together. With padded=True the caller reserves the full first and last
    sectors of every read. Both Auto modes can submit Windows I/O directly into these sectors."""
    global _direct_off
    try:
        if sys.platform == "win32" and _direct_mode == "auto":
            reads = list(reads)
            with direct_batch(reads):
                if not (reads and _direct_drives and _auto_overlapped(reads, padded)):
                    _read_sync(reads, padded)
                return True
        _read_sync(reads, padded)
    except OSError as error:
        _direct_off = True
        tqdm.write(f"[MMGP] Direct reads of the weights turned off after an error of the system, their mapped copies are used: {error}")
        return False
    return True


def _read_cached(path, dst, position, size):
    while size:  # a buffered read returns less than asked only at the end of the file
        done = _read_part(path, dst, position, size, True)
        if not done:
            raise OSError(f"short read of {path} at {position}")
        dst, position, size = dst + done, position + done, size - done


def read_cached(reads):
    """Buffered reads of several (dst, source, nbytes), source as file_source gives it: through the file cache, to any destination, their
    parts in flight together on the DIRECT_DEPTH threads. False when buffered reads were turned off by an error of the system
    (the caller copies them from the mapping)."""
    global _cached_off
    # A direct reader can start or finish while this batch is in flight. Assign parts as workers
    # become free so the change takes effect on the next request, without a Future per MiB.
    def parts():
        for dst, (path, offset), size in reads:
            key = getattr(path, "path", path)
            start = 0
            while start < size:
                part = min(size - start, MIXED_PART if key in _active_direct else DIRECT_PART)
                yield path, dst + start, offset + start, part
                start += part

    jobs = parts()
    lock = threading.Lock()

    def worker(job):
        while job is not None:
            _read_cached(*job)
            with lock:
                job = next(jobs, None)

    initial = list(itertools.islice(jobs, DIRECT_DEPTH))
    try:
        if len(initial) == 1:  # a small weight: on the calling thread, a handoff would cost more than its read
            _read_cached(*initial[0])
        else:
            _read_jobs(_cached_pool, worker, [(job,) for job in initial])
    except OSError as error:
        _cached_off = True
        tqdm.write(f"[MMGP] Buffered reads of the weights turned off after an error of the system, their mapped copies are used: {error}")
        return False
    return True


def read_cached_into(dst, source, nbytes):
    return read_cached([(dst, source, nbytes)])


_cold = {}  # (address, bytes) of weights that the plan leaves out of the file cache -> True once a copy found them all on the drive (uncached_runs)


def uncached_runs(src, nbytes):
    """disk_runs for weights that the plan leaves out of the file cache and the drive reads directly: checked at their first copy. Once all of
    them came from the drive they never entered the file cache (a copy through it forgets them: forget_cold), and their next copies are
    not checked: two pages touched per tensor at every pass cost a tenth of a pass read from the drive (36 blocks of a 6.5 GB model)."""
    if _cold.get((src, nbytes)):
        return [[src, src + nbytes]]
    runs = disk_runs(src, nbytes)
    if len(runs) == 1 and runs[0][0] == src and runs[0][1] == src + nbytes:
        _cold[(src, nbytes)] = True
    return runs


def forget_cold(src, nbytes):
    _cold.pop((src, nbytes), None)


def split_reads(copies, direct=True, mapped=True, uncached=False):
    """copies: [(dst, src, nbytes)] of weights. Those lying in a registered view are read from their file, all at once: the parts a drive
    must read by the drive itself (direct, where direct reads are on for its drive: read_many) or else through the file cache
    (read_cached, where buffered reads are in use: they stay in the cache); the parts in RAM through the file cache too, unless mapped: the
    caller wants their pages in the working set (a block read again at every pass) and copies them from the mapping. Returns what is left
    to copy from memory, as (dst, src, nbytes), and the bytes read by the drive directly."""
    return _issue_reads(*_plan_reads(copies, direct, mapped, uncached))


def _plan_reads(copies, direct, mapped, uncached):
    drive, cache, rest, buffered = [], [], [], cached_reads()
    mapped = mapped or warm_mapped()
    for dst, src, nbytes in copies:
        source = direct_source(src, nbytes, uncached) if direct else None
        file = file_source(src, nbytes) if buffered else None
        if source is None:
            _cold.pop((src, nbytes), None)
        if source is None and (file is None or not mapped):  # nothing to tell apart: all from memory, or all through the file cache
            if file is None:
                rest.append((dst, src, nbytes))
            else:
                cache.append(((dst, file, nbytes), (dst, src, nbytes)))
            continue
        position = src
        for start, end in [*(uncached_runs(src, nbytes) if uncached and source is not None else disk_runs(src, nbytes)), (src + nbytes, src + nbytes)]:
            if start > position:  # in RAM
                copy = (dst + position - src, position, start - position)
                if mapped or file is None:
                    rest.append(copy)
                else:
                    cache.append(((copy[0], (file[0], file[1] + position - src), copy[2]), copy))
            if end > start:  # a drive must read it
                way, origin = (drive, source) if source is not None else (cache, file)
                way.append(((dst + start - src, (origin[0], origin[1] + start - src), end - start), (dst + start - src, start, end - start)))
            position = end
    return drive, cache, rest


def _issue_reads(drive, cache, rest, padded=False):
    read = 0
    if drive:
        if read_many([read for read, _ in drive], padded=padded):
            read = sum(read[2] for read, _ in drive)
        else:
            rest += [copy for _, copy in drive]  # turned off by an error of the system: copied
    if cache and not read_cached([read for read, _ in cache]):
        rest += [copy for _, copy in cache]
    return rest, read


def _stream_drive(copies):
    """All the runs of a dense group selected for repeated direct streaming.
    Keep small scale tensors in the same request as the large tensors. Do not
    probe mapped pages on this path, even if a previous pass cached them."""
    drive = []
    for dst, src, size in copies:
        if not size:
            continue
        view = _view_of(src, size)
        if view is None or not direct_gain(view, uncached=True):
            return None
        drive.append(((dst, (view[2], view[3] + src - view[0]), size), (dst, src, size)))
    return drive


def stage_reads(copies, base, capacity, uncached=False, stream_direct=False):
    """Like split_reads for a reusable staging slot. Place the cold runs at their file offsets within separate whole sectors.
    Return the remaining CPU copies and (GPU offset, slot offset, bytes) for the transfer, None for the original packed layout.
    Small buffered reads and mapped pieces stay together, even for hundreds of individually routed experts."""
    drive = _stream_drive(copies) if stream_direct and uncached and direct_mode() == "auto" else None
    if drive is None:
        drive, cache, rest = _plan_reads(copies, True, False, uncached)
    else:
        cache, rest = [], []
    if not drive:
        return _issue_reads(drive, cache, rest)[0], None

    positions = {dst: position for (dst, (_, position), _), _ in drive}
    targets, transfers, cursor = {}, [], base
    pieces = [copy for _, copy in drive] + [copy for _, copy in cache] + rest
    for dst, _, nbytes in sorted(pieces):
        if dst in positions:
            cursor = -(-cursor // SECTOR) * SECTOR + positions[dst] % SECTOR
        targets[dst] = cursor
        if transfers and transfers[-1][0] + transfers[-1][2] == dst - base and transfers[-1][1] + transfers[-1][2] == cursor - base:
            transfers[-1][2] += nbytes
        else:
            transfers.append([dst - base, cursor - base, nbytes])
        cursor += nbytes
        if dst in positions:
            cursor = -(-cursor // SECTOR) * SECTOR
        if cursor > base + capacity:  # no room for sector padding: keep every write within its original destination
            return _issue_reads(drive, cache, rest)[0], None

    def place(copy):
        dst, src, size = copy
        return targets[dst], src, size

    def relocate(reads):
        return [(place(read), place(copy)) for read, copy in reads]

    left, _ = _issue_reads(relocate(drive), relocate(cache), [place(copy) for copy in rest], padded=True)
    return left, transfers


def close_direct(path=None):
    """The handles of path that direct and buffered reads opened (all without it), once its last view is closed."""
    if sys.platform == "win32":
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        close = kernel.CloseHandle
    else:
        close = os.close
    with _views_lock:
        if path is not None and any(view[2] == path for view in _views):
            return
        if path is None:
            _direct_drives.clear()
        else:
            _direct_drives.pop(path, None)
        for key in sorted((key for key in _handles if path is None or key[1] == path), key=lambda key: key[2]):  # the unbuffered ones first (_direct_handle)
            close(_handles.pop(key))


atexit.register(close_direct)  # in their order, before the mappings close: the system would close them in its own at the exit (_direct_handle)
