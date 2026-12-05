# Copyright (c) 2024-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read ahead of mapped weights that a drive must read, before copies that split them across threads (Windows): cold_ranges finds them,
prefetch_ranges reads them with large requests, read_later on a thread of its own while other blocks are copied (ahead_bytes: how far)."""
import ctypes
import itertools
import json
import mmap
import random
import string
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

_random = random.Random()  # its own: draws from the global generator would change the seeds a program draws after them


MAX_RANGES = 128  # ranges per prefetch call, and per pinning batch
COLD_SEGMENT = 16 * 2**20  # cold_ranges checks one page of each segment of this size
SEGMENT_SAMPLES = 8  # pages drawn per segment by disk_runs, one per eighth: a segment is in RAM only if they all are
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


_cold_hints = None  # (resident, prefetch, on_disk) of this system, False when it has none or after an error

# Windows: threads faulting in the same mapped file read it 64 KiB at a time, ten times slower than one sequential reader on a hard disk and
# twice on an NVMe drive, which made the weights that RAM cannot keep (a model larger than the RAM left to it) slow to stage at each step.
# Copies split across threads first read what a drive must read with prefetch_ranges (large requests), then the threads copy from RAM. Where
# RAM is short, the copy follows the prefetch closely (pieces of COLD_PIECE): data read too far ahead would lose its pages before being copied.
# Linux reads around each fault (several hundred KiB per request with the same three threads) and keeps its own behavior.


def _hints():
    global _cold_hints
    if _cold_hints is None:
        _cold_hints = (_windows_cold_hints() if sys.platform == 'win32' else None) or False
    return _cold_hints


def _disable(error):  # an optional hint: the copies remain valid without it
    global _cold_hints
    _cold_hints = False
    tqdm.write(f"[MMGP] Prefetch of the weights not in RAM disabled after an error of the system: {error}")


def cold_ranges(ranges):
    """The parts of ranges ((address, byte count), in copy order) that a drive must read, as page-aligned [start, end] lists: empty when all
    of them are in RAM or the system offers no hints. Costs a query of one page per COLD_SEGMENT, and one first touch when some are not
    in the working set (Windows)."""
    hints = _hints()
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
    hints = _hints()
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
_SPEED_VERSION = 1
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


def _drive_of(address):
    """(volume name, drive letter, file path) of the checkpoint file mapped at address, None when it is not a mapped file of a lettered drive."""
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


def _measure(path):
    # sequential reads of the drive itself (unbuffered: whatever the file cache holds), PROBE_DEPTH at a time on threads with handles of their own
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
    if not _hints() or ram_short():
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
    if not _hints() or not ranges:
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


# Direct reads (Windows): weights mapped from a checkpoint and not in RAM are read by the drive straight into the locked staging slots,
# unbuffered: no page of the file cache, no CPU copy and no fault per 4 KB page. 5.1-5.3 GB/s from a 5 GB/s NVMe drive with 64 MB slots
# (4.2 GB/s with 16 MB ones), against 2.5-2.8 GB/s for the mapped copy (3.5 GB/s with read_later). The views of the checkpoints mapped
# read-only are registered (register_view): their file and offset. An unbuffered read covers whole sectors: the data lands at an address
# whose sector-aligned start is the read's, the bytes before and after it in its sectors written too

DIRECT_MIN = 4 * 2**20  # tensors read directly: this size or more
DIRECT_CHUNK = 64 * 2**20 - 2 * 4096  # data per slot read directly (the slot: 64 MB with a sector before and after)
DIRECT_PART = 16 * 2**20  # a read is split into parts of this size, read at the same time
DIRECT_DEPTH = 4  # by this many threads, each with its handles
SECTOR = 4096  # the alignment of unbuffered reads (sectors of 512 or 4096 bytes)

_views = []  # (address, end, path, file offset) of the registered views, by address
_views_lock = threading.Lock()
_handles = {}  # (thread id, path) -> an unbuffered handle of a direct read thread
_direct_pool = None
_direct_off = sys.platform != "win32"

# Where direct reads are used. On a GPU sharing the system's memory, everywhere: a weight in VRAM is already in RAM, a file cache copy would
# hold it twice. Elsewhere only where the destination keeps the weights (pinned buffers, blocks kept in VRAM; the callers decide): the file
# cache keeps what was read for the next pass of a streamed block or the next load, which direct reads would send to the drive again, so a
# drive is used directly only when it reads clearly faster so than through the mapping (DIRECT_GAIN, probed once per drive: direct_gain).
# "on": every drive, "off": none. The environment variable MMGP_DIRECT_READS (auto / on / off) takes precedence over set_direct_mode.
DIRECT_MODES = ("auto", "on", "off")
DIRECT_GAIN = 1.1  # auto: a drive is read directly when that is this much faster than the mapped copy of data not in RAM
DIRECT_PROBE_BYTES = 2 * 2**30  # the probe of a drive: up to this much read, half each way,
DIRECT_PROBE_SECONDS = 0.5  # or for about twice this long on a slow drive
DIRECT_PROBE_CALL = 128 * 2**20  # the pieces the two ways take in turn
_env_mode = __import__("os").environ.get("MMGP_DIRECT_READS", "").strip().lower()
_direct_mode = _env_mode if _env_mode in DIRECT_MODES else "auto"
_gains = {}  # volume name -> whether its drive is read directly (auto), this session; (volume, path) -> False: no part of path out of RAM to probe
_probe_lock = threading.Lock()


def set_direct_mode(mode):
    """auto (the default): direct reads on a drive where they are clearly faster than the mapped copy (probed once per drive and kept),
    on: every drive, off: none. MMGP_DIRECT_READS, when set, takes precedence."""
    global _direct_mode
    mode = str(mode).strip().lower()
    if mode not in DIRECT_MODES:
        raise ValueError(f"direct reads mode must be one of {DIRECT_MODES}, not {mode!r}")
    if _env_mode not in DIRECT_MODES:
        _direct_mode = mode


def direct_mode():
    return "off" if _direct_off else _direct_mode


def register_view(address, size, path, file_offset):
    """A read-only view of a checkpoint file (the bytes of path from file_offset at address): its weights may be read directly (where and by
    which uses: see DIRECT_MODES)."""
    if _direct_off:
        return
    import bisect
    with _views_lock:
        _views[:] = [view for view in _views if view[1] <= address or view[0] >= address + size]  # a view whose address was reused
        bisect.insort(_views, (address, address + size, str(Path(path).resolve()), file_offset))


def unregister_view(address):
    """A registered view closed: the handles of its file go with its last view."""
    with _views_lock:
        paths = {view[2] for view in _views if view[0] == address}
        _views[:] = [view for view in _views if view[0] != address]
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


def direct_source(address, nbytes):
    """(path, file offset) of nbytes at address when they lie in a registered view and direct reads are on for its drive, else None."""
    if _direct_off or nbytes < DIRECT_MIN or _direct_mode == "off":
        return None
    import bisect
    with _views_lock:
        index = bisect.bisect_right(_views, (address, float("inf"))) - 1
        if index < 0 or address + nbytes > _views[index][1]:
            return None
        view = _views[index]
    if _direct_mode == "auto" and not direct_gain(view):
        return None
    return view[2], view[3] + address - view[0]


def direct_gain(view):
    """auto mode: whether the drive of view (a registered view) reads data not in RAM clearly faster directly than through the mapping. Always
    on a GPU sharing the system's memory. Elsewhere probed once per drive of this PC (on the first thread asking: at most twice
    DIRECT_PROBE_SECONDS), kept in ~/.triton/autotune/mmgp_drive_speed.json with the drive's speed."""
    from . import runtime
    if runtime.shared_memory():
        return True
    address, end, path, _ = view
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
                    found = _probe_gain(view, volume, letter)
                    if found is None:
                        _gains[(volume, path)] = False  # all of this file in RAM: another file of the drive probes it
                    else:
                        _gains[volume] = found
    return bool(found)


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
    entry = _load_speeds().get(volume)
    return entry.get("direct") if entry else None


def _cold_run(view):
    """The largest run of view not in RAM (disk_runs), at most DIRECT_PROBE_BYTES from its start; None if none is at least 4 * COLD_SEGMENT."""
    address, end, _, _ = view
    runs = disk_runs(address, end - address)
    start, stop = max(runs, key=lambda run: run[1] - run[0], default=(0, 0))
    if stop - start < 4 * COLD_SEGMENT:
        return None
    start = -(-start // SECTOR) * SECTOR
    return start, min(stop, start + DIRECT_PROBE_BYTES)


def _probe_gain(view, volume, letter):
    """Times, on parts of view not in RAM, a direct read (read_into, into RAM of its own) and the mapped copy (read ahead in large requests
    while threads copy, as the copies of the pinned blocks do); True if the first is DIRECT_GAIN faster. None when no part of view is out of
    RAM (nothing to time). The pages the mapped copy read leave the working set."""
    from . import offload
    started = time.time()
    first = _cold_run(view)
    if first is None:
        return None
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.VirtualAlloc.restype, kernel.VirtualAlloc.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
    scratch = kernel.VirtualAlloc(None, DIRECT_PROBE_CALL, 0x3000, 4)
    if not scratch:
        return None
    # pieces of one run taken in turn by each way: the parts of a drive do not all read at the same speed (old data, a full drive), and
    # two runs apart would time them as much as the ways. The mapped copy as offload._copy_runs makes it: the piece read ahead in large
    # requests while threads copy it
    helpers = ThreadPoolExecutor(max_workers=offload.RING_COPY_THREADS, thread_name_prefix="mmgp_probe_copy")
    try:
        times, sizes, deadline = [0.0, 0.0], [0, 0], time.perf_counter() + 2 * DIRECT_PROBE_SECONDS
        for index, position in enumerate(range(first[0], first[1], DIRECT_PROBE_CALL)):
            size = min(DIRECT_PROBE_CALL, first[1] - position)
            began = time.perf_counter()
            if index % 2 == 0:
                if not read_into(scratch, (view[2], view[3] + position - view[0]), size):
                    return False
            else:
                prefetch_ranges([(position, position + size)])
                part = -(-size // offload.RING_COPY_THREADS)
                for future in [helpers.submit(ctypes.memmove, scratch + start, position + start, min(part, size - start)) for start in range(0, size, part)]:
                    future.result()
            times[index % 2] += time.perf_counter() - began
            sizes[index % 2] += size
            if time.perf_counter() > deadline and index % 2:
                break
        if not sizes[1]:
            return None
        direct, copied = sizes[0] / times[0], sizes[1] / times[1]
        offload._drop_mapped_pages(offload._mapped_pages([(first[0], first[1] - first[0])]))
    except OSError as error:
        tqdm.write(f"[MMGP] Direct reads of drive {letter} could not be probed, its weights are copied through the mapping: {error}")
        return False
    finally:
        helpers.shutdown()
        kernel.VirtualFree(scratch, 0, 0x8000)
    gain = direct >= DIRECT_GAIN * copied
    entry = _speeds.get(volume) or {"drive": letter}
    entry.update(drive=letter, direct=gain, direct_bytes_per_second=direct, mapped_bytes_per_second=copied)
    _speeds[volume] = entry
    _save_speeds(letter)
    tqdm.write(f"[MMGP] Drive {letter} reads weights not in RAM at {direct / 1e9:.1f} GB/s directly, {copied / 1e9:.1f} GB/s through the mapping "
               f"(probed once in {time.time() - started:.1f} s): " + ("direct reads used where the weights are kept" if gain else "the file cache is kept (direct reads off)"))
    return gain


def _direct_handle(path):
    key = (threading.get_ident(), path)
    handle = _handles.get(key)
    if handle is None:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateFileW.restype, kernel.CreateFileW.argtypes = ctypes.c_void_p, [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
        handle = kernel.CreateFileW(path, 0x80000000, 7, None, 3, 0x20000000, None)  # read, shared, existing, no buffering
        if handle in (None, ctypes.c_void_p(-1).value):
            raise ctypes.WinError(ctypes.get_last_error())
        with _views_lock:
            _handles[key] = handle
    return handle


class _Overlapped(ctypes.Structure):  # its offsets give a synchronous read's position
    _fields_ = [('internal', ctypes.c_size_t), ('internal_high', ctypes.c_size_t), ('offset', ctypes.c_ulong), ('offset_high', ctypes.c_ulong), ('event', ctypes.c_void_p)]


_read_file = None


def _read_part(path, dst, position, size):
    global _read_file
    if _read_file is None:
        _read_file = ctypes.WinDLL('kernel32', use_last_error=True).ReadFile
        _read_file.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
    done = ctypes.c_ulong()
    if not _read_file(_direct_handle(path), dst, size, ctypes.byref(done), ctypes.byref(_Overlapped(0, 0, position & 0xFFFFFFFF, position >> 32, None))):
        raise ctypes.WinError(ctypes.get_last_error())
    return done.value


def disk_runs(address, nbytes):
    """The parts of nbytes at address that a drive must read, as (start, end) runs of segments of COLD_SEGMENT: segments where one of
    SEGMENT_SAMPLES pages drawn at random (one per equal part) is neither in this process' working set nor in the file cache (its first
    touch slower than COLD_TOUCH_NS). Several: a segment of which only some pages are in RAM (the experts a warm-up pass touched, one in
    ten of a bank) is read by the drive, not copied a fault at a time. At random: a page touched stays in RAM, a later call would find
    it there. From the file cache the mapped copy is faster than a direct read (7.8 against 4.7 GB/s): those parts are left out. Empty
    without the system's hints."""
    hints = _hints()
    if not hints or nbytes <= 0:
        return []
    resident, _, on_disk = hints
    page, end = mmap.PAGESIZE, address + nbytes
    segments = [(start, min(end, start + COLD_SEGMENT)) for start in range(address, end, COLD_SEGMENT)]
    try:
        samples = [sorted({_random.randrange(first, max(first + 1, last)) * page for first, last in
                           ((start // page + (stop - start) // page * part // SEGMENT_SAMPLES, start // page + (stop - start) // page * (part + 1) // SEGMENT_SAMPLES)
                            for part in range(SEGMENT_SAMPLES))}) for start, stop in segments]
        flags = iter(resident([sample for drawn in samples for sample in drawn]))
        runs, cold = [], False
        for (start, stop), drawn in zip(segments, samples):
            outside = [sample for sample, here in zip(drawn, flags) if not here]
            if not outside:
                continue
            # a touch of a cold page waits behind the drive's other reads (2 ms during a placement): once one was read by the drive, the
            # next pages out of the working set are taken as on the drive too (the file cache keeps or drops a file's pages by long runs)
            cold = cold or any(on_disk([sample]) for sample in outside)  # stops at the first one read by the drive
            if not cold:
                continue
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
    global _direct_pool, _direct_off
    path, file_offset = source
    start, end = file_offset // SECTOR * SECTOR, -(-(file_offset + nbytes) // SECTOR) * SECTOR
    base = dst - (file_offset - start)
    if _direct_pool is None:
        _direct_pool = ThreadPoolExecutor(max_workers=DIRECT_DEPTH, thread_name_prefix="mmgp_direct_read")
    parts = [(position, min(DIRECT_PART, end - position)) for position in range(start, end, DIRECT_PART)]
    try:
        futures = [_direct_pool.submit(_read_part, path, base + position - start, position, size) for position, size in parts]
        read = [future.result() for future in futures]
        if parts[-1][0] + read[-1] < file_offset + nbytes or any(count < size for count, (_, size) in zip(read[:-1], parts)):
            raise OSError(f"short read of {path} at {file_offset}")
    except OSError as error:
        _direct_off = True
        tqdm.write(f"[MMGP] Direct reads of the weights turned off after an error of the system, their mapped copies are used: {error}")
        return False
    return True


# A destination laid out for other needs (a pinned block's buffer, aligned for the GPU) does not give each tensor its file offset's place in a
# sector: read_into reads each part into an aligned bounce buffer of its read thread, which then copies it to its place (a RAM copy, at
# several times the drive's speed, made by the DIRECT_DEPTH threads while the others read)
_bounce = threading.local()


def _bounce_buffer():
    buffer = getattr(_bounce, "address", None)
    if buffer is None:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.VirtualAlloc.restype, kernel.VirtualAlloc.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
        buffer = kernel.VirtualAlloc(None, DIRECT_PART, 0x3000, 4)  # committed, aligned on a page: kept for the thread's later reads
        if not buffer:
            raise ctypes.WinError(ctypes.get_last_error())
        _bounce.address = buffer
    return buffer


def _read_bounced(path, dst, position, size, skip, take):
    bounce = _bounce_buffer()
    if _read_part(path, bounce, position, size) < skip + take:
        raise OSError(f"short read of {path} at {position}")
    ctypes.memmove(dst, bounce + skip, take)


def read_into(dst, source, nbytes):
    """The nbytes of source ((path, file offset): direct_source) read by the drive to dst, any address: through the bounce buffers, nothing
    written outside [dst, dst + nbytes). False when direct reads were turned off by an error of the system (the caller copies them)."""
    return read_many([(dst, source, nbytes)])


def read_many(reads):
    """read_into for several (dst, source, nbytes) at once: all their requests in flight together on the DIRECT_DEPTH threads, so that the
    drive does not wait at the end of each one (a block's tensors one after the other: 1.9 against 3.3 GB/s on a drive of 3.5)."""
    global _direct_pool, _direct_off
    if _direct_pool is None:
        _direct_pool = ThreadPoolExecutor(max_workers=DIRECT_DEPTH, thread_name_prefix="mmgp_direct_read")
    jobs = []
    for dst, (path, file_offset), nbytes in reads:
        start, end = file_offset // SECTOR * SECTOR, -(-(file_offset + nbytes) // SECTOR) * SECTOR
        for position in range(start, end, DIRECT_PART):
            size = min(DIRECT_PART, end - position)
            first, last = max(position, file_offset), min(position + size, file_offset + nbytes)
            jobs.append((path, dst + first - file_offset, position, size, first - position, last - first))
    try:
        for future in [_direct_pool.submit(_read_bounced, *job) for job in jobs]:
            future.result()
    except OSError as error:
        _direct_off = True
        tqdm.write(f"[MMGP] Direct reads of the weights turned off after an error of the system, their mapped copies are used: {error}")
        return False
    return True


def split_reads(copies):
    """copies: [(dst, src, nbytes)] of mapped weights. The parts a drive must read of those lying in a registered view with direct reads on
    for its drive, read by it all at once (read_many); returns the parts left to copy from the mapping, as (dst, src, nbytes), and the
    bytes read by the drive."""
    reads, rest = [], []
    for dst, src, nbytes in copies:
        source = direct_source(src, nbytes)
        runs = [] if source is None else disk_runs(src, nbytes)
        position = src
        for start, end in [*runs, (src + nbytes, src + nbytes)]:
            if start > position:
                rest.append((dst + position - src, position, start - position))
            if end > start:
                reads.append(((dst + start - src, (source[0], source[1] + start - src), end - start), (dst + start - src, start, end - start)))
            position = end
    if reads and not read_many([read for read, _ in reads]):
        return rest + [copy for _, copy in reads], 0  # turned off by an error of the system: all copied
    return rest, sum(read[2] for read, _ in reads)



def close_direct(path=None):
    """The unbuffered handles of path (all without it), once its last view is closed."""
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    with _views_lock:
        if path is not None and any(view[2] == path for view in _views):
            return
        for key in [key for key in _handles if path is None or key[1] == path]:
            kernel.CloseHandle(_handles.pop(key))
