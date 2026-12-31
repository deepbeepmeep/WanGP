# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Windows native storage for explicitly declared, row-addressed dense-pass expert banks.

Ordinary weights are private read-only views. Expert matrices carry shapes and offsets
until the residency requests their rows. Only the overflow tier uses buffered handles.
"""
import ctypes
import math
import os
from pathlib import Path
import threading
import weakref

import torch

from . import checkpoint_cache as cache, read_ahead


class _File:
    def __init__(self, file, lib):
        import msvcrt
        self.path = str(Path(file.name).resolve())
        self.handle = ctypes.c_void_p()
        cache._check(lib.checkpoint_open(msvcrt.get_osfhandle(file.fileno()), ctypes.byref(self.handle)))
        weakref.finalize(self, lib.checkpoint_close, self.handle)
        self.buffered = threading.local()
        self.lib = lib
        name = ctypes.create_unicode_buffer(1024)
        root = Path(self.path).anchor
        volume = name.value if read_ahead._windows_volumes()[2](root, name, len(name)) else None
        saved = read_ahead._load_speeds().get(volume, {}).get(read_ahead._PLAN_KEY)
        self.plan = tuple(saved) if isinstance(saved, (list, tuple)) and tuple(saved) in read_ahead._CANDIDATES else (32 << 20, 4)

    def buffered_handle(self):
        # Only the shards selected for Windows cache overflow open a buffered handle.
        # Synchronous reads require a separate file position per helper thread.
        if not hasattr(self.buffered, "handle"):
            reopen = ctypes.WinDLL("kernel32", use_last_error=True).ReOpenFile
            reopen.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
            reopen.restype = ctypes.c_void_p
            handle = reopen(self.handle, 0x80000000, 1, 0x10000000)  # FILE_FLAG_RANDOM_ACCESS
            if handle in (None, ctypes.c_void_p(-1).value):
                raise ctypes.WinError(ctypes.get_last_error())
            weakref.finalize(self, self.lib.checkpoint_close, handle)
            self.buffered.handle = handle
        return self.buffered.handle


def _handle(file, *, overlapped):
    return file.handle


def _read(reads):
    with read_ahead.direct_batch(reads):
        if not cache.read(reads, reads[0][1][0].plan, _handle):
            raise OSError("Native checkpoint reader unavailable")


def _aligned(size):
    data = torch.empty(size + 4095, dtype=torch.uint8, device="cpu")
    offset = -data.data_ptr() % 4096
    return data[offset:offset + size]


class FileRows(torch.Tensor):
    """A CPU tensor without a synthetic data pointer. Splitting a stack never reads it."""
    @staticmethod
    def __new__(cls, file, offset, shape, dtype):
        result = torch.Tensor._make_wrapper_subclass(cls, tuple(shape), dtype=dtype, device="cpu", requires_grad=False)
        result.file, result.offset = file, offset
        result.row_size = math.prod(shape[1:]) * result.element_size()
        return result

    def split(self, split_size, dim=0):
        if dim != 0 or not isinstance(split_size, int) or split_size <= 0:
            return self.materialize().split(split_size, dim)
        return tuple(self.rows(i, min(split_size, len(self) - i)) for i in range(0, len(self), split_size))

    def rows(self, start, count):
        if start < 0 or count < 0 or start + count > len(self):
            raise IndexError("Expert row outside checkpoint tensor")
        return FileRows(self.file, self.offset + start * self.row_size, (count, *self.shape[1:]), self.dtype)

    def __getitem__(self, index):
        if isinstance(index, int):
            return self.rows(index + len(self) if index < 0 else index, 1).materialize()[0]
        return super().__getitem__(index)

    def materialize(self):
        # Individual placement, late routing, or the ordinary PyTorch fallback outside a stream.
        n = self.numel() * self.element_size()
        if not n:
            return torch.empty(tuple(self.shape), device="cpu", dtype=self.dtype)
        lead = self.offset % 4096
        data = _aligned((lead + n + 4095) & ~4095)
        _read([(data.data_ptr() + lead, (self.file, self.offset), n)])
        payload = data[lead:lead+n]
        if lead % self.element_size():
            payload = payload.clone()
        return payload.view(self.dtype).reshape(self.shape)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        aten = torch.ops.aten
        if func in (aten.detach.default, aten.alias.default):
            row = args[0]
            return row.rows(0, len(row))
        if func == aten.select.int and args[1] == 0:
            row, _, index = args
            with torch.inference_mode(False):
                return row[index]
        if func == aten.slice.Tensor and len(args) >= 3 and args[1] == 0 and (len(args) < 5 or args[4] == 1):
            row = args[0]
            start, end, _ = slice(*args[2:4]).indices(len(row))
            return row.rows(start, max(end - start, 0))
        if func._schema.is_mutable:
            raise RuntimeError("Checkpoint rows are read-only")
        from torch.utils._pytree import tree_map_only
        actual, options = tree_map_only(cls, cls.materialize, (args, kwargs or {}))
        return func(*actual, **options)


def load_rows(source, fields):
    """Open an entire shard or fall back before exposing any of it to the caller."""
    from .safetensors2 import _map_to_dtype
    entries = source._catalog
    selected = {k for k, v in entries.items() if any(field in k for field in fields)
                and len(v["shape"]) >= 2 and v["data_offsets"][1] - v["data_offsets"][0] >= read_ahead.DIRECT_MIN}
    if not selected or os.environ.get("MMGP_MMAP_CACHE_MB") == "0" or not (lib := cache._library()):
        return None
    spans, offsets, tensors = [], {}, {}
    with open(source._file_path, "rb") as f:
        end = source._skip_bytes
        limit = os.fstat(f.fileno()).st_size
        for key, desc in entries.items():
            start, stop = (p + source._skip_bytes for p in desc["data_offsets"])
            shape, dtype = desc["shape"], _map_to_dtype[desc["dtype"]]
            if (start != end or stop > limit or any(d < 0 for d in shape)
                    or stop - start != math.prod(shape) * dtype.itemsize):
                raise ValueError(f"Invalid tensor bounds for {key}")
            end = stop
            if key in selected or start == stop:
                continue
            if spans and sum(spans[-1]) == start:
                spans[-1] = (spans[-1][0], stop - spans[-1][0])
            else:
                spans.append((start, stop - start))
            offsets[key] = len(spans)-1, start - spans[-1][0]
        try:
            file = _File(f, lib)
        except OSError as error:
            cache._warn(error)
            return None
        buffers = cache.views(f, spans, dense=True) if spans else []
        if buffers is None:
            return None
        for key, desc in entries.items():
            start, stop = desc["data_offsets"]
            shape, dtype = desc["shape"], _map_to_dtype[desc["dtype"]]
            if key in selected:
                t = FileRows(file, source._skip_bytes + start, shape, dtype)
            elif start == stop:
                t = torch.empty(shape, dtype=dtype, device="cpu")
            else:
                i, offset = offsets[key]
                t = source._create_tensor_from_buffer(shape, dtype, buffers[i][offset:offset+stop-start])
            tensors[key] = t
    return tensors


def available_commit():
    # Private expert copies, unlike clean mapped pages, consume system commit.
    state = (ctypes.c_uint64 * 8)()
    state[0] = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        return 0
    return state[4]  # ullAvailPageFile


def private_room(floor):
    # Leave additional commit for the CUDA allocator and transient allocations during a pass.
    return max(0, available_commit() - floor - (3 << 30))


def extra_slots(entries, sizes, selected, current, region, room):
    """Space for future disk batches while a long cached stretch passes through the ring."""
    cached = set(selected)
    span = longest = 0
    for bank in entries:
        span = span + sizes[bank] if bank in cached else 0
        longest = max(longest, span)
    # The disk delivers about a third of a cached copy's throughput and a batch
    # usually fills three quarters of its region. Cap both the bytes and the
    # fraction of the existing cache that can be traded for scheduling room.
    target = min(24, math.ceil(longest * 4 / (9 * region)))
    limit = min(room, sum(sizes[b] for b in selected) // 32)
    return max(0, min(target - current, limit // region)) if len(cached) < len(entries) else 0


def cluster_buffered(entries, sizes, selected, room, private, spread):
    """Route whole files to the Windows cache when private commit is short.

    Distribute those files across the pass so consecutive hot layers do not
    starve the disk queue. The rest keep a uniform share of private memory.
    """
    total = sum(sizes[b] for b in selected)
    if private <= 0 or total <= private:
        return selected
    groups = {}
    for bank in entries:
        files = {t.file for name in bank.expert_tensor_names if isinstance(t := getattr(bank, name), FileRows)}
        if len(files) != 1:
            return selected
        groups.setdefault(files.pop(), []).append(bank)
    if len(groups) < 2:
        return selected
    weights = {file: sum(sizes[b] for b in group) for file, group in groups.items()}
    needed = total - private
    # Round up to whole files, including the last file's private suffix.
    count = math.ceil(needed * len(groups) / sum(weights.values()))
    indexes = {int((i + 0.5) * len(groups) / count) for i in range(count)}
    chosen = [f for i, f in enumerate(groups) if i in indexes]
    used = sum(weights[f] for f in chosen)
    if used < needed or used > room:
        return selected
    front = [b for f in chosen for b in groups[f]]
    remaining = [b for i, group in enumerate(groups.values()) if i not in indexes for b in group]
    plan = front + spread(remaining, sizes, room - used)
    return plan if len(plan) >= len(selected) else selected


class RowCache:
    """Only whole batches from the residency's spread plan are retained, within its byte budget."""
    def __init__(self, selected, sizes, floor, budget=None):
        # The Windows clean file cache does not need system commit. Group its share
        # on as few files as possible, keeping all other shards exclusively unbuffered.
        if budget is None:
            budget = private_room(floor)
        self.buffered = set()
        total = sum(sizes[b] for b in selected)
        for bank in selected:
            if total <= budget:
                break
            self.buffered.add(bank)
            total -= sizes[bank]
        budget = total
        self.budget, self.floor = budget, floor
        self.lock = threading.Lock()
        self.data = {}
        self.used = 0

    def trim(self):
        import psutil
        room = min(psutil.virtual_memory().available, available_commit()) - self.floor
        with self.lock:
            while room < 0 and self.data:
                _, (tensor, _) = self.data.popitem()
                size = tensor.numel() + 4095
                room += size
                self.used -= size

    def get(self, key, size, fill):
        import psutil
        charge = size + 4095
        with self.lock:
            if key in self.data:
                return self.data[key]
            free = min(psutil.virtual_memory().available, available_commit()) - self.floor
            if charge > min(free, self.budget - self.used):
                return None
            self.used += charge
        try:
            entry = fill(_aligned(size))
            with self.lock:
                if key not in self.data:
                    self.data[key] = entry
                    return entry
                self.used -= charge
                return self.data[key]
        except BaseException:
            with self.lock:
                self.used -= charge
            raise


def stage(staged, batch, keep, pool):
    """Cold reads go straight to padded pinned sectors. A cache hit packs the rows during the RAM copy."""
    target = staged.data_ptr()
    if keep is not None and batch.bank in keep.buffered:
        requests = [(target + dst, (file, pos), size) for file, pos, size, dst in batch.disk]
        if read_ahead.read_cached(requests):
            for src, size, dst in batch.runs:
                ctypes.memmove(target + dst, src, size)
            return
        keep = None
    positions, cursor = [], 0
    for file, pos, size, dst in batch.disk:
        start = cursor + pos % 4096
        positions.append((start, (file, pos), size, dst))
        cursor = (start + size + 4095) & ~4095

    def fill(tensor):
        base = tensor.data_ptr()
        _read([(base + start, source, size) for start, source, size, _ in positions])
        return tensor, positions

    cached = None
    if keep is not None:
        cached = keep.get((batch.bank, batch.experts.tobytes()), cursor, fill)
    if cached is None and batch.stream is not None and not target % 4096 and cursor + sum(n for _, n, _ in batch.runs) <= staged.numel():
        fill(staged)
        batch.transfers = [(dst, start, size) for start, _, size, dst in positions]
        for src, size, dst in batch.runs:
            ctypes.memmove(target + cursor, src, size)
            batch.transfers.append((dst, cursor, size))
            cursor += size
        return
    # A permanently pinned batch has no space for sector padding. A fragmented
    # selection can also exceed a ring slot even when the packed data fits.
    data, layout = cached if cached is not None else fill(_aligned(cursor))
    for src, size, dst in batch.runs:
        ctypes.memmove(target + dst, src, size)
    jobs = []
    try:
        for start, _, size, dst in layout:
            for off in range(0, size, 16 << 20):
                jobs.append(pool.submit(ctypes.memmove, target + dst + off, data.data_ptr() + start + off, min(size-off, 16 << 20)))
    finally:
        # All copies borrowing these addresses must end before a buffer can leave.
        from concurrent.futures import wait
        wait(jobs)
    for job in jobs:
        job.result()
