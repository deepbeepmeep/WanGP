# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""CPU-backed expert banks with independently reclaimable GPU expert copies.

An ExpertBank registers checkpoint tensors whose first dimension is the expert
index. MMGP leaves these tensors on pageable CPU memory, outside normal block
swapping/pinning. Its residency controller owns every optional GPU copy. Compute
backends use resident_tensors() and lease(); they never transfer model weights.
"""
import bisect
import collections
import contextlib
import ctypes
import functools
import itertools
import os
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from . import allocator, cuda_graphs, memory_pressure, pinned, runtime
from . import expert_stream, read_ahead
from .checkpoint_rows import FileRows
from .expert_stream import ExpertStream, REGION_BYTES
from .read_ahead import cold_ranges, drop_behind, prefetch_ranges, ram_short

MARGIN = 512 << 20
UPLOAD_STAGING = 32 << 20  # bytes of each of the two pinned buffers through which new GPU copies go
HOT_BUFFER = 256 << 20  # bytes of each locked buffer of pin_hot()'s copies
ADAPT_PASSES = 16  # decoding passes between two adaptations of the placement to the routing
ADAPT_BYTES_PER_PAIR = 16 << 10  # what an adaptation may upload per (token, slot) pair routed since the last one: a pass of a token over 48 layers lets about 8 MiB in
ADAPT_MAX_BYTES = 2 << 30  # at once, after a long prompt
ELASTIC = "placement" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the elastic placement of the banks of models following their routing (_lm_engine_adaptive_experts), until proven
ELASTIC_EVERY = 4  # decoding passes between two rounds, the next pass after a round that took all its swaps: a topic that changes. Each round stops the GPU for about a millisecond, and a text staying on its topic moves few experts
ELASTIC_SWAPS = 32  # experts copied per round at most
DIRECT_PLACEMENT = "direct" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # shared-memory GPU: a first placement reads its experts straight from the drive into its buffers (_read_parts), until proven
BULK_RESTORE = True  # shared-memory GPU: a model resuming after another one took the VRAM of its experts gets them back at once (restore), not by rounds
KEEP_PARKED_EXPERTS = False  # shared-memory GPU: the slabs a parked model gives back are first copied to reserved RAM, restored from there instead of their files. Off: on the
# RTX Spark the copy shares the memory bus with the model running (1 GB released in 0.85 s while H3 computed, against 0.01 s dropped), about what it saves at the restore
ELASTIC_FILL = int(os.environ.get("WGP_FN_FILL", 256))  # experts copied per round at most while free VRAM takes them with no other leaving: after a prompt, the first tokens of an answer are the slowest. First answer after 8K tokens at 32, 128, 512: 76, 94, 100 tok/s
ELASTIC_SLAB = 256 << 20  # From 256 MiB the allocator can give back whole slabs. With 64 MiB slabs a third stayed in its mid-size pool; individually allocated experts left 3.7 GiB of holes on a 12 GB card.
ELASTIC_REBALANCE = 32  # rounds between two moves of a slab from the size whose experts are worth least to the one whose missing experts are worth most
ELASTIC_DECAY = float(os.environ.get("WGP_FN_DECAY", 0.9)), 0.995  # per pass, of the two routing counts of an expert: the topic of the last passes, what this text always reads
ELASTIC_SLOW_SHARE = float(os.environ.get("WGP_FN_SLOW", 0.2))  # the second count's weight in the value of an expert. Replays of real routing, a text staying on its topic: at 15 GiB of experts 25 misses per token against 107 with 0.02 and a gain of 5; texts changing topics 187 against 206
ELASTIC_PROMPT_SLOW = int("prompt_slow" in os.environ.get("WGP_FN_ENABLE", "").split(","))  # a prompt's routing counts reach the topic's count only, not the one of what the text always reads: a system prompt of tools before a story kept 4-6 CPU pairs per token more, 134 -> 142 tok/s (WGP_FN_ENABLE=prompt_slow: as before)
ELASTIC_TIE = 1e-3  # what the ranking weighs beside the routing counts: it decides between experts of equal counts
ELASTIC_GAIN = float(os.environ.get("WGP_FN_GAIN", 3.0))  # an expert takes the place of another when it is worth this many pairs more (of an average expert)
ELASTIC_KEEP = 1 << 30  # VRAM the placement leaves free when it grows: what the allocator keeps free beyond its allocations, and small allocations of the driver
ELASTIC_LOW = 640 << 20  # below this it gives VRAM back, whatever took it: another program, the graphs of a new shape
ELASTIC_FIRST_MARGIN = 1 << 30  # VRAM the first placement leaves free for the first passes
ELASTIC_TRIM = 128 << 20  # VRAM the allocator holds unused from which it is asked to give it back, when the room is short
ELASTIC_TRIM_ROUNDS = 64  # rounds between two such requests at most
LEVEL2 = "level2" in os.environ.get("WGP_FN_ENABLE", "").split(",")  # experts out of VRAM in locked RAM (pinned pool entries), and the GPU's share of each layer's misses copied from there by the host jobs, until proven
# level 2 and the share only where VRAM holds less than this part of the experts' bytes: with 47 % (Flash-Next, 32 GB card) a layer misses 0.4 expert
# on average, nothing for the copy engine to take beside the CPU, and the share's wait for each job's rows and level 2's rounds cost 25 % of decoding;
# with 12 % (16 GB card) a layer misses 5-7 of them
LEVEL2_VRAM_BELOW = float(os.environ.get("WGP_FN_LEVEL2_BELOW", 0.33))
LEVEL2_BYTES = int(float(os.environ.get("WGP_FN_LEVEL2_GIB", 8)) * 2**30)  # what they lock at most, within the pinned pool's room
LEVEL2_ENTRY = 128 << 20  # an entry of the pinned pool: slots of one size, in the layout of a VRAM slot
LEVEL2_ROUND = int(os.environ.get("WGP_FN_LEVEL2_ROUND", 16))  # experts copied into level 2 per round at most (each about 2 MiB, by a helper process)
LEVEL2_SWAPS = 4  # copies a full level 2 replaces per round at most
SHARE_PERCENT = int(os.environ.get("WGP_FN_SHARE", 50))  # of a layer's experts missing VRAM, the share the GPU computes at most: those with a locked copy, the most read first
SHARE_SLOTS = 16  # of the VRAM ring the share is copied into
SHARE_MODE = os.environ.get("WGP_FN_SHARE_MODE", "copies")  # copies: the copy engine brings the share into a ring of VRAM; mapped: the GPU reads it in place in mapped RAM, over the bus (no copy engine)


class ExpertBank(nn.Module):
    def __init__(self, num_experts, tensor_names):
        super().__init__()
        self.num_experts = int(num_experts)
        self.expert_tensor_names = tuple(tensor_names)
        self._residency = None
        self._resident = {}
        self.residency_version = 0
        self._leases = 0
        self.keep_resident = False  # a placement that follows the routing does not move these experts out for others
        # 1 for the experts with GPU copies, read by the CPU backend; a plain tensor, outside the module's state
        self.resident_flags = torch.zeros(self.num_experts, dtype=torch.uint8, device="cpu")
        self._flags = self.resident_flags.numpy()
        # Optional placement priority per expert, higher first and comparable across banks (e.g. measured pick frequencies); set by
        # the model before MMGP takes it over. None keeps the default order.
        self.expert_priority = None
        # Pairs routed to each expert, decaying, when the format's compute backend counts them (reports_usage): the routing follows the
        # topic of the text, which a fixed ranking cannot know. A plain tensor, outside the module's state.
        self.reports_usage = False
        self.usage = torch.zeros(self.num_experts, dtype=torch.uint32, device="cpu")
        self._usage = self.usage.numpy()
        self.gpu_branch = False  # graphs run its GPU branch even when it has no GPU copy at capture: the elastic placement may give it some later, in place
        # set by the model before MMGP takes it over: while every expert of its residency is in VRAM, its compute backend may leave out the CPU's part of decoding passes
        # (complete_residencies keys the graphs on it). Its routing is then not counted: the placement has nothing to follow
        self.doorbell_free = False

    def _apply(self, fn, recurse=True):
        # the checkpoint tensors stay in RAM in their stored dtypes whatever moves or casts the model (to("cuda"), half()): the residency owns the GPU copies
        return self

    @property
    def expert_nbytes(self):
        return sum(t.numel() * t.element_size() // self.num_experts for t in (getattr(self, name) for name in self.expert_tensor_names))

    def resident_tensors(self):
        """Expert id to checkpoint-name -> GPU tensor; callers must not mutate it."""
        return self._resident

    def graph_pointer_tables(self):
        """Device tensors holding this bank's expert addresses, borrowed for the lifetime of the current placement."""
        return ()

    def release_execution_cache(self):
        """Optional backend scratch; called when the owning model is unloaded."""

    @contextlib.contextmanager
    def lease(self):
        """Keep this bank's copies alive while its compute backend submits work."""
        self._leases += 1
        try:
            yield self._resident
        finally:
            self._leases -= 1

    def _place(self, expert, tensors):
        self._resident[expert] = tensors
        self._flags[expert] = 1
        self.residency_version += 1
        if self.gpu_branch:
            self._residency().write_row(self, expert, tensors)

    def _evict(self, expert):
        del self._resident[expert]
        self._flags[expert] = 0
        self.residency_version += 1
        if self.gpu_branch:
            self._residency().write_row(self, expert, None)

    def _swap(self, old, new):
        """The GPU copy of old now holds new (the same memory, rewritten)."""
        self._resident[new] = self._resident.pop(old)
        self._flags[old], self._flags[new] = 0, 1
        self.residency_version += 1

    def add_device_usage(self, counts):
        """Counts of a pass kept on the device (int64 [experts]), added to the usage at flush_device_usage: a pass whose routing never reaches the host."""
        self._device_usage = counts if getattr(self, "_device_usage", None) is None else self._device_usage.add_(counts)

    def flush_device_usage(self, counts=None):
        if getattr(self, "_device_usage", None) is not None:
            self._usage += (self._device_usage.cpu().numpy() if counts is None else counts).astype(np.uint32)
            self._device_usage = None
            residency = None if self._residency is None else self._residency()
            if residency is not None:
                residency.adapt_due = True

    def add_usage(self, ids):
        """Counts a pass that its compute backend does not count: a prompt chunk, whose routing announces what decoding will read."""
        self._usage += np.bincount(ids.reshape(-1).cpu().numpy(), minlength=self.num_experts).astype(np.uint32)
        residency = None if self._residency is None else self._residency()
        if residency is not None:
            residency.adapt_due = True


def flush_device_usage(banks):
    """The usage the banks of a pass kept on the device, read back in one copy."""
    pending = list({id(bank): bank for bank in banks if getattr(bank, "_device_usage", None) is not None}.values())
    if pending:
        counts = torch.stack([bank._device_usage.to(torch.int64) for bank in pending]).cpu().numpy()
        for bank, row in zip(pending, counts):
            bank.flush_device_usage(row)


def banks(model):
    return {name: module for name, module in model.named_modules() if isinstance(module, ExpertBank)}


def excluded_names(model):
    prefixes = tuple(banks(model))
    return {name for name, _ in model.named_modules() if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)}


_memcpy = _memcpy_2d = None


class _Copy2D(ctypes.Structure):  # CUDA_MEMCPY2D
    _fields_ = [("srcXInBytes", ctypes.c_size_t), ("srcY", ctypes.c_size_t), ("srcMemoryType", ctypes.c_int), ("srcHost", ctypes.c_void_p), ("srcDevice", ctypes.c_uint64),
                ("srcArray", ctypes.c_void_p), ("srcPitch", ctypes.c_size_t), ("dstXInBytes", ctypes.c_size_t), ("dstY", ctypes.c_size_t), ("dstMemoryType", ctypes.c_int),
                ("dstHost", ctypes.c_void_p), ("dstDevice", ctypes.c_uint64), ("dstArray", ctypes.c_void_p), ("dstPitch", ctypes.c_size_t), ("WidthInBytes", ctypes.c_size_t), ("Height", ctypes.c_size_t)]


def _stream_handle(stream):
    """The handle of a stream for direct copies from locked RAM (a round makes dozens, and PyTorch's copy_ costs the decoding thread its views and dispatch), None on HIP, where they go through PyTorch."""
    global _memcpy, _memcpy_2d
    if torch.version.hip is not None:
        return None
    if _memcpy is None:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        _memcpy = driver.cuMemcpyHtoDAsync_v2
        _memcpy.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        _memcpy.restype = ctypes.c_int
        _memcpy_2d = driver.cuMemcpy2DAsync_v2
        _memcpy_2d.argtypes = [ctypes.POINTER(_Copy2D), ctypes.c_void_p]
        _memcpy_2d.restype = ctypes.c_int
    return stream.cuda_stream


def _copy_rows(destination, destination_pitch, source, source_pitch, width, rows, stream):
    """rows of width bytes from locked RAM to the GPU in one driver call (a part of a run of experts to their slots): 0 on success."""
    copy = _Copy2D(srcMemoryType=1, srcHost=source, srcPitch=source_pitch, dstMemoryType=2, dstDevice=destination, dstPitch=destination_pitch, WidthInBytes=width, Height=rows)
    return _memcpy_2d(ctypes.byref(copy), stream)


def _copy_moves(base, moves):
    """In a helper thread: (offset in the buffer, source address, bytes). Sources that a drive must read are read first with large requests (touching them would read 64 KiB at a time)."""
    copies, file = [(base + offset, source, nbytes) for offset, source, nbytes in moves], expert_stream.file_reads()
    if file is not None:  # read from their file: nothing of it stays in the working set
        copies = read_ahead.split_reads(copies, file, False)[0]
    cold = cold_ranges(sorted((source, nbytes) for _, source, nbytes in copies))  # by address: the slices of neighbouring experts of a bank merge into long reads
    if cold:
        prefetch_ranges(cold)
    for target, source, nbytes in copies:
        ctypes.memmove(target, source, nbytes)
    drop_behind([(source, nbytes) for _, source, nbytes in moves])  # the GPU's copies replace them


_slab_executor = None


def _slab_thread():
    """The thread that makes the slabs of a placement ahead of it (_upload_slots), a helper of memory_pressure: the VRAM its allocations find
    short is released on the placing thread, which waits for them with memory_pressure.wait."""
    global _slab_executor
    if _slab_executor is None:
        _slab_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_expert_slabs", initializer=memory_pressure.helper_thread)
    return _slab_executor


def _read_parts(base, capacity, parts):
    """In a helper thread, a first placement on a shared-memory GPU: parts (source address, bytes) of a batch put in the locked buffer at
    base, by runs of the checkpoint (the same tensor of neighbouring experts), each at its file offset's place in a sector with a sector
    free on each side: the drive reads what is not in RAM straight into the buffer (read_ahead.read_direct), not through the file cache,
    whose copy would hold the experts a second time beside VRAM. The rest is copied from the mapping after it. The buffer offset of each
    part, the bytes read by the drive and the parts copied from the mapping (their pages to release), None if they do not fit in capacity."""
    order, runs = sorted(range(len(parts)), key=lambda index: parts[index][0]), []
    for index in order:
        address, nbytes = parts[index]
        if runs and runs[-1][1] == address:
            runs[-1][1] += nbytes
            runs[-1][2].append(index)
        else:
            runs.append([address, address + nbytes, [index]])
    sector, position, placed = read_ahead.SECTOR, read_ahead.SECTOR, []
    for start, end, members in runs:
        source = read_ahead.direct_source(start, end - start)
        position += 0 if source is None else (source[1] - position) % sector
        placed.append((position, source))
        position += end - start + sector
    if position > capacity:
        return None
    offsets, direct, mapped = [0] * len(parts), 0, []
    for (start, end, members), (position, source) in zip(runs, placed):
        disk = [] if source is None else read_ahead.disk_runs(start, end - start)
        if disk and not all(read_ahead.read_direct(base + position + first - start, (source[0], source[1] + first - start), last - first) for first, last in disk):
            disk = []  # direct reads turned off by an error of the system: copied
        if source is None:
            prefetch_ranges(cold_ranges([(start, end - start)]))
        direct += sum(last - first for first, last in disk)
        copied = start
        for first, last in [*disk, (end, end)]:  # after the direct reads: their sectors' edges are written again with the same bytes
            if first > copied:
                ctypes.memmove(base + position + copied - start, copied, first - copied)
            copied = last
        if sum(last - first for first, last in disk) < end - start:
            mapped += members
        for index in members:
            offsets[index] = position + parts[index][0] - start
    return offsets, direct, mapped


def _efficient_cores():
    """On a hybrid CPU (Windows), its threads go to the least efficient cores, where no CPU expert worker waits for them: the workers' pool waits for its
    slowest worker at each phase, and a copy taking a performance core from one held a whole job (0.3 -> 1.7 ms per job at 160 GB)."""
    if os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32")
    size = ctypes.c_uint32(0)
    kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))  # RelationProcessorCore
    buffer = ctypes.create_string_buffer(size.value)
    if not size.value or not kernel32.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
        return
    raw, masks, offset = buffer.raw, {}, 0
    while offset < size.value:
        record = int.from_bytes(raw[offset + 4:offset + 8], "little")
        efficiency, groups = raw[offset + 9], int.from_bytes(raw[offset + 30:offset + 32], "little")
        for group in range(groups):
            at = offset + 32 + 16 * group
            if int.from_bytes(raw[at + 8:at + 10], "little") == 0:
                masks[efficiency] = masks.get(efficiency, 0) | int.from_bytes(raw[at:at + 8], "little")
        offset += record
    if len(masks) > 1:
        kernel32.GetCurrentThread.restype = ctypes.c_void_p
        kernel32.SetThreadAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        kernel32.SetThreadAffinityMask(kernel32.GetCurrentThread(), masks[min(masks)])


class _Level2:
    """Copies of experts out of VRAM in locked RAM (mmgp level 2), filled as the routing reads them: entries of the pinned pool of one slot size each,
    empty when made, whose slots the experts worth most that are neither in VRAM nor here take, a few per round. With a copy helper (sections of level 2)
    the helper copies them from their files: its page faults and drive reads hold nothing of this process, and no thread of this process runs for them (a
    copying thread here cost about 8 % of decoding at 160 GB, where nothing faults: the GIL, working-set queries). Otherwise a thread of its own copies them,
    on the efficient cores of a hybrid CPU, their checkpoint pages then dropped when RAM is short. One copy per expert: an expert placed in VRAM, or worth much
    less than one waiting, leaves, after a round's synchronization: nothing in flight reads a slot then. Per expert, read by the host jobs: the address of its
    copy (sources), its section and offset for a copy helper (remote), its device address for a GPU reading it in place (device), 0 without."""
    def __init__(self, residency, total):
        self.residency = weakref.ref(residency)
        self.sources, self.remote, self.device = (np.zeros(total, dtype=np.uint64) for _ in range(3))
        self.slot_of = np.full(total, -1, dtype=np.int64)
        self.pending = set()  # experts whose copy is on its way
        self.slots, self.free = [], [[] for _ in residency.slot_bytes]  # slot -> [entry name, address, offset, owner]; free slots of each size
        self.entries, self.making, self.names = {}, set(), 0  # entry name -> (class, its slots, section, device base); the sizes whose entry is being made
        self.guard = threading.Lock()
        self.copier = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_level2", initializer=_efficient_cores)
        self.filling, self.files = [], {}  # the helper's fills on their way: (sequence number, expert, slot); per bank, its parts' (offset, file mapping, offset in the file, bytes), or None
        self.counts = dict(rounds=0, copies=0, left=0, entries=0, refused=0, copy_seconds=0.0, fills=0, failed=0)

    def nbytes(self):
        residency = self.residency()
        return sum(len(slots) * residency.slot_bytes[klass] for klass, slots, _, _ in self.entries.values())

    def round(self, value, sync=False):
        """At a round: the experts worth most out of VRAM and out of here take free slots, LEVEL2_ROUND at most; an entry is asked of the pool when a size has
        no free slot left, and when the pool holds no more (sync: after a synchronization of the GPU, nothing in flight reads a slot) a copy of an expert in
        VRAM, else one worth much less, makes room. Copies of experts placed in VRAM stay until then: the rounds move experts in and out of VRAM all the
        time, and each copy that left with its expert was copied again from the file when it came back (at 64 GB, 56K copies in 13 min, 170 MB/s of
        drive reads, the CPU's experts faulting behind them). Those worth enough to take a place in VRAM at the next two rounds (the first
        2 x ELASTIC_SWAPS missing ones) are left to them."""
        residency = self.residency()
        self.counts["rounds"] += 1
        with self.guard:  # the ring read under it: once _free_share has settled, no round asks a closed ring
            share = residency.share
            ring = share[0] if share is not None and share[0] is not None and share[0].remote else None
            if ring is not None:
                self._settle(ring)
            missing = np.flatnonzero((residency.all_flags == 0) & (value > 0))
            missing = missing[np.argsort(-value[missing], kind="stable")][2 * ELASTIC_SWAPS:]  # the next two rounds' promotions left to them
            candidates = missing[self.slot_of[missing] < 0][:LEVEL2_ROUND]
            if not len(candidates):
                return
            copies, replaced = [], 0
            for index in candidates.tolist():
                if index in self.pending:
                    continue
                klass = int(residency.class_of[index])
                if not self.free[klass]:
                    if klass not in self.making and self.nbytes() + LEVEL2_ENTRY * (1 + len(self.making)) <= LEVEL2_BYTES and self._make_entry(klass):
                        continue  # its slots come with the entry
                    if not sync or replaced >= LEVEL2_SWAPS:
                        continue
                    held = np.flatnonzero((self.slot_of >= 0) & (self.sources != 0) & (residency.class_of == klass))
                    if not len(held):
                        continue
                    # the copy worth least makes room for one worth much more, a copy of an expert in VRAM counting half (read once it comes back): full, it
                    # replaced up to 16 copies per round, which came back from the file soon after (31K copies in 3 answers at 64 GB)
                    worth = value[held] * np.where(residency.all_flags[held] != 0, 0.5, 1.0)
                    victim = int(np.argmin(worth))
                    if value[index] <= 1.5 * worth[victim] + 1:
                        continue
                    self._leave(int(held[victim]))
                    replaced += 1
                slot = self.free[klass].pop()
                self.slots[slot][3] = index
                self.slot_of[index] = slot
                self.pending.add(index)
                copies.append((index, slot))
            if ring is not None:
                copies = self._fill(ring, copies)
        for index, slot in copies:
            self.copier.submit(self._copy, index, slot)

    def _file_moves(self, bank):
        # its parts as offsets in their files, None unless each is in a view of a whole file (gguf)
        if bank not in self.files:
            from . import offload
            residency = self.residency()
            moves = [(start, offload.file_mapping(source), nbytes) for start, source, nbytes in residency.sources[bank]]
            self.files[bank] = None if any(found is None for _, found, _ in moves) else [(start, found[0], found[1], nbytes) for start, found, nbytes in moves]
        return self.files[bank]

    def _fill(self, ring, copies):
        """Under the guard: the copies the helper makes from the files, asked of it; returns the others (for the thread of this process)."""
        residency, fills, posted, others = self.residency(), [], [], []
        drop = ram_short()
        for index, slot in copies:
            bank = residency.banks[residency.bank_of[index]]
            moves, name = self._file_moves(bank), self.slots[slot][0]
            section = self.entries[name][2]
            if moves is None or section is None:
                others.append((index, slot))
                continue
            expert = index - residency.first[bank]
            fills.append((section, self.slots[slot][2], [(mapping, offset + expert * nbytes, start, nbytes) for start, mapping, offset, nbytes in moves], drop))
            posted.append((index, slot))
        first = ring.fill(fills) if fills else None
        if first is None:  # its queue is full: free slots again, the next rounds ask again
            for index, slot in posted:
                self._release(index, slot)
            return others
        self.filling.extend((first + n, index, slot) for n, (index, slot) in enumerate(posted))
        return others

    def _settle(self, ring, abandon=False):
        """Under the guard: the helper's fills done are published (the slot still theirs), those that failed free their slot; abandon: those still on their way too
        (their ring closes)."""
        if not self.filling:
            return
        first = self.filling[0][0]
        done, results, (seconds, _) = ring.filled(first, self.filling[-1][0] + 1 - first)
        self.counts["copy_seconds"] = seconds
        waiting = []
        for sequence, index, slot in self.filling:
            if sequence >= done:
                if abandon:
                    self._release(index, slot)
                else:
                    waiting.append((sequence, index, slot))
                continue
            if results[sequence - first] != 0:
                self.counts["failed"] += 1
                self._release(index, slot)
            elif self.slots[slot][3] == index and self.slots[slot][0] in self.entries:
                self.pending.discard(index)
                self.counts["fills"] += 1
                self._publish(index, slot)
        self.filling = waiting

    def settle(self, ring):
        """Before the helper's ring closes: its fills done published, the others given up."""
        with self.guard:
            self._settle(ring, abandon=True)
        self.files.clear()  # the mappings go with the ring (offload.close_file_mappings)

    def _release(self, index, slot):
        self.pending.discard(index)
        if self.slots[slot][3] == index and self.slots[slot][0] in self.entries:
            self.slot_of[index] = -1
            self.slots[slot][3] = -1
            self.free[self.entries[self.slots[slot][0]][0]].append(slot)

    def _publish(self, index, slot):
        _, address, offset, _ = self.slots[slot]
        _, _, section, device = self.entries[self.slots[slot][0]]
        if section is not None:
            self.remote[index] = (section << 32) | offset
        if device is not None:
            self.device[index] = device + offset
        self.sources[index] = address + offset  # last: a job takes it once all its addresses are there

    def _copy(self, index, slot):
        residency = self.residency()
        if residency is None:
            return
        bank = residency.banks[residency.bank_of[index]]
        expert = index - residency.first[bank]
        name, address, offset, _ = self.slots[slot]
        started = time.perf_counter()
        _copy_moves(address + offset, [(start, source + expert * nbytes, nbytes) for start, source, nbytes in residency.sources[bank]])
        self.counts["copies"] += 1
        self.counts["copy_seconds"] += time.perf_counter() - started
        with self.guard:
            self.pending.discard(index)
            if self.slots[slot][3] != index or name not in self.entries:  # its entry left meanwhile
                return
            self._publish(index, slot)

    def _leave(self, index):
        self.counts["left"] += 1
        slot = int(self.slot_of[index])
        self.sources[index] = self.remote[index] = self.device[index] = 0
        self.slot_of[index] = -1
        self.slots[slot][3] = -1
        self.free[self.entries[self.slots[slot][0]][0]].append(slot)

    def _make_entry(self, klass):
        """An entry of slots of a size asked of the pool: False if it takes no more until the next quiet point."""
        residency = self.residency()
        manager, size = residency.manager(), residency.slot_bytes[klass]
        sections = pinned.shared_block if SHARE_MODE == "copies" and residency.banks[0].format.share_sections() else None  # a helper process copies them
        flags = 2 if SHARE_MODE == "mapped" else 0  # mapped for the GPU, which reads them in place
        self.names += 1
        name = f"{residency.model_id}/level2/{self.names}"
        count = LEVEL2_ENTRY // size
        # empty when made: its slots take the place of checkpoint pages as they fill, which leave the working set (added 0)
        future = manager.pool_experts(residency.model_id, name, count * size, lambda buffer, helpers: None, functools.partial(self._entry_out, name), 0, sections, flags)
        if future is None:
            self.counts["refused"] += 1
            return False
        self.making.add(klass)
        future.add_done_callback(functools.partial(self._entry_in, name, klass, count, size, flags == 2))
        return True

    def _entry_in(self, name, klass, count, size, mapped_ram, future):
        # on the pool's thread
        residency = self.residency()
        with self.guard:
            self.making.discard(klass)
            if not future.result() or residency is None:
                self.counts["refused"] += 1
                return
            self.counts["entries"] += 1
            base = residency.manager().pool_source(name).data_ptr()
            section = pinned.section_of(base)
            device = None
            if mapped_ram:
                from . import mapped
                device = mapped._device_pointer(base)
            first = len(self.slots)
            self.slots.extend([name, base, n * size, -1] for n in range(count))
            self.entries[name] = (klass, list(range(first, first + count)), section, device)
            self.free[klass].extend(range(first, first + count))
        if section is not None and residency.share is not None and residency.share[0] is not None:
            residency.share[0].prepare([section])  # the helper maps it now, before its first copy

    def _entry_out(self, name):
        # at a quiet point, before the entry's RAM goes: its experts are read in the checkpoint again, and a copy helper lets its section go
        residency = self.residency()
        with self.guard:
            if name not in self.entries:
                return
            klass, slots, section, _ = self.entries.pop(name)
            for slot in slots:
                index = self.slots[slot][3]
                if index >= 0:
                    self.sources[index] = self.remote[index] = self.device[index] = 0
                    self.slot_of[index] = -1
                    self.pending.discard(index)
                self.slots[slot] = [None, 0, 0, -1]
            self.free[klass] = [slot for slot in self.free[klass] if self.slots[slot][0] is not None]
        if section is not None and residency is not None and residency.share is not None and residency.share[0] is not None:
            residency.share[0].forget(section)


_Batch = collections.namedtuple("_Batch", "future plan removals staging slot")  # experts on their way to a locked buffer: their placement waits for the next round


def _smallest(values, count):
    """The places of the count smallest values, in increasing order, without sorting them all."""
    if values.size <= count:
        return np.argsort(values, kind="stable")
    places = np.argpartition(values, count - 1)[:count]
    return places[np.argsort(values[places], kind="stable")]


def _tail_layout(sizes, counts, kept_sizes, budget):
    """Runs of aligned slots in the shared final slabs, only if the entire placement fits and saves a slab."""
    usable = ELASTIC_SLAB - 4096
    if len(sizes) < 2 or sum(size * count for size, count in zip(sizes, counts)) > budget:
        return []
    slabs, tails = 0, []
    for klass, (size, count) in enumerate(zip(sizes, counts)):
        if size > usable:
            return []
        full, tail = divmod(count, usable // size)
        slabs += full + bool(tail)
        if tail and size not in kept_sizes:
            tails.append((size, klass, tail))
    if len(tails) < 2:
        return []
    layouts, room = [], []
    for size, klass, count in sorted(tails, reverse=True):
        while count:
            dest = min((i for i, free in enumerate(room) if free >= size), key=room.__getitem__, default=None)
            if dest is None:
                dest = len(layouts)
                layouts.append([])
                room.append(usable)
            slots = min(count, room[dest] // size)
            layouts[dest].append((klass, slots))
            room[dest] -= slots * size
            count -= slots
    saving = len(tails) - len(layouts)
    if saving <= 0 or (slabs - saving) * ELASTIC_SLAB > budget:
        return []
    return [layout for layout in layouts if len(layout) > 1]  # ordinary slabs supply the single-size runs


_table_streams = {}  # device -> the stream of the expert tables' copies when a parked model gives back slabs (Residency._give_back)


def _table_stream(device):
    stream = _table_streams.get(device)
    if stream is None:
        stream = _table_streams[device] = torch.cuda.Stream(device)
    return stream


class _Slab:
    """GPU memory for aligned expert slots. A zero size denotes a planned tail with slots of several sizes."""
    __slots__ = ("tensor", "base", "nbytes", "size", "members", "id")

    def __init__(self, size, identifier):
        with allocator.weight_allocations():  # expert copies are weights: out of the measures of working memory (offload._work_switch, the attention kit)
            self.tensor = torch.empty(ELASTIC_SLAB, dtype=torch.uint8, device="cuda")
        self.base, self.nbytes, self.size, self.members, self.id = self.tensor.data_ptr(), ELASTIC_SLAB - 4096, size, set(), identifier


PAGES_RELEASED = 512  # about 1 GiB: fewer experts are not worth a call


class _Slot:
    """The GPU copies of an expert in a slab: a mapping of its tensor names to GPU tensors, made when asked (decoding reads addresses)."""
    __slots__ = ("slab", "offset", "parts")

    def __init__(self, slab, offset, parts):
        self.slab, self.offset, self.parts = slab, offset, parts

    def __getitem__(self, name):
        for part, start, nbytes, dtype, shape in self.parts:
            if part == name:
                return self.slab.tensor[self.offset + start:self.offset + start + nbytes].view(dtype).view(shape)
        raise KeyError(name)

    def __iter__(self):
        return (part[0] for part in self.parts)

    def keys(self):
        return list(self)

    def values(self):
        return [self[name] for name in self]

    def items(self):
        return [(name, self[name]) for name in self]


_residencies = weakref.WeakSet()


def complete_residencies(graphs):
    """Graph key of a model's own graphs (cuda_graphs.register_key(scoped=True)): whether its banks skip their doorbell jobs while every expert is in VRAM
    (RoutedExperts.doorbell_free) and have them all there now. Its decoding graphs are captured without the CPU's part, so a placement that lets one expert
    out leads to other graphs; the graphs of other models (a generation running while this one is parked) keep theirs."""
    manager = None if graphs.manager is None else graphs.manager()
    return tuple(sorted(residency.model_id for residency in _residencies if residency.model_id == graphs.name and residency.manager() is manager
                        and residency.doorbell_free and residency.complete()))


cuda_graphs.register_key(complete_residencies, scoped=True)


class Residency:
    def __init__(self, manager, model_id, expert_banks, budget, dynamic):
        self.manager = weakref.ref(manager)
        self.model_id = model_id
        self.banks = list(expert_banks.values())
        self.bank_blocks = {}
        blocks = getattr(manager, "blocks_of_modules_sizes", {})
        for name, bank in expert_banks.items():
            while name and model_id + "/" + name not in blocks:
                name = name.rpartition(".")[0]
            if name:
                self.bank_blocks[bank] = name
        self.sizes = {bank: bank.expert_nbytes for bank in self.banks}
        self.row_banks = {bank for bank in self.banks if any(isinstance(getattr(bank, name), FileRows) for name in bank.expert_tensor_names)}
        self.row_cache = None
        self.budget = budget
        self.dynamic = dynamic
        self.thread = None
        self.changing = False
        self.loaded = {}  # (bank, expert) with a GPU copy, in ranking order
        self.nbytes = 0
        self.applied = None  # number of ranked experts of the placement prepare() applied; None once the placement changed otherwise
        self.started = False
        self.pressure_ceiling = None
        self.pinned = {}  # (bank, expert) -> checkpoint name -> pinned copy, the source of its uploads (pin())
        self._pinned_holder = None
        self.locked = set()  # the banks whose checkpoint tensors were pinned whole, in place (pin_banks())
        self.hot, self.hot_buffers = {}, []  # (bank, expert) -> [(offset in its slot, address, bytes)] of its locked copy (pin_hot()); the buffers holding them
        self.stream_pinned = {}  # bank -> [(experts, locked copy in the stream's batch layout)]: the experts it streams, sent whole from locked RAM (pin_stream())
        self.upload_staging = [pinned.Buffer("experts") for _ in range(2)]  # the two locked buffers of _upload, kept until close()
        self.stream, self.stream_staging = None, [pinned.Buffer("experts") for _ in range(expert_stream.STAGING_SLOTS)]
        self.ring_timing = None
        backlog = expert_stream.READ_BACKLOG if (read_ahead._stream_reads or self.row_banks) and read_ahead.direct_mode() == "auto" else 0
        self.read_staging = [pinned.Buffer("experts") for _ in range(expert_stream.READ_AHEAD_SLOTS + backlog)]
        self.extra_read_staging = []
        self.cache_scratch = pinned.Buffer("experts")
        self.pool_parts, self.pool_names, self.pool_seen = {}, 0, {}  # bank -> [(entry name in the pinned pool, experts, future of its entry)]: the batches it streamed that stay locked; entry name -> (the share of it read by a short pass, the tokens of that pass)
        self.pages_released, self.pages_checked, self.pages_thread = set(), 0.0, None  # release_copied_pages: the experts done, when RAM was last checked, the thread at work
        self.parked_copies = {}  # shared-memory GPU, a parked model: (bank, expert) -> (locked copy of its slab, slot offset in it) of the experts its slabs gave back, restored from there (restore)
        self.cache_plan, self.cache_report = None, None  # _file_banks: bank -> passes that read it through the mapping since the model's load
        self.previous_cache = None  # last dense stream's choices, even if ordinary block placement invalidates the plan
        self.adapt_calls, self.adapt_due, self.adapt_counted, self.swapped = 0, False, 0, 0
        self.rank_of = None
        self.elastic = ELASTIC and all(bank.reports_usage for bank in self.banks) and getattr(manager.models[model_id], "_lm_engine_adaptive_experts", False)
        if self.elastic and self.row_banks:
            raise ValueError("Adaptive CPU expert placement needs addressable tensors. Load this model without expert_rows.")
        # Every prefix spreads individual experts across layers; no whole-bank minimum. With priorities, the most used experts of all
        # layers come first (equal priorities keep this order).
        self.ranking = [(bank, expert) for expert in range(max(bank.num_experts for bank in self.banks)) for bank in self.banks if expert < bank.num_experts]
        if any(bank.expert_priority is not None for bank in self.banks):
            order = {item: position for position, item in enumerate(self.ranking)}
            priority = lambda item: 0.0 if item[0].expert_priority is None else float(item[0].expert_priority[item[1]])
            self.ranking.sort(key=lambda item: (-priority(item), order[item]))
        self.cumulative = list(itertools.accumulate(self.sizes[bank] for bank, _ in self.ranking))
        for bank in self.banks:
            bank._residency = weakref.ref(self)
        if self.elastic:
            self._init_elastic()
        memory_pressure.register(self, priority=0)
        self.doorbell_free = any(bank.doorbell_free for bank in self.banks) and self.elastic
        self.counts = self.counts_host = self.counts_memory = self.counts_event = None
        self.count_views = {}
        _residencies.add(self)

    def counter(self, bank):
        """int32 [experts] on the device: the pairs routed to each expert of the bank by passes without a doorbell job, since the last fold_counts()."""
        return self.count_views[bank]

    def fold_counts(self):
        """Between passes: the device counts into the routing counts the rounds read (all_usage), as the CPU jobs would have added them. Asynchronous: the copy of the counts
        to locked RAM is read at a later call once its event has passed (the counts lag by a few passes), the device counts restart from zero after the copy, in stream order."""
        if self.counts is None:
            return
        if self.counts_event is not None:
            if not self.counts_event.query():
                return
            self.all_usage += self.counts_host.numpy().astype(np.uint32)
            self.counts_event = None
        with torch.inference_mode():
            self.counts_host.copy_(self.counts, non_blocking=True)  # read only after counts_event: a synchronized path into locked RAM
            self.counts.zero_()
        self.counts_event = torch.cuda.Event()
        self.counts_event.record()

    def complete(self):
        """Every expert of its banks has its GPU copy, its flag and its row of the address table (they change together, between passes)."""
        return len(self.loaded) == len(self.ranking)

    def streamed_bytes(self):
        """The bytes of the experts without a GPU copy: what a pass of many tokens reads through its stream, once per pass."""
        return sum(int(np.count_nonzero(bank._flags == 0)) * size for bank, size in self.sizes.items())

    def close(self):
        _residencies.discard(self)
        if self.pages_thread is not None:
            self.pages_thread.join()
        self.unload()
        self.release_execution()
        self.pinned, self._pinned_holder, self.pool_parts, self.hot = {}, None, {}, {}
        for buffer in self.hot_buffers:
            pinned.retire(buffer)
        self.hot_buffers = []
        for parts in self.stream_pinned.values():
            for _, buffer in parts:
                pinned.retire(buffer)
        self.stream_pinned = {}
        for buffer in self.upload_staging + self.stream_staging + self.read_staging + [self.cache_scratch]:
            buffer.release()
        memory_pressure.unregister(self)
        if self.elastic:
            allocator.before_graph_warmup(self._room_for_capture, remove=True)
            if self.round_thread is not None:
                self.round_thread.shutdown()
        for bank in self.banks:
            bank._residency = None
            bank.gpu_branch = False

    def _init_elastic(self):
        """The banks of a model that follows its routing: one array of each kind for all of them, which the banks and their compute backends read through views, so that a round works on all the
        banks at once; one table of GPU addresses, which graphs read in place."""
        counts = [bank.num_experts for bank in self.banks]
        self.first = dict(zip(self.banks, itertools.accumulate([0] + counts)))
        total = sum(counts)
        self.all_flags, self.all_usage = np.zeros(total, dtype=np.uint8), np.zeros(total, dtype=np.uint32)
        self.seen, self.heat, self.slow = np.zeros(total, dtype=np.uint32), np.zeros(total, dtype=np.float32), np.zeros(total, dtype=np.float32)
        self.bank_of = np.repeat(np.arange(len(self.banks)), counts)
        self.size_of = np.repeat(np.array([self.sizes[bank] for bank in self.banks], dtype=np.int64), counts)
        self.scale = (self.size_of.mean() / self.size_of).astype(np.float32)  # counts per byte, in units of pairs of an average expert: a place is bytes
        self.prior = np.zeros(total, dtype=np.float32)  # the ranking, between 0 and 1: what decides between experts of equal counts
        self._read_ranking()
        for bank, count in zip(self.banks, counts):
            start = self.first[bank]
            bank._flags, bank._usage = self.all_flags[start:start + count], self.all_usage[start:start + count]
            bank.resident_flags, bank.usage = torch.from_numpy(bank._flags), torch.from_numpy(bank._usage)
            bank.gpu_branch = True
        self.table = self.table_host = self.table_memory = None
        self.table_views, self.table_dirty, self.out_of_room = {}, False, False
        self.trimmed = -ELASTIC_TRIM_ROUNDS
        self.last_round, self.next_round, self.plan_due, self.round_room, self.arrivals = 0, 0, False, 0, None
        self.round_seconds, self.rounds_done, self.moved_slabs = 0.0, 0, 0  # what rounds cost on the thread that runs them; slabs moved between sizes
        self.batch, self.round_thread, self.round_events, self.pass_done = None, None, [None, None], None
        # one size of slot per size of expert: tensors one after the other, aligned
        self.parts, self.sources, sizes = {}, {}, []
        for bank in self.banks:
            parts, sources, start = [], [], 0
            for name in bank.expert_tensor_names:
                tensor = getattr(bank, name)
                nbytes = tensor[0].numel() * tensor.element_size()
                parts.append((name, start, nbytes, tensor.dtype, tensor.shape[1:]))
                sources.append((start, tensor.data_ptr(), nbytes))
                start += -(-nbytes // 256) * 256
            self.parts[bank], self.sources[bank] = parts, sources
            sizes.append(start)
        self.slot_bytes = sorted(set(sizes))
        self.slot_size = dict(zip(self.banks, sizes))
        self.level2 = LEVEL2 and torch.version.hip is None
        self.level2_store = _Level2(self, total) if self.level2 else None
        if self.level2:  # read by the host jobs: see _Level2
            self.level2_sources, self.level2_remote, self.level2_device = self.level2_store.sources, self.level2_store.remote, self.level2_store.device
        self.share, self.share_percent = None, None
        self.class_of = np.repeat(np.array([self.slot_bytes.index(size) for size in sizes]), counts)
        self.class_members = [np.flatnonzero(self.class_of == klass) for klass in range(len(self.slot_bytes))]
        self.capacity = [(ELASTIC_SLAB - 4096) // size for size in self.slot_bytes]
        self.placed_once = False
        self.block_sizes = None
        self.kept_sizes = {size for bank, size in zip(self.banks, sizes) if bank.keep_resident}  # slots of the banks whose experts stay in VRAM
        self.slabs, self.free_slots, self.slab_of, self.next_slab = {}, [[] for _ in self.slot_bytes], np.full(total, -1, dtype=np.int64), 0
        self.slabs_ahead = None  # a placement on a shared-memory GPU: class of slot -> futures of the slabs being made for it (_upload_slots)
        self.round_staging = [pinned.Buffer("experts", granularity=16 << 20) for _ in range(2)]
        self.staging_refused = False  # (said once: no locked RAM for the copies of the rounds)
        allocator.before_graph_warmup(self._room_for_capture)

    def _read_ranking(self):
        for position, (bank, expert) in enumerate(self.ranking):
            self.prior[self.first[bank] + expert] = 1 - position / len(self.ranking)

    def pointers(self, bank, device):
        """The bank's rows of the table of GPU addresses (int64 [experts, tensors], zero without a GPU copy). The table stays at its address while the model is loaded: graphs read the placement there.
        Each bank has its own region, as wide as its format has tensors (banks of several formats in one model: each format's kernels read their own row layout)."""
        if self.table is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("The GPU expert pointer table must be prepared before graph capture")
            rows = len(self.all_flags)
            shapes = {item: (item.num_experts, len(item.expert_tensor_names)) for item in self.banks}
            offsets = dict(zip(self.banks, np.cumsum([0] + [n * w for n, w in shapes.values()]).tolist()))
            total = sum(n * w for n, w in shapes.values())
            memory = pinned.empty(total * 8, "experts")
            if memory is None:
                raise RuntimeError(f"Unable to lock {total * 8 / 2**20:.1f} MB of RAM for the expert table of {self.model_id}")
            self.table_memory = memory
            with torch.inference_mode(False):
                self.table_host = memory.view(torch.int64)
                with allocator.normal_allocations():
                    self.table = torch.empty(total, dtype=torch.int64, device=device)
                    if self.doorbell_free:  # the routing of the passes without a doorbell job, counted on the device (fold_counts); read by the graphs in place, as the table
                        self.counts = torch.zeros(rows, dtype=torch.int32, device=device)
                self.table_views = {item: self.table[offsets[item]:offsets[item] + n * w].view(n, w) for item, (n, w) in shapes.items()}
                if self.doorbell_free:
                    self.counts_memory = pinned.empty(rows * 4, "experts")
                    if self.counts_memory is None:
                        raise RuntimeError(f"Unable to lock {rows * 4} bytes of RAM for the expert counts of {self.model_id}")
                    self.counts_host = self.counts_memory.view(torch.int32)
                    self.count_views = {item: self.counts[self.first[item]:self.first[item] + item.num_experts] for item in self.banks}
            self.table_host.zero_()
            self.table_rows = {item: self.table_host[offsets[item]:offsets[item] + n * w].view(n, w).numpy() for item, (n, w) in shapes.items()}
            for (item, expert) in self.loaded:
                self.write_row(item, expert, item._resident[expert])
            self.table_dirty = True
            self.flush_table()
            if self.level2 and self._expert_room() < LEVEL2_VRAM_BELOW * self.cumulative[-1]:
                self._init_share(device)
        return self.table_views[bank]

    def _init_share(self, device):
        """The GPU's share of the misses: a ring of VRAM slots that the format's library fills with experts of locked RAM for the host jobs (format.share_ring: a helper process on Windows, a
        thread elsewhere), and per bank a table of the addresses of the experts the GPU computes from there, written by the GPU from the rows the job leaves in mapped RAM. Made with the address
        table, outside graph capture, and freed with it: the doorbell jobs made from then on hold them."""
        total, format = len(self.all_flags), self.banks[0].format
        with torch.inference_mode(False), allocator.normal_allocations():  # read by the graphs, not graph scratch
            tables = torch.zeros(total, 3, dtype=torch.int64, device=device)
        ring = format.share_ring(max(self.slot_bytes), SHARE_SLOTS, device) if SHARE_MODE == "copies" else None
        if ring is not None:  # the sections of level 2 mapped by the helper now, while the prompt is read, before the first copies need them
            ring.prepare([section for _, _, section, _ in self.level2_store.entries.values() if section is not None])
        self.share, self.share_percent = (ring, tables), SHARE_PERCENT
        for bank in self.banks:
            first = self.first[bank]
            bank.cpu_share = bank.format.cpu_share(dict(sources=self.level2_sources.ctypes.data + 8 * first, offsets=[part[1] for part in self.parts[bank]], slot_bytes=self.slot_size[bank],
                                                        ring=None if ring is None else ring.handle, fraction=SHARE_PERCENT / 100, experts=bank.num_experts,
                                                        remote_sources=self.level2_remote.ctypes.data + 8 * first, device_sources=self.level2_device.ctypes.data + 8 * first))
            bank.gpu_share = None if bank.cpu_share is None else tables[first:first + bank.num_experts]
            bank.share_early = ring is None or ring.remote

    def _pause_share(self, paused):
        """A GPU with one copy engine (WDDM) serves the placement's copies and the share's in turn, by slices of about a millisecond: the share asks for
        none while the placement's copies are on their way, the GPU would wait for them in every layer."""
        if self.share is not None and self.share[0] is not None:
            self.share[0].pause(paused)

    def _free_share(self):
        """Once the doorbell jobs are released and nothing in flight asks for copies."""
        if self.share is not None:
            for bank in self.banks:
                bank.cpu_share = bank.gpu_share = None
            ring, self.share = self.share[0], None  # the rounds from now on ask no ring
            if ring is not None:
                if ring.remote and self.level2_store is not None:
                    self.level2_store.settle(ring)  # its fills done published, the others given up
                ring.close()
                if ring.remote:
                    from . import offload
                    offload.close_file_mappings()  # no helper maps them now

    def share_stats(self):
        """(experts in locked RAM, their bytes, copies asked for, landed in time, experts missing VRAM, host jobs, first failure) since the share was made."""
        shares = [bank.cpu_share for bank in self.banks if bank.cpu_share is not None]
        sizes = np.asarray(self.slot_bytes, dtype=np.int64)[self.class_of]
        held = self.level2_sources != 0
        return (int(held.sum()), int(sizes[held].sum()), sum(share.asked for share in shares), sum(share.landed for share in shares), sum(share.missing for share in shares),
                sum(share.jobs for share in shares), next((share.status for share in shares if share.status), 0))

    def write_row(self, bank, expert, tensors):
        if self.table_host is not None:
            row = self.table_rows[bank][expert]
            row[:] = 0
            if tensors is not None:
                row[:len(tensors.parts)] = [tensors.slab.base + tensors.offset + part[1] for part in tensors.parts]
            self.table_dirty = True

    def flush_table(self):
        """To the GPU, on this thread's stream: what follows on it reads the new placement. Whoever writes the rows has synchronized the GPU before, nothing in flight reads them."""
        if self.table_dirty:
            with torch.inference_mode():
                self.table.copy_(self.table_host, non_blocking=True)
            self.table_dirty = False

    def _clear_graphs(self):
        manager = self.manager()
        graphs = manager.cuda_graphs.get(self.model_id)
        if graphs is not None:
            graphs.clear()

    def _nonexpert_bytes(self):
        manager = self.manager()
        return sum(size for name, size in manager.blocks_of_modules_sizes.items() if name == self.model_id or name.startswith(self.model_id + "/"))

    def placeable(self):
        """The ranked experts this residency could ever place: within its budget, or (dynamic) within the whole VRAM beside the ordinary
        blocks of the model and its co-tenants."""
        return self.ranking[:bisect.bisect_right(self.cumulative, self._expert_room())]

    def _expert_room(self):
        if self.dynamic:
            manager = self.manager()
            cotenants = manager.cotenants_map.get(self.model_id, ())
            model_ids = set(manager.models if cotenants == "*" else (self.model_id, *cotenants))
            ordinary = sum(size for name, size in manager.blocks_of_modules_sizes.items() if name.split("/", 1)[0] in model_ids)
            return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory - ordinary - MARGIN
        return max(0, self.budget - self._nonexpert_bytes()) if self.budget else 0

    def pin(self, pin_module):
        """Pinned copies of the experts this residency could place, in ranking order and as far as the reserved RAM left by the models
        allows (pin_module(module, name) pins a module's parameters and stops there): their uploads become plain transfers. The banks
        keep their pageable sources, which the CPU backend reads."""
        experts = self.placeable()
        if not experts:
            return
        holder = nn.Module()
        for index, (bank, expert) in enumerate(experts):
            for name in bank.expert_tensor_names:
                holder.register_parameter(f"{index}_{name}", nn.Parameter(getattr(bank, name)[expert], requires_grad=False))
        pin_module(holder, f"{self.model_id} experts")
        for index, item in enumerate(experts):
            tensors = {name: getattr(holder, f"{index}_{name}").data for name in item[0].expert_tensor_names}
            tensors = {name: tensor for name, tensor in tensors.items() if tensor.is_pinned()}
            if tensors:
                self.pinned[item] = tensors
        self._pinned_holder = holder

    def pin_banks(self, pin_module):
        """Its banks pinned whole, in place, as far as the reserved RAM allows (pin_module(module, name) moves a module's tensors into locked
        RAM): every reader of their checkpoint tensors (the CPU backend, the uploads, the streams) then reads locked RAM, which no RAM need
        of another model takes back. Called at profile time, before any compute job holds their addresses."""
        if self.row_banks:
            return  # the following pin() and pin_stream() passes fill locked copies by row
        holder = nn.Module()
        for index, bank in enumerate(self.banks):
            holder.add_module(str(index), bank)  # (a second parent: the banks stay in their model)
        pin_module(holder, f"{self.model_id} experts")
        self.locked = {bank for bank in self.banks if all(getattr(bank, name).is_pinned() for name in bank.expert_tensor_names)}
        if self.elastic:  # the sources of its copies, read when it was made
            self.sources = {bank: [(start, getattr(bank, name).data_ptr(), nbytes) for (start, _, nbytes), name in zip(self.sources[bank], bank.expert_tensor_names)] for bank in self.banks}

    def pin_hot(self, budget, cap, loading_callback=None):
        """Locked copies of its most used experts, in ranking order, up to budget bytes (0: those it could place in VRAM, placeable()) and the
        reserved RAM left (cap): placing them in VRAM again after other models took it copies them from locked RAM, never from the drive. The
        banks keep their mapped tensors, which the CPU backend reads."""
        if self.row_banks:
            return  # pin() handles stacked rows without doing address arithmetic on them
        experts = self.placeable() if budget <= 0 else self.ranking[:bisect.bisect_right(self.cumulative, budget)]
        layout = {}
        for bank in self.banks:  # (offset in its slot, address of the bank's tensor, bytes of one expert) of each part: the slot layout of the placement
            if self.elastic:
                layout[bank] = self.sources[bank]
                continue
            parts, start = [], 0
            for name in bank.expert_tensor_names:
                tensor = getattr(bank, name)
                parts.append((start, tensor.data_ptr(), tensor[0].numel() * tensor.element_size()))
                start += -(-parts[-1][2] // 256) * 256
            layout[bank] = parts
        slot = lambda bank: layout[bank][-1][0] + -(-layout[bank][-1][2] // 256) * 256
        groups, group, size = [], [], 0
        for item in experts:  # buffers of about HOT_BUFFER bytes: few registrations
            if group and size + slot(item[0]) > HOT_BUFFER:
                groups.append((group, size))
                group, size = [], 0
            group.append(item)
            size += slot(item[0])
        if group:
            groups.append((group, size))
        for number, (group, size) in enumerate(groups):
            buffer = pinned.empty(size, "experts", cap)
            if buffer is None:
                break
            base, offset, moves = buffer.data_ptr(), 0, []
            for bank, expert in group:
                self.hot[(bank, expert)] = [(start, base + offset + start, nbytes) for start, _, nbytes in layout[bank]]
                moves += [(offset + start, address + expert * nbytes, nbytes) for start, address, nbytes in layout[bank]]
                if not self.elastic:  # the source of its uploads (_upload)
                    self.pinned[(bank, expert)] = {name: buffer[offset + start:offset + start + nbytes].view(getattr(bank, name).dtype).view(getattr(bank, name).shape[1:])
                                                   for name, (start, _, nbytes) in zip(bank.expert_tensor_names, layout[bank])}
                offset += slot(bank)
            _copy_moves(base, moves)
            self.hot_buffers.append(buffer)
            if loading_callback is not None:
                loading_callback.report("Pinning", number + 1, len(groups), f"{self.model_id} experts")
                loading_callback.check_abort()
        if experts:
            tqdm.write(f"Expert Residency - {self.model_id}: {len(self.hot)}/{len(self.ranking)} Most Used Experts Pinned to Reserved RAM "
                       f"({sum(buffer.numel() for buffer in self.hot_buffers) / 2**30:.1f} GiB)")

    def _expert_parts(self, bank, expert):
        """(offset in its slot, address, bytes) of each part of an expert: its locked copy (pin_hot()) or its bank's tensors."""
        return self.hot.get((bank, expert)) or [(start, address + expert * nbytes, nbytes) for start, address, nbytes in self.sources[bank]]

    def pin_stream(self, cap, loading_callback=None):
        """Locked copies of the experts this residency streams (those it cannot place), by batches in the stream's layout, as far as the
        reserved RAM (cap) allows once everything pinned before has its share: the models' blocks and the experts it places are pinned
        first, these last. A pass then sends such a batch whole from locked RAM, one transfer without a CPU copy (the pageable checkpoint
        goes through the CPU copies into the staging buffers at about 16 GB/s). Spread whole banks over the pass, then use any remaining
        room for individual batches. The checkpoint pages of a batch leave the working set once copied, when RAM is short."""
        from . import offload
        placeable = set(self.placeable())
        batches, sizes, streamed = {}, {}, 0
        def locked_size(batch):
            return -(-batch.nbytes // pinned.PAGE) * pinned.PAGE
        for bank in self.banks:
            if bank in self.locked:  # pinned whole already
                continue
            experts, count = np.array([expert for expert in range(bank.num_experts) if (bank, expert) not in placeable], dtype=np.int64), expert_stream.batch_experts(bank)
            if len(experts):
                streamed += len(experts)
                batches[bank] = [expert_stream._Batch(bank, experts[start:start + count], 0) for start in range(0, len(experts), count)]
                sizes[bank] = sum(map(locked_size, batches[bank]))
        room = pinned.room(cap) if cap > 0 else sum(sizes.values())
        whole = set(offload._spread_share(list(batches), sizes, room))
        selected = []
        for bank in sorted(batches, key=lambda bank: bank not in whole):
            for batch in batches[bank]:
                size = locked_size(batch)
                if size <= room:  # a shorter last batch can still fit
                    selected.append(batch)
                    room -= size
        for number, batch in enumerate(selected):
            buffer = pinned.empty(batch.nbytes, "experts", cap)
            if buffer is None:
                break
            expert_stream._copy_batch(buffer, batch, file=expert_stream.file_reads())
            drop_behind([(source, nbytes) for source, nbytes, _ in batch.runs])
            self.stream_pinned.setdefault(batch.bank, []).append((batch.experts, buffer))
            if loading_callback is not None:
                loading_callback.report("Pinning", number + 1, len(selected), f"{self.model_id} experts")
                loading_callback.check_abort()
        held = sum(len(members) for parts in self.stream_pinned.values() for members, _ in parts)
        if batches:
            tqdm.write(f"Expert Residency - {self.model_id}: {held}/{streamed} Streamed Experts Pinned to Reserved RAM")

    def _pinned_batches(self, bank, experts):
        """For a stream: its batches pinned by pin_stream() that it sends whole (two thirds of their experts wanted at least) and the experts left."""
        wanted = np.zeros(bank.num_experts, dtype=bool)
        wanted[experts] = True
        whole = []
        for members, buffer in self.stream_pinned.get(bank, ()):
            if 3 * np.count_nonzero(wanted[members]) >= 2 * len(members):
                whole.append((members, buffer))
                wanted[members] = False
        return whole, np.flatnonzero(wanted)

    def _read_slot(self, buffer):
        from . import offload
        cap = self.manager().max_reservable_memory
        if buffer.tensor is None:
            pending = offload._pool.reserved()
            if not pinned.fits(REGION_BYTES + pending, cap) or offload.psutil.virtual_memory().available < offload._stream_floor(self.manager(), self.model_id) + pending + REGION_BYTES:
                return None
        return buffer.get(REGION_BYTES, cap)

    def _grow_read_slots(self, limit=expert_stream.MAX_EXTRA_SLOTS):
        """Only after repeated stalls. Recheck both budgets for each new destination."""
        slots = []
        with torch.inference_mode(False):
            for _ in range(min(expert_stream.READ_GROWTH, limit - len(self.extra_read_staging))):
                buffer = pinned.Buffer("experts")
                slot = self._read_slot(buffer)
                if slot is None:
                    break
                self.extra_read_staging.append(buffer)
                slots.append(slot)
        return slots

    def _retire_read_slots(self):
        for buffer in self.extra_read_staging:
            buffer.release()
        self.extra_read_staging.clear()

    def _charge_read_slots(self, file_banks, need):
        """An enlarged queue can outlive the pass that sized the file cache.
        Give back its share of mapped pages once, keeping the other groups warm."""
        from . import offload
        credit = len(self.extra_read_staging) * REGION_BYTES - self.read_cache_charge
        if credit <= 0 or self.elastic or self.stream_pinned or not self.cache_plan:
            return
        sizes = {bank: int(np.count_nonzero(bank._flags == 0)) * self.sizes[bank]
                 for bank in self.cache_plan if bank.dense_pass}
        sizes = {bank: size for bank, size in sizes.items() if 0 < size <= credit}
        if not sizes:
            return
        # Round the smaller of the shortage and the new slots up to whole banks.
        # Charge actual bytes so repeated pressure cannot erode the cache each pass.
        budget = min(need, credit) + max(sizes.values()) - 1
        give = offload._spread_share(list(sizes), sizes, budget)
        leaves = [(start, end - start) for bank in give for start, end in self._stream_spans(bank, None)[0]]
        pages = offload._mapped_pages(leaves)
        if not pages:
            return
        offload._drop_mapped_pages(pages)
        for bank in give:
            del self.cache_plan[bank]
            file_banks.add(bank)
            self.read_cache_charge += sizes[bank]

    def _trim_read_slots(self, file_banks):
        """Between passes, let the GPU copies shed their backing pages first.
        Give back only the extra slots needed to restore the RAM floor."""
        if not self.extra_read_staging or os.name != "nt":
            return
        from . import offload
        floor = offload._stream_floor(self.manager(), self.model_id)
        if offload.psutil.virtual_memory().available >= floor:
            return
        self.release_copied_pages(wait=True)
        need = floor - offload.psutil.virtual_memory().available
        if need > 0:
            self._charge_read_slots(file_banks, need)
            need = floor - offload.psutil.virtual_memory().available
        if need > 0:
            for _ in range(min(len(self.extra_read_staging), (need + REGION_BYTES - 1) // REGION_BYTES)):
                self.extra_read_staging.pop().release()
            pinned.collect()

    def _read_slots(self, banks):
        """Optional slots for a long pass with checkpoint reads. Leave room for promised weights, pool entries and the RAM floor.
        Reuse already locked slots even when the pass has filled the file cache since their allocation."""
        # A bank absent from the file cache can already be entirely in VRAM or reserved RAM.
        if not any(np.count_nonzero(bank._flags == 0) > sum(len(ids) for ids, _ in self.stream_pinned.get(bank, ())) for bank in banks):
            return []
        slots = []
        with torch.inference_mode(False):
            for buffer in self.read_staging:
                slot = self._read_slot(buffer)
                if slot is None:
                    break
                slots.append(slot)
        return slots

    def _stream_spans(self, bank, kept):
        """Only checkpoint rows needed by the stream. VRAM and locked batches can leave holes anywhere in a bank."""
        rows = np.flatnonzero(bank._flags == 0)
        whole = ()
        if kept is not None:
            whole, rows = kept(bank, rows)
        if not len(rows):
            return [], bool(whole)
        breaks = np.flatnonzero(np.diff(rows) != 1) + 1
        runs = [(int(part[0]), int(part[-1]) + 1) for part in np.split(rows, breaks)]
        spans = []
        for name in bank.expert_tensor_names:
            tensor = getattr(bank, name)
            base = tensor.data_ptr()
            if read_ahead.in_view(base):
                stride = tensor.numel() // bank.num_experts * tensor.element_size()
                spans.extend((base + start * stride, base + stop * stride) for start, stop in runs)
        return spans, bool(whole)

    @staticmethod
    def _prefer_warm_neighbors(entries, sizes, selected, resident):
        """A small change in room can shift every other bank in the spread. Move a
        cold choice at most one place to reuse a warm bank at the same byte cost."""
        chosen = set(selected)
        for i, bank in enumerate(entries):
            if bank not in chosen or 2 * resident[bank] >= sizes[bank]:
                continue
            for other in entries[max(0, i - 1):i + 2]:
                # Require at least half a bank gained. A few shared pages or
                # scales already touched on load should not decide placement.
                if other not in chosen and sizes[other] == sizes[bank] and 2 * (resident[other] - resident[bank]) >= sizes[bank]:
                    chosen.remove(bank)
                    chosen.add(other)
                    break
        return [bank for bank in entries if bank in chosen]

    def _file_banks(self, banks, tokens):
        """Direct reads in auto mode, a pass of many tokens (the blocks have offload._plan_cached): the banks whose experts out of VRAM
        the file cache keeps until their next pass keep their mapping, the fastest source of experts read again at every pass; those the
        RAM cannot hold beside them are read from their checkpoint at each pass and never stay in the working set, so that a pass larger
        than the RAM left no longer pushes every expert out before its next read. Spread the banks that fit over the pass together with
        those already pinned. Above POOL_RAM_FLOOR their own pages in the working set count as available (they are that cache), the pages the
        model's cached blocks have yet to bring do not. Planned at the first such pass after the model's load; a bank of the cache that a
        later pass finds out of RAM (other programs took it) is read from its checkpoint from then on. Returns the banks to read from
        their checkpoint, None where the mode decides for all of them (expert_stream.file_reads)."""
        if (tokens < expert_stream.POOL_TOKENS or read_ahead.direct_mode() != "auto" or not read_ahead.cached_reads() or not read_ahead.mapped_copies()
                or runtime.shared_memory()):
            return None
        from . import offload
        manager = self.manager()
        kept = self._pool_batches if self.elastic and self.model_id in manager.pool_models else self._pinned_batches if self.stream_pinned else None
        rows = getattr(self, "row_banks", ())
        if rows and self.row_cache is not None:
            self.row_cache.trim()
        if self.cache_plan is None:
            self.read_cache_charge = len(getattr(self, "extra_read_staging", ())) * REGION_BYTES
            order = list(dict.fromkeys([*banks, *self.banks]))
            spans, sizes, fixed = [], {}, set()
            by_bank = None
            if (os.name == "nt" and tokens >= expert_stream.AHEAD_TOKENS and not rows and not self.elastic
                    and all(getattr(bank, "dense_pass", False) for bank in order)):
                by_bank = {}
            for bank in order:
                if bank in rows:
                    members = np.flatnonzero(bank._flags == 0)
                    whole, members = kept(bank, members) if kept is not None else ((), members)
                    # The cache owns only streamed rows. Allow for each batch's sector padding.
                    sizes[bank] = len(members) * self.sizes[bank] + ((len(members) + expert_stream.batch_experts(bank) - 1) // expert_stream.batch_experts(bank)) * 65536
                    if whole and not len(members):
                        fixed.add(bank)
                    continue
                ranges, locked = self._stream_spans(bank, kept)
                if by_bank is None:
                    spans.extend(ranges)
                else:
                    by_bank[bank] = ranges
                sizes[bank] = sum(end - start for start, end in ranges)
                if locked and not ranges:
                    fixed.add(bank)
            cached = manager.cached_blocks.get(self.model_id, {})
            pages = {entry: manager._view_pages(entry) for entry in cached}
            blocks = [span for ranges in pages.values() for span in ranges]
            # A warm pass already has some of its streamed rows in the working set. Count them before deciding
            # whether the checkpoint pages behind the GPU copies have to give way.
            ram_floor = offload._stream_floor(manager, self.model_id)
            reserved = ram_floor + sum(end - start for start, end in blocks) - read_ahead.resident_bytes(blocks)
            room = offload.psutil.virtual_memory().available - reserved
            needed = sum(sizes.values())
            bank_resident = None
            if needed and room < needed:
                if by_bank is None:
                    resident = read_ahead.resident_bytes(spans, segment=1 << 20)
                else:
                    bank_resident = {bank: read_ahead.resident_bytes(ranges, segment=1 << 20) for bank, ranges in by_bank.items()}
                    resident = sum(bank_resident.values())
                room += resident
                if room < needed and os.name == "nt" and self.loaded:
                    self.release_copied_pages(wait=True, force=True)
                    room = offload.psutil.virtual_memory().available + resident - reserved
            # The ordinary plan predates expert placement. Under pressure, streamed banks come before the
            # checkpoint copies of the base and blocks already in VRAM. Keep every copy if everything fits.
            entries = [bank for bank in order if sizes[bank] or bank in fixed]
            preload = manager._preload_cache(self.model_id, pages) if pages and needed and room < needed else {}
            extra = sum(preload.values())
            if extra and os.name == "nt" and needed > room + extra:
                # Windows charges mapped pages as the pass progresses. Leave some of this secondary cache
                # available to absorb staging and working-set growth during a pass larger than RAM.
                extra -= min(extra // 3, ram_floor // 5)
            if rows:
                from . import checkpoint_rows
                floor = ram_floor + offload._pool.reserved() + pinned.promised()
                pending_slots = sum(buffer.tensor is None for buffer in self.read_staging)
                room -= floor - ram_floor + pending_slots * REGION_BYTES
            plan_room = max(0, room + extra)
            selected = offload._spread_share(entries, sizes, plan_room, fixed)
            used = sum(sizes[bank] for bank in selected)
            if preload and used > max(0, room):
                # Surrender only what the selected whole banks use. Buffered pages can stay on standby.
                # Mapped pages in the working set need an explicit release before counting their space.
                released = []
                for entry, size in preload.items():
                    if room >= used:
                        break
                    del cached[entry]
                    released.extend(pages.pop(entry))
                    room += size
                if read_ahead.resident_bytes(released):
                    offload._drop_mapped_pages(released)
                    remaining = [span for ranges in pages.values() for span in ranges]
                    pending = sum(end - start for start, end in remaining) - read_ahead.resident_bytes(remaining)
                    room = offload.psutil.virtual_memory().available + resident - ram_floor - pending
                    if room < used:
                        plan_room = max(0, room)
                        selected = offload._spread_share(entries, sizes, plan_room, fixed)
            if rows:
                private = checkpoint_rows.private_room(floor)
                if not fixed and all(bank in rows for bank in entries):
                    plan_room = min(plan_room, max(room, used))
                    def spread_native(budget, commit):
                        chosen = offload._spread_share(entries, sizes, budget)
                        return checkpoint_rows.cluster_buffered(entries, sizes, chosen, budget, commit, offload._spread_share)
                    selected = spread_native(plan_room, private)
                    cap = manager.max_reservable_memory
                    headroom = pinned.room(cap) - offload._pool.reserved() if cap else private
                    headroom = min(headroom, private) - pending_slots * REGION_BYTES
                    slots = checkpoint_rows.extra_slots(entries, sizes, selected, len(self.read_staging), REGION_BYTES, headroom)
                    if slots:
                        self.read_staging.extend(pinned.Buffer("experts") for _ in range(slots))
                        private -= slots * REGION_BYTES
                        selected = spread_native(plan_room - slots * REGION_BYTES, private)
            previous = getattr(self, "previous_cache", None)
            if by_bank is not None and previous and 0 < len(selected) < len(entries):
                # Buffered fills can be on standby, invisible to resident_bytes.
                # Prefer the last selection without crediting its bytes as free RAM.
                # Reuse the same spread when the ordinary preload changes the budget.
                if not fixed and len({sizes[b] for b in entries}) == 1:
                    old = [b for b in entries if b in previous]
                    size = sizes[entries[0]]
                    if len(old) >= len(selected):
                        selected = offload._spread_share(old, sizes, len(selected) * size)
                    else:
                        add = offload._spread_share(entries, sizes, (len(selected) - len(old)) * size, set(old))
                        chosen = set(old).union(add)
                        selected = [b for b in entries if b in chosen]
                else:
                    warm = {b: sizes[b] if b in previous else 0 for b in entries}
                    selected = self._prefer_warm_neighbors(entries, sizes, selected, warm)
            elif bank_resident and len(selected) < len(entries):
                selected = self._prefer_warm_neighbors(entries, sizes, selected, bank_resident)
            self.cache_plan = dict.fromkeys(selected, 0)
            # Keep the dictionary by reference so later evictions and slot charges
            # are reflected in the next selection. A selection is never a cache hit.
            self.previous_cache = self.cache_plan if by_bank is not None else None
            if rows:
                self.row_cache = checkpoint_rows.RowCache([b for b in selected if b in rows], sizes, floor, private)
            left = [bank for bank in order if sizes[bank] and bank not in self.cache_plan]
            report = (len(self.cache_plan), len(left))
            if rows and manager.verboseLevel >= 1 and self.cache_report != report:
                cached_rows = rows.intersection(self.cache_plan)
                buffered = len(self.row_cache.buffered)
                tqdm.write(f"Expert Residency - {self.model_id}: {len(cached_rows) - buffered} groups in private RAM, "
                           f"{buffered} through the Windows file cache, {len(rows.intersection(left))} read directly each pass")
            elif left and manager.verboseLevel >= 1 and self.cache_report != report:
                tqdm.write(f"RAM is short to keep the experts of '{self.model_id}' in the file cache: {report[0]} of its {sum(report)} groups of experts stay there "
                           f"({sum(sizes[bank] for bank in self.cache_plan) / 2**20:0.0f} MB), the {report[1]} others are read from the checkpoint at each pass")
            self.cache_report = report
        for bank in dict.fromkeys(banks):
            passes = self.cache_plan.get(bank)
            if passes is None:
                continue
            if passes and bank not in rows:
                # The placement may have changed since the plan. Probe the current streamed rows, never the GPU prefix.
                ranges, _ = self._stream_spans(bank, kept)
                if ranges:
                    start, end = max(ranges, key=lambda span: span[1] - span[0])
                    if read_ahead.disk_runs(start, min(end - start, 4 * read_ahead.COLD_SEGMENT)):
                        del self.cache_plan[bank]
                        continue
            self.cache_plan[bank] = passes + 1
        return {bank for bank in banks if bank not in self.cache_plan}

    def _stream_placement(self, file_banks):
        """Keep dense experts from the ring on their first trip to the GPU. Avoid disk
        reads first, then save host transfers with the room those banks leave."""
        manager = self.manager()
        auto = manager.auto_preload
        if (not self.dynamic or file_banks is None or self.elastic or self.row_banks or self.stream_pinned
                or allocator.active != "vmm" or auto is None or not auto.planning(self.model_id)
                or self.model_id in manager.cuda_graphs or manager.cotenants_map.get(self.model_id)
                or not all(b.dense_pass and b.expert_priority is None for b in self.banks)):
            return None
        direct = {bank: int(np.count_nonzero(bank._flags == 0)) * self.sizes[bank] for bank in file_banks}
        cached = set(self.banks).difference(direct)
        reserved = sum(direct.values())
        allowance = [0, 0]  # unused share for each source, in bytes
        current = None
        disk = False

        def retain(batch):
            nonlocal current, disk, reserved
            bank = batch.bank
            if self.pressure_ceiling is not None or not len(batch.experts):
                return
            if bank in direct or bank in cached:
                # Carry unused bytes to the next bank, keeping only whole leading
                # batches. Splitting a batch changes the order of floating point sums.
                room = auto.streamed_expert_room(self.model_id)
                disk = bank in direct
                if disk:
                    count = len(direct)
                    reserved -= direct.pop(bank)
                else:
                    # A small number of disk banks can fit with room to spare. Protect
                    # their entire remaining payload even when they arrive last.
                    room = max(0, room - reserved)
                    count = len(cached)
                    cached.remove(bank)
                carry = min(allowance[disk], room)
                allowance[disk] = carry + (room - carry) // count
                current = bank
            if bank is not current:
                return
            # Only the tensors persist. Padding between sections belongs to the ring.
            needed = len(batch.experts) * self.sizes[bank]
            if needed > allowance[disk] or bank._flags[batch.experts].any():
                current = None
                return
            allowance[disk] -= needed
            # release() records the ring reuse event after these copies. Each expert
            # owns its storage so the pressure callback can release it individually.
            stream = batch.stream
            start = batch.index % stream.regions * stream.region_bytes
            fields = [(name, getattr(bank, name), offset, stride)
                      for name, (offset, stride) in zip(bank.expert_tensor_names, batch.sections)]
            with allocator.weight_allocations():
                for i, expert in enumerate(batch.experts.tolist()):
                    tensors = {}
                    for name, source, offset, stride in fields:
                        pos = start + offset + i * stride
                        tensors[name] = stream.ring[pos:pos + stride].view(source.dtype).view(source.shape[1:]).clone()
                    bank._place(expert, tensors)
                    self.loaded[bank, expert] = None
                    self.nbytes += self.sizes[bank]
            self.applied = None
        return retain

    @contextlib.contextmanager
    def streaming(self, banks, tokens, nbytes=0, ring_bytes=None, *, ring_key=None):
        """A pass of many tokens over banks, in their order of use (a bank may come several times: the branches of a guidance), whose experts out of VRAM stream through a ring
        (mmgp.expert_stream). ring_bytes: the most VRAM the ring may take (by default up to RING_REGIONS regions, at least MIN_RING_REGIONS or ring_bytes when smaller)."""
        device = torch.device("cuda", torch.cuda.current_device())
        from shared.kernels import expert_dense_triton
        if not all(expert_dense_triton.supported(device) if bank.dense_pass else bank.format.gpu_pass_supported(device) for bank in banks):
            yield None
            return
        if runtime.shared_memory() and self.elastic and not self.placed_once:
            # a first pass (a new conversation's prompt): the placement its first layer would start is made now, before the stream plans its
            # batches. Planned first, the stream copied every expert missing at that moment through the mapping while the placement read
            # them from the drive too: Flash-Next's first prompt of 6K tokens read its 47 GB twice (23 s, and 43 GB of RAM in the working set)
            self.place()
        self.release_copied_pages()
        with torch.inference_mode(False):  # reused by the passes that follow, whatever their inference mode
            staging = [buffer.get(REGION_BYTES) for buffer in self.stream_staging]
        if None in staging:  # the reserved RAM refuses them: each bank uploads its experts for itself
            yield None
            return
        most = expert_stream.RING_REGIONS if ring_bytes is None else max(1, ring_bytes // REGION_BYTES)
        least = min(expert_stream.MIN_RING_REGIONS, most)
        free = self._ring_room() - nbytes
        if all(bank._flags.all() for bank in banks) and nbytes <= runtime.free_vram() - memory_pressure.HEADROOM:
            # every expert has its GPU copy and the pass's own memory fits (many allocations: the chunks the allocator holds unused serve them too): nothing
            # streams, so no expert leaves to make room for a ring (an expert that leaves under pressure during the pass is uploaded for itself)
            least, free = 0, max(free, REGION_BYTES * expert_stream.MIN_ALLOCATED_REGIONS)
        if self.elastic and free < REGION_BYTES * least:
            self._give_back(REGION_BYTES * least - free)
            self._room(trim=True)  # what the experts left goes back to the driver: the ring is one allocation
            free = self._ring_room() - nbytes
        elif (free < REGION_BYTES * least and not self.elastic and allocator.active == "vmm"
              and tokens >= expert_stream.AHEAD_TOKENS and read_ahead.direct_mode() == "auto"
              and all(bank.dense_pass for bank in banks) and not cuda_graphs.recording() and not torch.cuda.is_current_stream_capturing()):
            # Even with fixed placement the previous ring and activations can still be in the allocator's cache.
            # _ring_room excludes them. Return unused memory and measure again before
            # abandoning read-ahead for synchronous uploads of individual experts.
            self._room(trim=True)
            free = self._ring_room() - nbytes
            least = min(least, expert_stream.MIN_ALLOCATED_REGIONS)
        if free < REGION_BYTES * least:  # no room for the ring: as above
            yield None
            return
        pool = self.elastic and self.model_id in self.manager().pool_models
        regions, kept, share = min(most, free // REGION_BYTES), self._pool_batches if pool else self._pinned_batches if self.stream_pinned else None, expert_stream.CPU_SHARE if tokens < expert_stream.AHEAD_TOKENS and all(bank.format.pass_shares() for bank in banks) else 0.0
        sent = self._pool_ahead(banks, tokens) if pool and tokens < expert_stream.AHEAD_TOKENS else None
        note = (lambda bank, routed, routing: self._pool_note(bank, routed, tokens)) if pool and tokens < expert_stream.AHEAD_TOKENS else None
        file_banks = self._file_banks(banks, tokens)
        adaptive = False
        if tokens >= expert_stream.AHEAD_TOKENS:
            readers = banks if expert_stream.file_reads() is True else file_banks
            if readers:
                slots = self._read_slots(readers)
                staging.extend(slots)
                # Private row caches size their queue separately against commit.
                adaptive = (bool(file_banks) and not self.row_banks and read_ahead._stream_reads
                            and len(slots) == len(self.read_staging) and not cuda_graphs.recording()
                            and not torch.cuda.is_current_stream_capturing())
                if adaptive:
                    self._trim_read_slots(file_banks)
                    staging.extend(buffer.tensor for buffer in self.extra_read_staging)
        events = None
        if ring_key is not None and tokens == ring_key[0] and all(bank.dense_pass for bank in banks):
            from .expert_plan import RingTiming
            if self.ring_timing is None:
                self.ring_timing = RingTiming()
            events = self.ring_timing.begin(ring_key)
        self.stream = expert_stream._Lanes(device, banks, tokens, staging, regions, kept, share, sent, note, file_banks) if sent else ExpertStream(
            device, banks, tokens, staging, regions, kept, share, file_banks=file_banks, timing=events)
        self.stream.note = note
        try:
            if adaptive and self.stream.independent:
                from . import stream_plan
                self.stream.policy = stream_plan.create(self, self.stream, tokens)
                window, limit = self.stream.read_window(self.bank_blocks)
                if len(self.extra_read_staging) < limit:
                    self.stream.grow_slots = functools.partial(self._grow_read_slots, limit)
                if (self.stream.buffered_fill and window > expert_stream.STAGING_SLOTS
                        and any(b.pinned is None and b.bank not in file_banks for b in self.stream.batches)):
                    with torch.inference_mode(False):
                        scratch = self._read_slot(self.cache_scratch)
                    if scratch is not None:
                        self.stream.warm_cache(window, scratch)
            if self.stream.ahead:
                self.stream.retain = self._stream_placement(file_banks)
            yield self.stream
            if pool and tokens >= expert_stream.POOL_TOKENS:
                self._pool_enter(banks)
        finally:
            stream, self.stream = self.stream, None
            stream.close()
            if events and stream.sample_bytes and stream.released_count == stream.planned_count:
                self.ring_timing.finish(stream.sample_bytes)
            policy = getattr(stream, "policy", None)
            if policy is not None:
                policy.finish()
                stream.policy = None
            if stream.ahead and stream.retain is not None:
                stream.retain = None
                self.loaded = {item: None for item in self.ranking if item in self.loaded}
                self._placement_changed()
            flush_device_usage(banks)
            if stream.ahead and self.manager().verboseLevel >= 2 and stream.released_count == stream.planned_count:
                from . import plan_report
                plan_report.experts(self, stream, tokens, policy)

    def release_copied_pages(self, wait=False, force=False):
        """RAM short: the checkpoint pages of the experts having a GPU copy leave the working set, first of all (nothing reads them while the copy lives), so that the RAM goes to the experts the CPU reads and to the pinned pool. The pages of the experts out of VRAM stay:
        the CPU reads them, and read again they fault at about 1 GB/s. Once per expert, by groups of at least PAGES_RELEASED experts (those a round brings drop their pages as they copy them), on a thread of its own (about 75 ms per GiB), RAM checked at most once per second;
        wait: at once, on this thread. On the standby list they count as available and come back without the drive if the expert returns before the system reuses them."""
        now = time.monotonic()
        if not wait and now - self.pages_checked < 1:
            return
        self.pages_checked = now
        if self.pages_thread is not None and self.pages_thread.is_alive():
            if not wait:
                return
            self.pages_thread.join()
        if not force and not ram_short():
            return
        loaded = set(self.loaded)
        items = loaded - self.pages_released
        if wait and items or len(items) >= PAGES_RELEASED:
            self.pages_released = loaded
            if wait:
                self._drop_copied_pages(items)
            else:
                self.pages_thread = threading.Thread(target=self._drop_copied_pages, args=(items,), name="mmgp_expert_pages", daemon=True)
                self.pages_thread.start()

    def _release_pages(self, items):
        # shared-memory GPU: the checkpoint pages of experts just staged for their GPU copies leave the working set now (drop_behind waits for
        # the RAM to run short): to the standby list, available to the system and read again without the drive while they stay there
        from . import offload
        offload._drop_mapped_pages(offload._mapped_pages([(address + expert * nbytes, nbytes) for bank, expert in items for _, address, nbytes in self.sources[bank]]))
        self.pages_released.update(items)

    def _drop_copied_pages(self, items):
        from . import offload
        items = [(bank, expert) for bank, expert in items if bank not in getattr(self, "row_banks", ())]
        if not items:
            return
        sources = {bank: [(getattr(bank, name).data_ptr(), getattr(bank, name)[0].numel() * getattr(bank, name).element_size()) for name in bank.expert_tensor_names] for bank in {bank for bank, _ in items}}
        before = offload.psutil.virtual_memory().available
        offload._drop_mapped_pages(offload._mapped_pages([(address + expert * nbytes, nbytes) for bank, expert in items for address, nbytes in sources[bank]]))
        if self.manager() is not None and self.manager().verboseLevel >= 1:
            tqdm.write(f"RAM Short - {self.model_id}: Pages of {len(items)} Experts on GPU Released, {(offload.psutil.virtual_memory().available - before) / 2**30:.1f} GiB More Available")

    def _pool_ahead(self, banks, tokens):
        """The locked batches a short pass should send ahead: those that the routing of the last short pass read enough of, for what this one's tokens read. {bank: [(experts, locked copy)]}, None when there are none."""
        manager, sent = self.manager(), {}
        for bank in banks:
            for name, members, future in self.pool_parts.get(bank, ()):
                seen = self.pool_seen.get(name)
                if seen is not None and future.done() and future.result() and (source := manager.pool_source(name)) is not None and 1 - (1 - seen[0]) ** (tokens / seen[1]) >= expert_stream.AHEAD_SHARE:
                    sent.setdefault(bank, []).append((members, source))
        return sent or None

    def _pool_note(self, bank, routed, tokens):
        # of each of its batches in the pool, the share this pass reads
        for name, members, _ in self.pool_parts.get(bank, ()):
            self.pool_seen[name] = np.count_nonzero(routed[members] & (bank._flags[members] == 0)) / len(members), tokens

    def _pool_batches(self, bank, experts):
        """For a stream: its batches in the pinned pool that it sends whole (two thirds of their experts wanted at least, the others cross for nothing: one transfer against one per run of experts, at 24 GB/s, against 16 with the CPU copy) and the experts left."""
        wanted = np.zeros(bank.num_experts, dtype=bool)
        wanted[experts] = True
        whole = []
        for name, members, future in self.pool_parts.get(bank, ()):
            if future.done() and future.result() and (source := self.manager().pool_source(name)) is not None and 3 * np.count_nonzero(wanted[members]) >= 2 * len(members):
                whole.append((members, source))
                wanted[members] = False
        return whole, np.flatnonzero(wanted)

    def _pool_enter(self, banks):
        """After a pass that read whole layers, the placement known: the experts that crossed and no entry holds enter the pinned pool on the pool's thread, for the next passes, by batches of the size of the stream's, in the same layout. The last
        if at least half of one: a few experts out of an entry cross with the staged ones."""
        if self.share is not None and self.level2_store.nbytes() + LEVEL2_ENTRY <= LEVEL2_BYTES:
            # level 2 first: both take the same reserved RAM, which these batches filled before level 2's first entry at 64 GB (decoding reads level 2 at
            # each pass, these batches serve the prompts); they take what it leaves
            return
        manager, value = self.manager(), self.prior + self._value()
        for bank in [bank for bank in banks if bank not in self.locked]:  # (pinned whole: no second locked copy)
            parts = [part for part in self.pool_parts.get(bank, ()) if not part[2].done() or (part[2].result() and manager.pool_source(part[0]) is not None)]
            held = np.zeros(bank.num_experts, dtype=bool)
            for _, members, _ in parts:
                held[members] = True
            experts, count = np.flatnonzero((bank._flags == 0) & ~held), expert_stream.batch_experts(bank)
            experts = experts[np.argsort(-value[self.first[bank] + experts], kind="stable")]  # the most read first: a batch is read whole or hardly at all
            for start in range(0, len(experts), count):
                members = experts[start:start + count]
                if 2 * len(members) < count:
                    continue
                batch = expert_stream._Batch(bank, members, 0)
                self.pool_names += 1
                name = f"{self.model_id}/experts/{self.pool_names}"
                future = manager.pool_experts(self.model_id, name, batch.nbytes, lambda buffer, helpers, batch=batch: expert_stream._copy_batch(buffer, batch, helpers, expert_stream.file_reads()))
                if future is None:  # the pool takes no more until the next quiet point
                    break
                parts.append((name, members, future))
            self.pool_parts[bank] = parts

    def pool_bytes(self):
        """The bytes of its streamed experts that the pinned pool holds or is getting, and those refused or gone: what it would take back. A model that never streamed asks for nothing."""
        manager, held, short = self.manager(), 0, 0
        for bank, parts in self.pool_parts.items():
            for name, members, future in parts:
                size = len(members) * self.sizes[bank]
                if not future.done() or (future.result() and manager.pool_source(name) is not None):
                    held += size
                else:
                    short += size
        return held, short

    def _nonexperts_resident(self):
        manager = self.manager()
        cotenants = manager.cotenants_map.get(self.model_id, ())
        model_ids = manager.models if cotenants == "*" else (self.model_id, *cotenants)
        for model_id in model_ids:
            if model_id not in manager.models:
                continue  # Co-tenant declarations can include optional pipeline components.
            if model_id not in manager.active_models_ids:
                return False
            preloaded = manager.preloaded_blocks_per_model[model_id]
            if self.stream is not None and self.stream.ahead and self.stream.retain is not None:
                # The automatic stream budgets transient blocks separately. They never
                # join the preload, even after every recurrent block has arrived.
                preloaded = set(preloaded).union(getattr(manager.models[model_id], "_offload_separate_blocks", ()))
            if any(name.split("/", 1)[1] not in preloaded for name, size in manager.blocks_of_modules_sizes.items() if name.startswith(model_id + "/") and size):
                return False
        return True

    def place(self):
        """Placement requested outside graph recording (runtime.place_experts): grows the GPU copies to what the budget or the free VRAM
        allows without waiting for a measuring cycle, never shrinks them (pressure does). False while the ordinary blocks are not all
        resident yet."""
        if not self._nonexperts_resident():
            return False
        self.prepare(grow_only=True)
        return True

    def prepare(self, grow_only=False):
        """At a model/cycle boundary, after the ordinary preload has priority."""
        self.thread = threading.get_ident()
        self.release_copied_pages()
        if self.changing or cuda_graphs.recording() or torch.cuda.is_current_stream_capturing():
            return  # never inside a graph capture (a decoding pass of a model called as a module): its next eager call places them
        if not self._nonexperts_resident():
            if self.elastic and self.placed_once and self.model_id in self.manager().active_models_ids:
                return  # ordinary blocks released under pressure: the rounds make their room, the experts stay
            self.unload(reset=False)
            return
        if self.stream is not None and self.stream.ahead and self.stream.retain is not None:
            # The batches have already been scheduled from the current placement.
            # A separate preload now would read the very same rows twice.
            return
        if self.dynamic and not self.started and not grow_only:
            # First call measures/allocates KV, recurrence and other working storage.
            self.started = True
            return
        if self.elastic and self.placed_once:
            return  # placed: its rounds follow the routing and the free VRAM, in place (adapt)
        target = max(0, self.budget - self._nonexpert_bytes()) if self.budget else 0
        slab_budget = target
        if self.dynamic:
            if allocator.active == "vmm":
                state = allocator.stats()
                free = allocator.room() + state["reserved"] - state["allocated"]
            else:
                free = torch.cuda.mem_get_info()[0]
            # the model's _mm_expert_margin: what its later work needs beyond the free VRAM's usual margin (CUDA graphs still to capture, which no placement can make room for)
            # (elastic: its rounds give the rest to experts, and a capture asks for its room)
            if self.elastic:
                slab_budget = self.nbytes + self._room() + self._parked_room() - ELASTIC_FIRST_MARGIN
                target = max(0, slab_budget - len(self.slot_bytes) * ELASTIC_SLAB)
            else:
                target = max(0, self.nbytes + free - getattr(self.manager().models[self.model_id], "_mm_expert_margin", MARGIN) - int(0.05 * torch.cuda.memory_allocated()))
        if self.pressure_ceiling is not None:
            target = min(target, self.pressure_ceiling)
            slab_budget = min(slab_budget, self.pressure_ceiling)
        if self.elastic:
            self.placed_once = True
        # Called at every cycle (each decoding step): the ranked prefix that fits is found without walking the ranking.
        count = bisect.bisect_right(self.cumulative, target)
        if count == self.applied or grow_only and count <= len(self.loaded):
            return
        if self.dynamic and self.loaded and abs((self.cumulative[count - 1] if count else 0) - self.nbytes) < (64 << 20):
            return  # Allocation noise must not repeatedly invalidate live graphs.
        wanted = self.ranking[:count]
        if len(wanted) == len(self.loaded) and all(item in self.loaded for item in wanted):
            self.applied = count
            return
        self.changing = True
        try:
            if not self.elastic:
                self._clear_graphs()  # (elastic: in place, as its rounds)
            torch.cuda.synchronize()
            keep = set(wanted)
            for item in [item for item in reversed(self.loaded) if item not in keep]:
                self._drop(*item)
            additions = [item for item in wanted if item not in self.loaded]
            if additions:
                if self.elastic and not self.slabs:
                    self._reserve_tails(slab_budget, additions)
                self._upload(additions)
            if self.elastic:
                self.flush_table()  # the flags already say these experts are in VRAM: kernels must not read a table without their addresses
            self.loaded = dict.fromkeys(wanted)
            self.applied = count
            if self.manager().verboseLevel >= 1:
                tqdm.write(f"Expert Residency - {self.model_id}: {len(self.loaded)}/{len(self.ranking)} Experts on GPU ({self.nbytes / (1 << 20):.0f} MiB)" + ("; CPU Experts Are Not Pinned" if self.model_id not in self.manager().pool_models else ""))
        finally:
            self.changing = False
            self._placement_changed()

    def restore(self):
        """Shared-memory GPU, its model resuming (offload._fill_vram) after a model it outranks now took the VRAM of its experts (BULK_RESTORE):
        the most valuable experts missing that the VRAM can hold, the parked objects' VRAM included, are placed at once by batches from their
        files, as at the first placement (about 3 GB/s from the drive), before the first pass. The rounds would bring them by a few hundred
        at a time, as the routing asks for them: hundreds of tokens at a reduced speed. Returns the experts placed."""
        if not (BULK_RESTORE and self.elastic and self.placed_once) or self.changing or cuda_graphs.recording() or torch.cuda.is_current_stream_capturing() \
                or not self._nonexperts_resident():
            return 0
        self.thread = threading.get_ident()
        self._finish_batch()  # a round's batch on its way: dropped, its experts are among those placed now
        room = self._room() + self._parked_room() - self._blocks_out() - ELASTIC_KEEP
        additions, total = [], 0
        for bank, expert in self.ranking:  # the most valuable first
            if (bank, expert) in self.loaded:
                continue
            size = int(self.slot_bytes[self.class_of[self.first[bank] + expert]])
            if total + size > room:
                break
            additions.append((bank, expert))
            total += size
        if total < ELASTIC_SLAB:
            self._release_parked_copies()
            return 0
        started = time.perf_counter()
        memory_pressure.make_room_parked(total + ELASTIC_KEEP, torch.cuda.current_device())  # the parked objects' VRAM first, at once
        kept = [item for item in additions if item in self.parked_copies]
        self.changing = True
        try:
            torch.cuda.synchronize()
            self._upload_kept(kept)  # those given back while parked: from their locked copies
            rest = [item for item in additions if item not in self.parked_copies]
            if rest:
                self._upload(rest)
            self.flush_table()
        finally:
            self.changing = False
            self._placement_changed()
            self._release_parked_copies()  # a copy left is not restored: its expert comes back by the rounds, from its file
            pinned.collect()  # the GPU done with them, their RAM unlocked
        if self.manager().verboseLevel >= 1:
            tqdm.write(f"Expert Residency - {self.model_id}: {len(additions)} experts restored to VRAM ({total / (1 << 20):.0f} MiB"
                       + (f", {len(kept)} of them copied from reserved RAM" if kept else "") + f") in {time.perf_counter() - started:.1f} s; "
                       f"{len(self.loaded)}/{len(self.ranking)} Experts on GPU")
        return len(additions)

    def _upload_kept(self, items):
        # experts given back while parked, each copied from its slab's locked copy into a new slot (a copy within the memory instead of a read of its file)
        for bank, expert in items:
            copy, offset = self.parked_copies[(bank, expert)]
            index = self.first[bank] + expert
            size = int(self.slot_bytes[self.class_of[index]])
            target = self._take_slot(index)
            target.slab.tensor[target.offset:target.offset + size].copy_(copy[offset:offset + size], non_blocking=True)
            bank._place(expert, target)
            self.loaded[(bank, expert)] = None

    @torch.inference_mode()
    def adapt(self):
        """Between decoding passes, outside graph recording: experts the routing keeps asking for take the GPU copies of the experts of their bank that it does not read, in place
        and at the same addresses: no VRAM moves, and the graphs read the new placement through the pointer table and the resident flags, which they do not capture. Bounded by the
        routing seen since the last time, so that a change of topic costs a few short pauses. The ranking follows, so that a later placement keeps what was learned."""
        self.adapt_calls += 1
        if self.share is not None and self.share_percent != SHARE_PERCENT:
            self.share_percent = SHARE_PERCENT
            for bank in self.banks:
                if bank.cpu_share is not None:
                    bank.cpu_share.fraction = SHARE_PERCENT / 100
        if self.elastic:
            return self._adapt_elastic()
        if not self.adapt_due and self.adapt_calls % ADAPT_PASSES or self.changing or not self.loaded or cuda_graphs.recording() or torch.cuda.is_current_stream_capturing():
            return
        self.adapt_due = False
        plan, total = [], 0
        for bank in self.banks:
            if not bank.reports_usage:
                continue
            usage, flags = bank._usage, bank._flags
            total += int(usage.sum())
            missing = np.nonzero((flags == 0) & (usage >= 2))[0]
            residents = np.nonzero(flags)[0]
            if not len(missing) or not len(residents):
                continue
            missing = missing[np.argsort(-usage[missing].astype(np.int64), kind="stable")]
            priority = np.zeros(bank.num_experts) if bank.expert_priority is None else np.asarray(bank.expert_priority, dtype=np.float64)
            victims = residents[np.lexsort((priority[residents], usage[residents]))]
            for new, old in zip(missing.tolist(), victims.tolist()):
                gain = int(usage[new]) - int(usage[old])
                if gain < 2:
                    break
                plan.append((gain, id(bank), bank, old, new))
        budget = min(ADAPT_MAX_BYTES, max(0, total - self.adapt_counted) * ADAPT_BYTES_PER_PAIR)
        chosen = []
        for _, _, bank, old, new in sorted(plan, key=lambda item: -item[0]):
            if budget < self.sizes[bank]:
                break
            budget -= self.sizes[bank]
            chosen.append(((bank, new), old))
        if chosen:
            self.changing = True
            try:
                torch.cuda.synchronize()  # nothing in flight reads these copies or the flags
                self._upload([item for item, _ in chosen], dict(chosen))
                self.swapped += len(chosen)
            finally:
                self.changing = False
        for bank in self.banks:  # about half of a count left after 5 adaptations
            if bank.reports_usage:
                bank._usage -= bank._usage >> 3
        self.adapt_counted = sum(int(bank._usage.sum()) for bank in self.banks if bank.reports_usage)

    def _adapt_elastic(self):
        """A round between decoding passes, outside graph recording: the routing counts decay and take the new pairs; experts the routing asks for take the place of the experts it reads least, of
        any bank (a place is bytes: GPU copies are freed and allocated, the same shapes reuse their memory), and the placement grows into free VRAM or gives it back. Everything in place: the
        graphs read the placement through the table and the flags."""
        if self.changing or cuda_graphs.recording() or torch.cuda.is_current_stream_capturing():
            return
        if not self.placed_once:
            # a model whose passes replay as graphs from its first pass after a load (graphs kept through an unload): no hook sees them, the first placement is asked for here
            self.place()
            return
        if self.adapt_calls % ELASTIC_EVERY == 0:
            self.fold_counts()
        self._land()
        self.plan_round()  # asked for during the last pass by a path that does not call it
        batch = self.batch
        if self.adapt_calls < self.next_round and not self.adapt_due and (batch is None or self.arrivals is not None or not batch.future.done()):
            return  # a batch ready goes at once, whatever the time of the next plan
        started = time.perf_counter()
        try:
            self._round()
        finally:
            self.round_seconds += time.perf_counter() - started

    def _round(self):
        """Between two passes: what touches the placement. The experts to bring come after, from plan_round()."""
        self.thread = threading.get_ident()
        if self.arrivals is not None:  # their copies are still on their way: the counts go on
            self.next_round = self.adapt_calls + 1
            return
        batch = self.batch
        if batch is not None:
            if not batch.future.done():  # still copying from the drive or the mapped file: the counts go on
                self.next_round = self.adapt_calls + 1
                return
            self.batch = None
            self._commit(batch)
            return
        room = self._room()
        blocks_out = self._blocks_out()
        parked = self._parked_room()  # the parked objects' VRAM: given back to this running model's experts as they grow into it
        if room + parked < ELASTIC_LOW + blocks_out:  # ordinary blocks come before experts: what they need of the VRAM to come back stays free
            room = self._room(trim=True)  # chunks the allocator keeps count as used: no expert leaves for them
            if room + parked < ELASTIC_LOW + blocks_out:
                self._give_back(ELASTIC_KEEP + blocks_out - room - parked)
                room = self._room(trim=True)
        self.round_room = room + parked - blocks_out
        if self.adapt_calls % ELASTIC_REBALANCE == 0:
            self._rebalance(self._value())
        self.plan_due = True

    def plan_round(self):
        """The experts to bring next: numbers on the CPU and a job for a helper thread, nothing the GPU waits for. A decoding pass calls it once its verification is launched, when the host would only wait; otherwise the next pass does."""
        self.release_copied_pages()
        if not self.plan_due:
            return
        started = time.perf_counter()
        try:
            self._plan()
        finally:
            self.round_seconds += time.perf_counter() - started
            self.rounds_done += 1

    def _plan(self):
        self.plan_due = False
        if self.level2_store is not None and self.share is not None:  # level 2 is read by the share's jobs only
            self.level2_store.round(self.prior + self._value())
        passes, self.last_round = self.adapt_calls - self.last_round, self.adapt_calls
        flags, new_pairs = self.all_flags, self.all_usage - self.seen
        self.seen[:] = self.all_usage
        prompt = self.adapt_due
        if prompt:  # a prompt read since the last round: thousands of pairs per expert would weigh on the counts for dozens of passes
            self.adapt_due = False
            new_pairs = np.where(new_pairs > 16, 16 + np.sqrt(np.maximum(new_pairs, 16).astype(np.float32) - 16), new_pairs)
        self.heat = self.heat * ELASTIC_DECAY[0] ** passes + new_pairs
        self.slow = self.slow * ELASTIC_DECAY[1] ** passes + (0 if prompt and not ELASTIC_PROMPT_SLOW else new_pairs)
        room = self.round_room
        value = self._value()
        missing = np.flatnonzero((flags == 0) & (value >= ELASTIC_GAIN))
        room_left = max(0, room - ELASTIC_KEEP)
        if not self.dynamic:
            room_left = min(room_left, max(0, self.budget - self._nonexpert_bytes() - self.nbytes))
        available = [len(slots) for slots in self.free_slots]
        additions, removals, victims = [], [], {}
        swaps = ELASTIC_FILL if room_left >= ELASTIC_SLAB or sum(available) >= ELASTIC_SWAPS else ELASTIC_SWAPS

        def take(new):
            klass = self.class_of[new]
            if available[klass]:
                available[klass] -= 1
                return True
            nonlocal room_left
            if room_left >= ELASTIC_SLAB:
                room_left -= ELASTIC_SLAB
                available[klass] += self.capacity[klass] - 1
                return True
            return False

        if missing.size:
            for new in missing[np.argsort(-value[missing], kind="stable")][:swaps].tolist():
                if take(new):
                    additions.append(new)
                    continue
                klass = self.class_of[new]  # a place of its size, from what the routing reads least
                if klass not in victims:
                    residents = self.class_members[klass][flags[self.class_members[klass]] != 0]
                    victims[klass] = residents[_smallest(value[residents] + self.prior[residents] * ELASTIC_TIE, swaps)].tolist()[::-1]
                if victims[klass] and value[victims[klass][-1]] <= value[new] - ELASTIC_GAIN:
                    removals.append(victims[klass].pop())
                    additions.append(new)
        if len(additions) < swaps and (room_left >= ELASTIC_SLAB or any(available)):
            # places that nothing asks for: the experts most worth having among those left, of the sizes that have places
            planned = set(additions)
            rest = np.flatnonzero(flags == 0)
            if room_left < ELASTIC_SLAB:
                rest = rest[np.asarray(available)[self.class_of[rest]] > 0]
            for new in rest[_smallest(-(value[rest] + self.prior[rest] * ELASTIC_TIE), 2 * swaps)].tolist():
                if new not in planned and take(new):
                    additions.append(new)
                    if len(additions) >= swaps:
                        break
                elif not any(available) and room_left < ELASTIC_SLAB:
                    break
        if additions:
            self._stage(additions, removals)
        self.next_round = self.adapt_calls + (1 if len(additions) >= ELASTIC_SWAPS else ELASTIC_EVERY)

    def _blocks_out(self):
        """The bytes of the ordinary blocks of the model that its preload lost under pressure."""
        manager = self.manager()
        preloaded = manager.preloaded_blocks_per_model.get(self.model_id, ())
        if self.block_sizes is None:
            prefix = self.model_id + "/"
            self.block_sizes = {name[len(prefix):]: size for name, size in manager.blocks_of_modules_sizes.items() if size and name.startswith(prefix)}
        return sum(size for name, size in self.block_sizes.items() if name not in preloaded)

    def _item(self, index):
        bank = self.banks[self.bank_of[index]]
        return bank, index - self.first[bank]

    def _rebalance(self, value):
        """A slab moves from the size whose coldest slab is worth least to the size whose missing experts are worth most, when those are worth much more. Its experts leave at once, those of the other size come by the rounds that follow."""
        flags = self.all_flags
        placed = np.flatnonzero((flags != 0) & (self.slab_of >= 0))
        if not placed.size:
            return
        worth = np.bincount(self.slab_of[placed], weights=value[placed], minlength=self.next_slab)
        best, best_worth = None, 0.0
        for klass, members in enumerate(self.class_members):
            out = value[members[flags[members] == 0]]
            slots = self.capacity[klass]
            if out.size >= slots:
                top = float(np.partition(out, out.size - slots)[out.size - slots:].sum())
                if top > best_worth:
                    best, best_worth = klass, top
        if best is None:
            return
        worst = min((slab for slab in self.slabs.values() if slab.size != self.slot_bytes[best] and slab.size not in self.kept_sizes), key=lambda slab: worth[slab.id], default=None)
        if worst is None or best_worth <= 2 * worth[worst.id] + 8 * ELASTIC_GAIN or self.slot_bytes[best] > worst.nbytes:
            return
        if any(self.banks[self.bank_of[index]]._leases for index in worst.members):
            return
        self.changing = True
        try:
            torch.cuda.synchronize()
            for index in list(worst.members):
                self._drop(*self._item(index))
            self.flush_table()
            self._unlink_slots(worst)
            worst.size = self.slot_bytes[best]
            self.free_slots[best] += [(worst, offset) for offset in range(0, worst.nbytes - worst.size + 1, worst.size)]
            self.moved_slabs += 1
        finally:
            self.changing = False

    def _reserve_tails(self, budget, additions=None):
        counts = [len(members) for members in self.class_members]
        if self.slabs:
            # A released tail can be built again as room returns. All slots in surviving
            # slabs, including free ones, already cover part of the complete placement.
            occupied = np.bincount(self.class_of[self.slab_of >= 0], minlength=len(counts))
            counts = [max(0, n - int(used) - len(free)) for n, used, free in zip(counts, occupied, self.free_slots)]
        layouts = _tail_layout(self.slot_bytes, counts, self.kept_sizes, budget)
        if not layouts:
            return
        if additions is not None and len(additions) < len(self.ranking):
            # The first prefill can place only a prefix, even when the whole set fits later.
            # Empty slots in the planned tails must not cost it any extra slabs.
            wanted = [0] * len(self.slot_bytes)
            for bank, expert in additions:
                wanted[self.class_of[self.first[bank] + expert]] += 1
            ordinary = sum(-(-n // cap) for n, cap in zip(wanted, self.capacity))
            for layout in layouts:
                for klass, count in layout:
                    wanted[klass] = max(0, wanted[klass] - count)
            if len(layouts) + sum(-(-n // cap) for n, cap in zip(wanted, self.capacity)) > ordinary:
                return
        created = []
        try:
            for layout in layouts:
                slab = _Slab(0, self.next_slab)
                self.next_slab += 1
                self.slabs[slab.id] = slab
                self.nbytes += ELASTIC_SLAB
                created.append(slab)
                offset = 0
                for klass, count in layout:
                    end = offset + count * self.slot_bytes[klass]
                    self.free_slots[klass].extend((slab, pos) for pos in reversed(range(offset, end, self.slot_bytes[klass])))  # taken from the end: by rising offsets
                    offset = end
        except torch.OutOfMemoryError:
            # Another allocation can take the measured room. Nothing has been uploaded yet.
            for slab in created:
                self._release_slab(slab)

    def _take_slot(self, index):
        """A free slot for an expert, in a new slab if none is free."""
        klass = self.class_of[index]
        slots = self.free_slots[klass]
        if not slots:
            size = self.slot_bytes[klass]
            ahead = self.slabs_ahead.get(klass) if self.slabs_ahead else None
            slab = None
            if ahead:  # made on _SLAB_THREAD while the drive read the batches before (_upload_slots)
                try:
                    slab = memory_pressure.wait(ahead.popleft())
                except (torch.OutOfMemoryError, RuntimeError):  # made here instead: the VRAM it finds short is released on this thread
                    slab = None
            slab = _Slab(size, self.next_slab) if slab is None else slab
            slab.id = self.next_slab
            self.next_slab += 1
            self.slabs[slab.id] = slab
            self.nbytes += ELASTIC_SLAB
            slots += [(slab, offset) for offset in reversed(range(0, slab.nbytes - size + 1, size))]  # taken from the end: neighbouring experts in rising slots (_upload_slots copies such runs at once)
        slab, offset = slots.pop()
        slab.members.add(index)
        self.slab_of[index] = slab.id
        return _Slot(slab, offset, self.parts[self.banks[self.bank_of[index]]])

    def _free_slot(self, slot, index):
        slot.slab.members.discard(index)
        self.slab_of[index] = -1
        self.free_slots[self.class_of[index]].append((slot.slab, slot.offset))

    def _unlink_slots(self, slab):
        classes = (self.slot_bytes.index(slab.size),) if slab.size else range(len(self.free_slots))
        for klass in classes:
            self.free_slots[klass] = [slot for slot in self.free_slots[klass] if slot[0] is not slab]

    def _release_slab(self, slab):
        self._unlink_slots(slab)
        del self.slabs[slab.id]
        self.nbytes -= ELASTIC_SLAB
        slab.tensor = None

    def _stage(self, additions, removals):
        """The bytes of the experts chosen go to a locked buffer on a helper thread, reading what a drive must read first: decoding goes on meanwhile, its CPU experts reading the file as before. The next round finding them
        there commits them."""
        moves, plan, offset = [], [], 0
        for index in additions:
            bank, expert = self._item(index)
            for start, address, nbytes in self._expert_parts(bank, expert):
                moves.append((offset + start, address, nbytes))
            plan.append((index, offset))
            offset += int(self.slot_bytes[self.class_of[index]])
        slot = next((slot for slot in range(2) if self.staging_ready(slot)), None)
        if slot is None:
            return  # a transfer still reads both buffers: next round
        size = max(ELASTIC_SWAPS, len(additions)) * self.slot_bytes[-1]
        with torch.inference_mode(False):
            staging = self.round_staging[slot].get(size)
        if staging is None:  # no RAM can be locked for the copies (the reserved RAM taken by other models, a lock refused): the experts stay
            if not self.staging_refused:  # where they are, the decoding goes on with them (a later round tries again: the RAM may come back)
                self.staging_refused = True
                tqdm.write(f"[MMGP] '{self.model_id}': {size / 2**20:.0f} MB of RAM could not be locked for its expert copies: its experts in VRAM stay as they are")
            return
        if self.round_thread is None:
            self.round_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mmgp_expert_rounds")
        self.batch = _Batch(self.round_thread.submit(_copy_moves, staging.data_ptr(), moves), plan, removals, staging, slot)

    def staging_ready(self, slot):
        event = self.round_events[slot]
        return event is None or event.query()

    def _commit(self, batch):
        """The experts staged replace those that leave, in place: between two passes, nothing in flight reads those. Their copies run on the copy stream beside the next passes, which go on without them (the CPU computes them): _land() places them once arrived."""
        batch.future.result()
        before = self.nbytes
        self.changing = True
        try:
            self._passes_done()
            if self.level2_store is not None and self.share is not None:  # nothing in flight reads level 2 either: its experts placed now, or worth much less than others, leave
                self.level2_store.round(self.prior + self._value(), sync=True)
            copies = expert_stream.copy_stream(torch.device("cuda", torch.cuda.current_device()))
            base, stream, arrivals = batch.staging.data_ptr(), _stream_handle(copies), []
            for index in batch.removals:
                if self.all_flags[index]:
                    self._drop(*self._item(index))
            check_tails = len(self.slot_bytes) > 1 and self.nbytes + self.round_room - ELASTIC_KEEP >= self.cumulative[-1]
            try:
                for index, offset in batch.plan:
                    if self.all_flags[index]:
                        continue
                    bank, expert = self._item(index)
                    if check_tails and not self.free_slots[self.class_of[index]]:
                        check_tails = False  # once per growing batch, never while replaying a graph
                        room = self._room() + self._parked_room() - self._blocks_out() - ELASTIC_KEEP
                        if not self.dynamic:
                            room = min(room, self.budget - self._nonexpert_bytes() - self.nbytes)
                        self._reserve_tails(room)
                    slot = self._take_slot(index)
                    nbytes = int(self.slot_bytes[self.class_of[index]])
                    if stream is None:
                        with torch.cuda.stream(copies):
                            slot.slab.tensor[slot.offset:slot.offset + nbytes].copy_(batch.staging[offset:offset + nbytes], non_blocking=True)
                    else:
                        status = _memcpy(slot.slab.base + slot.offset, base + offset, nbytes, stream)
                        if status:
                            raise RuntimeError(f"cuMemcpyHtoDAsync failed ({status})")
                    arrivals.append((index, slot))
            except torch.OutOfMemoryError:  # the room read at the plan is gone: another program took it. Next round reads it again
                if not self.out_of_room:
                    self.out_of_room = True
                    tqdm.write(f"Expert Residency - {self.model_id}: VRAM taken while experts were placed, {self.nbytes / (1 << 20):.0f} MiB on GPU")
            event = self.round_events[batch.slot] = self.round_events[batch.slot] or torch.cuda.Event()
            event.record(copies)
            self.arrivals = arrivals, event
            self._pause_share(True)  # the copy engine is this round's until its copies land
            self.flush_table()
            if self.nbytes != before:
                self._placement_changed()
        finally:
            self.changing = False

    def _passes_done(self):
        """Waits for the passes queued on this thread's stream: the copies, the flags and the table change once nothing in flight reads them. A blocking
        wait: where a pass still runs at the round (Fish decodes a frame ahead), its CPU experts are computing, and a spinning wait took their cores
        (Fish: 48 ms per round)."""
        self.pass_done = self.pass_done or torch.cuda.Event(blocking=True)
        self.pass_done.record()
        self.pass_done.synchronize()

    def _land(self, wait=False):
        """The experts whose copies have arrived take their place, between two passes: what follows reads them."""
        if self.arrivals is None:
            return
        arrivals, event = self.arrivals
        if wait:
            event.synchronize()
        elif not event.query():
            return
        self.arrivals = None
        self._pause_share(False)
        self._passes_done()  # a pass in flight would find their flags set and their table rows not yet there: computed by neither
        for index, slot in arrivals:
            bank, expert = self._item(index)
            bank._place(expert, slot)
            self.loaded[(bank, expert)] = None
            self.swapped += 1
        self.flush_table()

    def _finish_batch(self):
        """The batch on its way, if any, is dropped: its experts stay out."""
        self._land(wait=True)
        batch, self.batch = self.batch, None
        if batch is not None:
            batch.future.exception()  # waits for its thread

    def _value(self):
        """What a place is worth for each expert, in pairs of an average expert: places are bytes."""
        return (self.heat + ELASTIC_SLOW_SHARE * self.slow) * self.scale

    def _room(self, trim=False):
        """The VRAM new memory may take. Short of what a round wants, or asked to, the allocator gives back what it holds unused, from time to time (the driver pools keep what is freed until then)."""
        if allocator.active != "vmm":
            return torch.cuda.mem_get_info()[0]
        room = allocator.room()
        if trim or room < ELASTIC_KEEP + ELASTIC_SLAB and self.adapt_calls - self.trimmed >= ELASTIC_TRIM_ROUNDS:
            state = allocator.stats()
            if trim or state["reserved"] - state["allocated"] - state["graph_pools"] >= ELASTIC_TRIM:
                torch.cuda.synchronize()  # the frees are seen: the pools give them back
                torch.cuda.empty_cache()
                self.trimmed = self.adapt_calls
                room = allocator.room()
        return room

    def _ring_room(self):
        """The VRAM one allocation can take without making anything leave (a pass's ring, allocated by its first batches): the allocator's room and what parked
        objects give back, less the headroom it keeps beyond an allocation. The chunks it holds unused do not count: they may not serve one large block."""
        if allocator.active != "vmm":
            return torch.cuda.mem_get_info()[0]
        return allocator.room() + memory_pressure.reclaimable() - memory_pressure.HEADROOM

    def _parked_room(self):
        """Shared-memory GPU, its model running: the VRAM the parked objects would give back (memory_pressure.reclaimable), which its experts may
        take as the ordinary blocks do (offload._fill_vram: the object running outranks the parked ones); taken when their slabs are
        allocated (memory pressure). Not for a capture, whose allocations make nobody leave (_room_for_capture)."""
        manager = self.manager()
        return memory_pressure.reclaimable(exclude=manager) if manager is not None and manager.in_place and not manager.parked else 0

    def _room_for_capture(self):
        """Before the warmup of a graph capture: what it allocates cannot make experts leave, so that they leave first. Rounds give them their place back."""
        if not self.loaded or self.changing or torch.cuda.is_current_stream_capturing():
            return
        room = self._room()
        if room < ELASTIC_KEEP:
            room = self._room(trim=True)
            if room < ELASTIC_KEEP:
                self._give_back(ELASTIC_KEEP - room)
                self._room(trim=True)

    def _give_back(self, need, keep=False, parked=False):
        """Frees need bytes of GPU copies: the slabs whose experts the routing reads least go whole, what a slab frees being memory the allocator can give back (a slab with an expert of a bank in use by its backend stays), in
        place: the graphs stay valid. keep: the bytes of each slab first go to locked RAM, as far as the Reserved RAM budget gives room (offload._make_reserved_room, by
        residency class), from which restore() copies its experts back instead of reading their files. parked: given back for another model, on its thread. Returns the bytes freed."""
        if not self.slabs:
            return 0
        self._land(wait=True)
        value = self._value()
        order = sorted(self.slabs.values(), key=lambda slab: (slab.size in self.kept_sizes, sum(value[index] for index in slab.members)))
        self.changing = True
        # parked and not used since its park, which synchronized the GPU: nothing of this model is in flight, and the work queued on this thread
        # (another model's) reads none of its slabs. Its table then goes on a stream of its own: neither waits for that work (a device
        # synchronization here, at each release for a model running, left its GPU idle)
        manager = self.manager()
        quiet = parked and manager.parked and manager.parked_stamps.get(self.model_id) == manager.used.get(self.model_id)
        try:
            if not quiet:
                torch.cuda.synchronize()
            freed = 0
            for slab in order:
                items = [self._item(index) for index in slab.members]
                if any(bank._leases for bank, _ in items):
                    continue
                copy = self._keep_slab(slab) if keep and items else None
                for bank, expert in items:
                    if copy is not None:
                        self.parked_copies[(bank, expert)] = (copy, bank._resident[expert].offset)
                    self._drop(bank, expert)
                self._release_slab(slab)
                freed += ELASTIC_SLAB
                if freed >= need:
                    break
            if quiet:
                stream = _table_stream(torch.cuda.current_device())
                with torch.cuda.stream(stream):
                    self.flush_table()
                stream.synchronize()  # the next user of the table, on its own stream, reads it after this copy only
            else:
                self.flush_table()
                torch.cuda.synchronize()  # the next user of the table may be on another stream (a parked model's)
            self._placement_changed()
            return freed
        finally:
            self.changing = False

    def _keep_slab(self, slab):
        # a slab's bytes in locked RAM before it leaves VRAM (a copy within the memory of a shared-memory GPU), None when the Reserved RAM budget gives no room
        manager = self.manager()
        if not manager._make_reserved_room(slab.nbytes):
            return None
        copy = pinned.empty(slab.nbytes, "experts", manager.max_reservable_memory)
        if copy is not None:
            copy.copy_(slab.tensor[:slab.nbytes])
        return copy

    def _release_parked_copies(self):
        # the locked copies of the slabs given back while parked: their RAM is unlocked at the next quiet point (pinned.collect)
        for copy in {id(copy): copy for copy, _ in self.parked_copies.values()}.values():
            pinned.retire(copy)
        self.parked_copies = {}

    def _keep_learned(self):
        """Before the copies go: what is placed comes first in the ranking, for the next placement, the rest by what the routing last read and the old ranking."""
        order = np.lexsort((self.prior, self._value(), self.all_flags))[::-1]
        by_index = {self.first[bank] + expert: (bank, expert) for bank, expert in self.ranking}
        self.ranking = [by_index[index] for index in order.tolist()]
        self.cumulative = list(itertools.accumulate(self.sizes[bank] for bank, _ in self.ranking))
        self.rank_of, self.applied = None, None
        self._read_ranking()

    def _upload_slots(self, additions):
        """A first placement in slabs, by batches through two locked buffers of its own (a prompt's stream may be running, on its first block), kept for the time of the placement: the CPU copies on the stream's helper threads while the transfer of the previous
        batch runs, and the slots of a batch, neighbours in their slab, one transfer: 3 per expert hold the bus to 6 GB/s. False if the reserved RAM refuses the buffers."""
        with torch.inference_mode(False):
            staging = [buffer.get(REGION_BYTES) for buffer in self.upload_staging]
        if None in staging:
            return False
        # a shared-memory GPU's VRAM is the same chips as the RAM: the experts' pages kept beside their GPU copies would hold the RAM twice;
        # elsewhere they stay until the RAM runs short (release_copied_pages), for the experts that leave VRAM and are read again. There the
        # drive reads them straight into the buffers (_read_parts: no file cache copy at all), the batches leaving room for the sectors
        release_pages = runtime.shared_memory()
        direct = release_pages and DIRECT_PLACEMENT
        budget = REGION_BYTES - (REGION_BYTES // 16 if direct else 0)
        by_size = {}
        for bank, expert in additions:
            by_size.setdefault(int(self.slot_bytes[self.class_of[self.first[bank] + expert]]), []).append((bank, expert))
        for members in by_size.values():  # in checkpoint order: a batch then reads its experts from long runs of the file, twice as fast as slices of 1 MiB where a drive must read them
            members.sort(key=lambda item: (self.sources[item[0]][0][1], item[1]))
        batches = [(size, members[start:start + budget // size]) for size, members in by_size.items() for start in range(0, len(members), budget // size)]
        # the sources of the batches after the one being copied, read in large requests on read_ahead's thread: the helpers then copy from RAM
        # instead of reading each part of their batch before copying it (the drive waiting during the copies)
        ahead = None if direct else read_ahead.Ahead(len(batches), lambda index: [(address, nbytes) for bank, expert in batches[index][1] for _, address, nbytes in self._expert_parts(bank, expert)],
                                                     [size * len(members) for size, members in batches], id(self.manager()))
        if direct:  # the slabs the batches will need, made on a thread of their own while the drive reads: an allocation of 256 MiB costs 13-19 ms there, on this thread the time of 2 batches' transfers
            needed = collections.Counter(int(self.class_of[self.first[bank] + expert]) for bank, expert in additions)
            self.slabs_ahead = {klass: collections.deque(_slab_thread().submit(_Slab, int(self.slot_bytes[klass]), None) for _ in range(-(-max(0, count - len(self.free_slots[klass])) // self.capacity[klass])))
                                for klass, count in needed.items()}
        transfers = [torch.cuda.Event(), torch.cuda.Event()]
        slot, armed, pool, staged, sent, read, releases = 0, [False, False], expert_stream._helper_pool(), None, [0], [0], []
        from .offload import report_progress

        def send(chosen, size, futures, slot):
            """A staged batch to its slots: the call holds this thread for most of the transfer, while the CPU copies of the next batch run."""
            results = [future.result() for future in futures]
            if direct and results[0] is None:
                raise RuntimeError(f"Expert batch of {self.model_id} larger than its buffer")
            parts = [(place, target, start, nbytes) for place, (target, bank, _) in enumerate(chosen) for start, _, nbytes in self.sources[bank]] if direct else None
            if release_pages and not direct:  # shared-memory GPU: the pages read leave the working set once staged, instead of filling the RAM until it runs short
                self._release_pages([(bank, expert) for _, bank, expert in chosen])
            elif direct:  # those of the experts copied from the mapping, on a helper thread (about 75 ms per GiB); the others were never in RAM
                from . import offload
                copied = [chosen[place][1:] for place in sorted({parts[index][0] for index in results[0][2]})]
                if copied:
                    releases.append(pool.submit(lambda ranges: offload._drop_mapped_pages(offload._mapped_pages(ranges)), [(address + expert * nbytes, nbytes) for bank, expert in copied for _, address, nbytes in self.sources[bank]]))
                self.pages_released.update((bank, expert) for _, bank, expert in chosen)
            if direct:  # each part from its run's place in the buffer, one driver call each (PyTorch's copy_ costs 4 times as much host time)
                offsets, read[0], source, stream = results[0][0], read[0] + results[0][1], staging[slot].data_ptr(), _stream_handle(torch.cuda.current_stream())
                for (_, target, start, nbytes), offset in zip(parts, offsets):
                    if stream is None:
                        target.slab.tensor[target.offset + start:target.offset + start + nbytes].copy_(staging[slot][offset:offset + nbytes], non_blocking=True)
                    elif _memcpy(target.slab.base + target.offset + start, source + offset, nbytes, stream):
                        raise RuntimeError(f"Expert upload of {self.model_id}: cuMemcpyHtoDAsync failed")
            first = 0
            for place in range(1, len(chosen) + 1) if not direct else ():
                if place == len(chosen) or chosen[place][0].slab is not chosen[first][0].slab or chosen[place][0].offset != chosen[place - 1][0].offset + size:
                    target = chosen[first][0]
                    target.slab.tensor[target.offset:target.offset + (place - first) * size].copy_(staging[slot][first * size:place * size], non_blocking=True)
                    first = place
            for target, bank, expert in chosen:
                bank._place(expert, target)
                self.loaded[(bank, expert)] = None
            transfers[slot].record()
            armed[slot] = True
            sent[0] += len(chosen)
            report_progress("Preloading Experts", sent[0], len(additions))

        with tqdm(total=len(additions), desc=f"Preloading Experts - {self.model_id}", unit="expert", mininterval=1 / 3, disable=self.manager().verboseLevel < 1) as progress:
            try:
                for index, (size, batch) in enumerate(batches):
                    runtime.checkpoint()
                    if ahead is not None:
                        ahead.at(index)
                    slot = 1 - slot
                    if armed[slot]:
                        transfers[slot].synchronize()  # the transfers that read this buffer last have completed
                    chosen = sorted(((self._take_slot(self.first[bank] + expert), bank, expert) for bank, expert in batch), key=lambda item: (item[0].slab.id, item[0].offset))
                    if all(bank in self.locked or (bank, expert) in self.hot for _, bank, expert in chosen) and (stream := _stream_handle(torch.cuda.current_stream())) is not None:
                        # all in locked RAM (pin_banks, pin_hot): the GPU reads each part in place at the bus' speed, without the CPU copy into the staging buffers
                        # (about 11 GB/s). A run of a locked bank's neighbouring experts in neighbouring slots: one strided copy per part (a copy per part of each
                        # expert held this thread 19 us a call, 0.6 s for 30,000 parts, and the bus at 31 GB/s instead of 34)
                        first = 0
                        for place in range(1, len(chosen) + 1):
                            target, bank, expert = chosen[place - 1]
                            if place < len(chosen) and (bank, expert) not in self.hot:
                                following, next_bank, next_expert = chosen[place]
                                if next_bank is bank and next_expert == expert + 1 and (bank, next_expert) not in self.hot and following.slab is target.slab and following.offset == target.offset + size:
                                    continue
                            head, head_bank, head_expert = chosen[first]
                            if place - first == 1:
                                for start, address, nbytes in self._expert_parts(head_bank, head_expert):
                                    if _memcpy(head.slab.base + head.offset + start, address, nbytes, stream):
                                        raise RuntimeError(f"Expert upload of {self.model_id}: cuMemcpyHtoDAsync failed")
                            else:
                                for start, address, nbytes in self.sources[head_bank]:
                                    if _copy_rows(head.slab.base + head.offset + start, size, address + head_expert * nbytes, nbytes, nbytes, place - first, stream):
                                        raise RuntimeError(f"Expert upload of {self.model_id}: cuMemcpy2DAsync failed")
                            first = place
                        for target, bank, expert in chosen:
                            bank._place(expert, target)
                            self.loaded[(bank, expert)] = None
                        sent[0] += len(chosen)
                        report_progress("Preloading Experts", sent[0], len(additions))
                        progress.update(len(chosen))
                        continue
                    base = staging[slot].data_ptr()
                    if direct:  # one job: read_direct spreads a run's reads over its own threads
                        futures = [pool.submit(_read_parts, base, staging[slot].numel(), [(address + expert * nbytes, nbytes) for _, bank, expert in chosen for _, address, nbytes in self.sources[bank]])]
                    else:
                        moves = [(offset + place * size, address, nbytes) for place, (_, bank, expert) in enumerate(chosen) for offset, address, nbytes in self._expert_parts(bank, expert)]
                        parts = -(-len(moves) // expert_stream.COPY_THREADS)
                        futures = [pool.submit(_copy_moves, base, moves[first:first + parts]) for first in range(0, len(moves), parts)]
                    if staged is not None:
                        send(*staged)
                        progress.update(len(staged[0]))
                    staged = chosen, size, futures, slot
                if staged is not None:
                    send(*staged)
                    progress.update(len(staged[0]))
            finally:
                for index in range(2):
                    if armed[index]:
                        transfers[index].synchronize()
                    self.upload_staging[index].release()
                for future in releases:
                    future.result()
                if self.slabs_ahead:  # not needed after all (a placement stopped): their VRAM goes
                    for future in itertools.chain.from_iterable(self.slabs_ahead.values()):
                        try:
                            memory_pressure.wait(future)
                        except (torch.OutOfMemoryError, RuntimeError):
                            pass
                self.slabs_ahead = None
        if direct and self.manager().verboseLevel >= 2:
            total = sum(size * len(members) for size, members in batches)
            tqdm.write(f"[MMGP] '{self.model_id}': experts placed, {read[0] / 2**20:.0f} MB read by the drive straight into the buffers, {(total - read[0]) / 2**20:.0f} MB copied from RAM or the file cache")
        return True

    def _upload(self, additions, slots=None):
        """GPU copies of new experts, from their pinned copies (pin()) or else through two pinned buffers: copying the next experts from
        their pageable (mmap) sources overlaps the transfer of the previous ones. These copies are only made when the placement changes.
        Sources that a drive must read are read ahead in large requests, the next expert while the current one is copied (the parallel CPU
        copy would fault them in 64 KiB reads). slots: (bank, expert) -> the expert of that bank whose GPU copy it takes over (adapt())."""
        if self.elastic and slots is None and not self.pinned and self._upload_slots(additions):
            return
        size = max(UPLOAD_STAGING, 2 * max(self.sizes.values()))
        with torch.inference_mode(False):  # reused by the uploads that follow, whatever their inference mode
            staging = [buffer.get(size) for buffer in self.upload_staging]
        if None in staging:
            raise RuntimeError(f"Unable to lock {2 * size / 2**20:.0f} MB of RAM for the expert uploads of {self.model_id}")
        transfers = [torch.cuda.Event(), torch.cuda.Event()]
        slot, offset = 0, 0

        def sources(index):
            bank, expert = additions[index]
            if bank in self.row_banks:
                return []
            return [(tensor.data_ptr(), tensor.numel() * tensor.element_size()) for name in bank.expert_tensor_names
                    if name not in self.pinned.get((bank, expert), {}) for tensor in (getattr(bank, name)[expert],)]

        from .offload import report_progress
        # a placement (not the swaps of adapt() between decoding passes): the experts after the next one, read on read_ahead's thread
        ahead = read_ahead.Ahead(len(additions), sources, [self.sizes[bank] for bank, _ in additions], id(self.manager())) if slots is None else None
        if additions:
            prefetch_ranges(cold_ranges(sources(0)))
        release_pages, read = runtime.shared_memory() and slots is None, []  # a placement on a shared-memory GPU (see _upload_slots)
        try:
            for index, (bank, expert) in enumerate(tqdm(additions, desc=f"Preloading Experts - {self.model_id}", unit="expert", mininterval=1 / 3, disable=self.manager().verboseLevel < 1 or slots is not None)):
                runtime.checkpoint()
                if slots is None:  # a placement, not the swaps of adapt() between decoding passes
                    report_progress("Preloading Experts", index, len(additions))
                if index + 1 < len(additions):
                    if ahead is not None:
                        ahead.at(index + 1)
                    prefetch_ranges(cold_ranges(sources(index + 1)))
                if offset + self.sizes[bank] + 64 * len(bank.expert_tensor_names) > size:
                    transfers[slot].record()
                    slot, offset = 1 - slot, 0
                    transfers[slot].synchronize()  # the transfers that read this buffer last have completed
                tensors = {}
                kept = self.pinned.get((bank, expert), {})
                old = None if slots is None else slots[(bank, expert)]
                target = self._take_slot(self.first[bank] + expert) if self.elastic else None if old is None else bank._resident[old]
                for name in bank.expert_tensor_names:
                    if name in kept:
                        with allocator.weight_allocations():  # expert copies are weights (see _Slab)
                            tensors[name] = (torch.empty_like(kept[name], device="cuda") if target is None else target[name]).copy_(kept[name], non_blocking=True)
                        continue
                    source = getattr(bank, name)[expert]
                    nbytes = source.numel() * source.element_size()
                    staged = staging[slot][offset:offset + nbytes].view(source.dtype).view(source.shape)
                    staged.copy_(source)
                    with allocator.weight_allocations():
                        tensors[name] = (torch.empty_like(source, device="cuda") if target is None else target[name]).copy_(staged, non_blocking=True)
                    offset += -(-nbytes // 64) * 64
                if release_pages:  # shared-memory GPU: its pages leave the working set once staged (by groups: one call per GiB or so)
                    read.append((bank, expert))
                    if len(read) >= PAGES_RELEASED:
                        self._release_pages(read)
                        read = []
                if self.elastic:
                    bank._place(expert, target)
                    self.loaded[(bank, expert)] = None
                    continue
                if target is not None:
                    self._take_over(bank, old, expert)
                    continue
                bank._place(expert, tensors)
                self.loaded[(bank, expert)] = None
                self.nbytes += self.sizes[bank]
            if slots is None:
                report_progress("Preloading Experts", len(additions), len(additions))
        finally:
            transfers[slot].record()
            transfers[slot].synchronize()  # also orders the other buffer's transfers, queued before on the same stream
            if read:
                self._release_pages(read)
        if self.elastic and slots is None:
            drop_behind([span for index in range(len(additions)) for span in sources(index)])  # the GPU's copies replace them

    def _take_over(self, bank, old, new):
        bank._swap(old, new)
        del self.loaded[(bank, old)]
        self.loaded[(bank, new)] = None
        if self.rank_of is None:
            self.rank_of = {item: position for position, item in enumerate(self.ranking)}
        # same bank, same size: the cumulative sizes hold
        low, high = self.rank_of[(bank, new)], self.rank_of[(bank, old)]
        self.ranking[low], self.ranking[high] = (bank, old), (bank, new)
        self.rank_of[(bank, new)], self.rank_of[(bank, old)] = high, low

    def _drop(self, bank, expert):
        if self.elastic:
            self._free_slot(bank._resident[expert], self.first[bank] + expert)
        else:
            self.nbytes -= self.sizes[bank]
        bank._evict(expert)
        del self.loaded[(bank, expert)]
        self.applied = None

    def _placement_changed(self):
        auto_preload = self.manager().auto_preload
        if auto_preload is not None:
            auto_preload.on_expert_change()

    def on_pressure(self, need, parked=False):
        # parked: its offload object is parked (offload.park), any thread may release its copies; reported as the parked blocks moved out are
        count, copies, started = len(self.loaded), len(self.parked_copies), time.perf_counter()
        freed = self._release_copies(need, parked)
        if parked and freed and self.manager().verboseLevel >= 1:
            kept = len(self.parked_copies) - copies
            tqdm.write(f"VRAM short, {freed / (1 << 20):0.0f} MB of experts of parked '{self.model_id}' released ({count - len(self.loaded)} experts, "
                       + (f"{kept} of them kept in reserved RAM, " if kept else "") + f"back when it runs again) in {time.perf_counter() - started:0.2f} s")
        return freed

    def _release_copies(self, need, parked):
        if self.elastic and not (need <= 0 or self.changing or not parked and self.thread != threading.get_ident() or torch.cuda.is_current_stream_capturing()):
            return self._give_back(need + MARGIN, keep=KEEP_PARKED_EXPERTS and parked and runtime.shared_memory(), parked=parked)  # in place: the graphs stay valid; parked on a shared-memory GPU, kept in reserved RAM (KEEP_PARKED_EXPERTS)
        if need <= 0 or self.changing or not parked and self.thread != threading.get_ident() or cuda_graphs.recording() or torch.cuda.is_current_stream_capturing():
            return 0
        victims = [(bank, expert) for bank, expert in reversed(self.loaded) if not bank._leases]
        if not victims:
            return 0
        self.changing = True
        try:
            self._clear_graphs()
            torch.cuda.synchronize()
            freed = 0
            for bank, expert in victims:
                freed += self.sizes[bank]
                self._drop(bank, expert)
                if freed >= need + MARGIN:
                    break
            self.pressure_ceiling = self.nbytes
            self._placement_changed()
            return freed
        finally:
            self.changing = False

    def unload(self, reset=True):
        if reset:
            self.previous_cache = None
        if reset and getattr(self, "extra_read_staging", None):
            self._retire_read_slots()
        if getattr(self, "row_cache", None) is not None:
            self.row_cache = self.cache_plan = None
        self.pages_released = set()
        self._release_parked_copies()
        if self.elastic:
            self._finish_batch()
        if self.loaded:
            if self.elastic:
                self._keep_learned()
            if not self.elastic:
                self._clear_graphs()  # (an elastic placement leaves in place, through the table and the flags its graphs read: they stay valid, and may be kept through the unload)
            torch.cuda.synchronize()
            for item in list(reversed(self.loaded)):
                self._drop(*item)
            if self.elastic:
                self.flush_table()
            self._placement_changed()
        if self.elastic:
            for slab in list(self.slabs.values()):
                self._release_slab(slab)
            self.placed_once = False
        if reset:
            self.started = False
            self.pressure_ceiling = None
            if self.elastic and self.share is not None:
                self._clear_graphs()  # they read the share's table, which goes with the model
                self.release_execution()
            if self.elastic:
                for buffer in self.round_staging:
                    buffer.release()
                self.round_events = [None, None]

    def release_execution(self):
        """What the graphs of the model read of its experts besides their GPU copies: the banks' job buffers and the table of GPU addresses. Released once those graphs are gone
        (offload: after an unload that kept none of them; close()): graphs kept through an unload replay with the same buffers and the same table, which the next placement fills
        in place."""
        for bank in self.banks:
            bank.release_execution_cache()
        if self.elastic and self.table is not None:
            torch.cuda.synchronize()
            if self.share is not None and self.manager().verboseLevel >= 1:
                held, nbytes, asked, landed, missing, jobs, status = self.share_stats()
                ring = self.share[0].stats() if self.share[0] is not None else dict(wait_nanoseconds=0, issued=0, part_nanoseconds=0, parts=0, call_nanoseconds=0, call_max_nanoseconds=0,
                                                                                    calls_under={}, wake_nanoseconds=0, wakes=0, status=0,
                                                                                    fraction=float(np.mean([bank.cpu_share.live for bank in self.banks if bank.cpu_share is not None])))
                tqdm.write(f"Expert Level 2 - {self.model_id}: {held} Experts in Locked RAM ({nbytes / 2**30:.1f} GiB); of {missing} Experts Missing VRAM over {jobs} Jobs, {asked} Copied, "
                           f"{landed} in Time for the GPU; a copy waits {ring['wait_nanoseconds'] / max(ring['issued'], 1) / 1e3:.0f} us to be issued, a CPU part lasts "
                           f"{ring['part_nanoseconds'] / max(ring['parts'], 1) / 1e3:.0f} us; copy call {ring['call_nanoseconds'] / max(ring['issued'], 1) / 1e3:.0f} us (longest "
                           f"{ring['call_max_nanoseconds'] / 1e6:.1f} ms; calls under {ring['calls_under']}), wake-up {ring['wake_nanoseconds'] / max(ring['wakes'], 1) / 1e3:.0f} us, share now {ring['fraction']:.2f}; "
                           f"level 2 {self.level2_store.counts}" + (f", Failure {status or ring['status']}" if status or ring['status'] else ""))
            self._free_share()
            pinned.retire(self.table_memory)
            pinned.retire(self.counts_memory)
            self.table = self.table_host = self.table_memory = None
            self.counts = self.counts_host = self.counts_memory = self.counts_event = None
            self.count_views = {}
            self.table_views, self.table_dirty = {}, False
