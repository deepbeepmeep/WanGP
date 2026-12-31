# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# With ideas of Strata (MIT License, https://github.com/Niko1221/Strata) for reading prompts.
"""A pass of many tokens over banks of experts mostly out of VRAM (prompt reading): the experts without a GPU copy cross the bus once per pass, for all their rows, in a fixed order and ahead of their use, so that the copy engine keeps working while
the GPU computes (the next layer's experts arrive during the current layer's attention). Two pinned slots stage the next batches in order. With room for more, independent workers read future checkpoint batches into their own slots
while the ordinary worker serves RAM. Extra disk destinations can absorb bursts without starting more workers. A ready file batch may fill an already idle region ahead of its turn. The kernels consume the regions in order. Each batch of experts takes one region of a VRAM ring, reused once the kernels that read it have run. Batches of a model of the pinned pool stay in it (Residency):
the next passes send them from there, without the CPU copies, whole since their experts lie one after the other."""
import collections
import itertools
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import allocator, memory_pressure, read_ahead
from .checkpoint_rows import FileRows
from .read_ahead import cold_ranges, prefetch_ranges

ENABLED = "prefill" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # proven: the switch goes with the others at the end
REGION_BYTES = 128 << 20  # a batch of experts: one region of the ring, one launch of the kernels
STAGING_SLOTS = 2  # ordinary double buffering, also the fallback when the reserved RAM has no more room
READ_AHEAD_SLOTS = 2  # optional, one independent checkpoint reader per additional slot
READ_BACKLOG = 2  # optional cold destinations for long mixed passes, no extra readers
READ_GROWTH = 4  # add destinations, never reader threads or VRAM regions
DEFAULT_EXTRA_SLOTS = 12  # the previous limit for passes without a larger block of direct reads
MAX_EXTRA_SLOTS = 60  # at most 64 direct destinations including the initial readers and backlog
READ_STALL = 0.020  # seconds with work queued and all readers waiting for a destination
LONG_READ_STALL = 0.250  # a single long wait for a free destination warrants a growth check
RING_REGIONS = 12  # about one layer and a half of the largest experts: the next layer's can arrive while this one's are read
MIN_RING_REGIONS = 8  # with less free VRAM: a longer chunk reads each expert for more tokens, a longer ring only overlaps more of them
MIN_ALLOCATED_REGIONS = 2  # the ring allocated when the VRAM planned for it is no longer free: a batch read while the next one arrives
AHEAD_TOKENS = 4096  # from this many tokens nearly every expert of a layer is routed: the experts stream before their routing is known; below, each layer's routed experts once it is
COPY_THREADS = 4  # the CPU copies, beside the transfers that read what they wrote: 13 GiB/s with 3 threads, 16 with 4, no more beyond
TAKE_EXPERTS = 16  # experts per job of CPU copies
TRANSFER_STREAMS = int(os.environ.get("WGP_FN_TRANSFER_STREAMS", 2))  # transfers side by side, on as many copy engines: 5-10% on prompts of 1K to 3K tokens, none from 8K, none from a third
CPU_SHARE = float(os.environ.get("WGP_FN_CPU_SHARE", -1))  # of the experts a short prompt would stream, the share the CPU takes; below 0: where both sides end together (1K tokens, in one process: 581-733 -> 692-792 tok/s; 2K about level; a fixed share of 0.25 or more loses)
CPU_SHARE_ROWS = 8  # an expert goes to the CPU for so few rows at most: its time there grows with them, a transfer's does not
STREAM_RATE = 16e9  # bytes per second of the experts that stream, CPU copies included
AHEAD_SHARE = float(os.environ.get("WGP_FN_AHEAD_SHARE", 0.6))  # a short pass sends ahead the locked batches of which it should read at least this share (above 1: none). 3K tokens, against none: 1300 -> 2000 tok/s
POOL_TOKENS = 1024  # a pass of this many tokens at least sends the experts it streams to the pinned pool
pair_seconds = [100e-6]  # what a (token, expert) pair takes on the CPU pool, measured by the passes that share

_copy_streams = {}
_helpers = None


def copy_stream(device, number=0):
    """A stream of the transfers that run beside the GPU's work."""
    if (device, number) not in _copy_streams:
        _copy_streams[(device, number)] = torch.cuda.Stream(device)
    return _copy_streams[(device, number)]


def _helper_pool():
    global _helpers
    if _helpers is None:
        _helpers = ThreadPoolExecutor(max_workers=COPY_THREADS, thread_name_prefix="mmgp_expert_copy")
    return _helpers


def batch_experts(bank):
    """How many experts of a bank a batch holds."""
    return max(1, REGION_BYTES // (bank.expert_nbytes + 64 * len(bank.expert_tensor_names)))


def _take(job):
    source, experts, target = job
    np.take(source, experts, axis=0, out=target, mode="clip")


def file_reads():
    """None where the experts are copied from their checkpoint's mapping, whose pages stay in the working set (the file cache serves their
    next read). Else they are read from their file and nothing of it stays in the working set (read_ahead.split_reads): where every weight
    is to be read by the drive (direct reads "always": True, the drive itself reads what is not in RAM) or mapped copies are off (False)."""
    if not read_ahead.cached_reads() or read_ahead.direct_mode() != "always" and read_ahead.mapped_copies():
        return None
    return read_ahead.direct_mode() == "always"


def _cold_batch(stream, runs):
    cold = cold_ranges([(src, size) for src, size, _ in runs])
    if cold or not getattr(stream, "cache_lead", 0):
        return cold
    # Neighboring experts and smaller fields can leave both ends hot while
    # the weights in between still fault. Probe inside large runs on the
    # cache worker and on demand if the staging worker got there first.
    for src, size, _ in runs:
        if size >= read_ahead.COLD_SEGMENT:
            cold = read_ahead.disk_runs(src, size)
            if cold:
                break
    return cold


def _copy_batch(staged, batch, pool=None, file=None, uncached=False):
    """The batch's experts into a locked buffer on the helpers, a call per job: each holds the GIL once, and the thread that launches the kernels loses it less often (memmoves per run: 2100 tokens/s at 8K, these: 2770). What a drive must read is read first,
    in large requests (the threads would fault it in 64 KiB reads). file (see file_reads): its runs read from their file instead; uncached: a bank
    that the plan does not keep in the file cache (Residency._file_banks): read by the drive unless it is clearly slower so (read_ahead.direct_source)."""
    if getattr(batch, "disk", None):
        from . import checkpoint_rows
        residency = batch.bank._residency() if batch.bank._residency else None
        keep = None if uncached or batch.stream is None or residency is None else residency.row_cache
        checkpoint_rows.stage(staged, batch, keep, pool or _helper_pool())
        return
    if file is None and not getattr(batch, "warmed", False):
        cold = _cold_batch(batch.stream, batch.runs)
        if cold:
            # A place in the cache plan does not mean the pages are already in RAM.
            # Fill cold batches through the parallel buffered reader, then use the
            # mapping on warm passes. Short routed passes keep their normal prefetch.
            if batch.stream is not None and batch.stream.buffered_fill and read_ahead.cached_reads():
                file = False
            else:
                prefetch_ranges(cold)
    if file is not None:
        import ctypes
        base = staged.data_ptr()
        copies = [(base + offset, source, nbytes) for source, nbytes, offset in batch.runs]
        if file and batch.stream is not None:  # only the reusable slots: permanent pinned copies must keep the packed layout
            if uncached and getattr(batch.stream, "stream_direct", False):
                left, batch.transfers = read_ahead.stage_reads(copies, base, staged.numel(), uncached, stream_direct=True)
            else:
                left, batch.transfers = read_ahead.stage_reads(copies, base, staged.numel(), uncached)
        else:
            left, _ = read_ahead.split_reads(copies, file, False, uncached)
        for target, source, nbytes in left:
            ctypes.memmove(target, source, nbytes)  # not in a checkpoint file, or buffered reads turned off by an error of the system
        return
    memory = staged.numpy()
    jobs = []
    for name, (offset, size) in zip(batch.bank.expert_tensor_names, batch.sections):
        source = getattr(batch.bank, name).view(torch.uint8).numpy()  # bytes, whatever the dtype of the checkpoint tensor
        for start in range(0, len(batch.experts), TAKE_EXPERTS):
            part = batch.experts[start:start + TAKE_EXPERTS]
            jobs.append((source, part, memory[offset + start * size:offset + (start + len(part)) * size].reshape(len(part), *source.shape[1:])))
    pool = pool or _helper_pool()
    for future in [pool.submit(_take, job) for job in jobs]:
        future.result()


class _Batch:
    """Experts of a bank in one region: their tensors one after the other, each kind in its section. runs: (source address, bytes, offset in the region). pinned: a locked copy of this layout, which crosses the bus without a CPU copy."""
    __slots__ = ("bank", "experts", "sections", "nbytes", "runs", "disk", "index", "issued", "started", "pinned", "stream", "transfers", "warmed")

    def __init__(self, bank, experts, index, pinned=None, stream=None):
        self.bank, self.index, self.pinned, self.stream = bank, index, pinned, stream  # index: its place in the order of the transfers
        self.issued, self.started = threading.Event(), False
        self.warmed = False
        self.layout(experts)

    def layout(self, experts):
        self.transfers = None  # a packed transfer unless the drive reads into sector-aligned areas of the slot
        self.experts = experts
        self.sections, self.runs, self.disk, offset = [], [], [], 0
        breaks = np.nonzero(np.diff(experts) != 1)[0] + 1
        starts = np.concatenate(([0], breaks))[:len(breaks) + (len(experts) > 0)]
        stops = np.concatenate((breaks, [len(experts)]))[:len(starts)]
        for name in self.bank.expert_tensor_names:
            tensor = getattr(self.bank, name)
            size = tensor.numel() // len(tensor) * tensor.element_size()
            self.sections.append((offset, size))
            if isinstance(tensor, FileRows):
                self.disk.extend((tensor.file, tensor.offset + int(experts[start]) * size, int(stop - start) * size, offset + int(start) * size) for start, stop in zip(starts, stops))
            else:
                address = tensor.data_ptr()
                self.runs.extend((address + int(experts[start]) * size, int(stop - start) * size, offset + int(start) * size) for start, stop in zip(starts, stops))
            offset += -(-len(experts) * size // 64) * 64
        self.nbytes = offset

    def addresses(self, base):
        """int64 [experts, tensors]: where each of its experts lands, from base (the address of its region)."""
        index = np.arange(len(self.experts), dtype=np.int64)[:, None]
        return base + np.array([section for section, _ in self.sections], dtype=np.int64)[None, :] + index * np.array([size for _, size in self.sections], dtype=np.int64)[None, :]


class _Lanes:
    """A short pass with locked batches its routing should read: these leave ahead of it, beside the kernels of the layers before, on a stream of their own; the experts left wait for their layer's routing, on another (in a ring, the order of the transfers has to be that of the kernels)."""
    def __init__(self, device, banks, tokens, staging, regions, kept, share, sent, note, file_banks=None):
        ahead = max(2, regions * 2 // 3)
        self.first = ExpertStream(device, banks, tokens, [], ahead, None, 0.0, sent)
        self.second = ExpertStream(device, banks, tokens, staging, max(2, regions - ahead), kept, share, lane=1, file_banks=file_banks)  # a stream of its own: late, it passes the transfers of the first
        self.ahead, self.regions, self.on_cpu, self.note = False, regions, None, note

    def take(self, bank, routed, routing=None):
        self.note(bank, routed, routing)
        with self.first.cond:
            uses = self.first.plan.get(bank)
            first = uses.popleft() if uses else []
            for batch in first:
                if not batch.started and not routed[batch.experts].any():  # none of it is read
                    batch.layout(batch.experts[:0])
        rest = routed
        if first:
            rest = routed.copy()
            for batch in first:
                rest[batch.experts] = False
        batches = first + self.second.take(bank, rest, routing)
        self.on_cpu = self.second.on_cpu
        return batches

    def addresses(self, bank, batches, wanted=None):
        return self.second.addresses(bank, batches, wanted)

    def wait(self, batch):
        batch.stream.wait(batch)

    def release(self, batch):
        batch.stream.release(batch)

    def close(self):
        self.first.close()
        self.second.close()


class ExpertStream:
    """One pass over banks (in their order of use). take() gives the batches of the bank now running, wait() queues the wait for a batch's transfer on the current stream, release() gives its region back once the kernels reading it are queued."""
    sample_index = -1
    sample_bytes = 0
    cache_lead = 0  # blocks the buffered reader may warm with its single scratch buffer

    def __init__(self, device, banks, tokens, staging, regions=RING_REGIONS, kept=None, share=0.0, sent=None, lane=0, file_banks=None, timing=None):
        self.device, self.region_bytes, self.regions = device, REGION_BYTES, regions
        self.staging = staging
        self.kept = kept  # (bank, experts) -> [(experts, locked copy)] sent whole, the experts left
        self.share, self.on_cpu = share, None  # a pass of few tokens: of the experts it would stream, the share the CPU takes; those of the last bank taken
        self.ring = None  # allocated by the first batches
        self.base = 0
        self.copy_streams = [copy_stream(device, lane + number) for number in range(TRANSFER_STREAMS)]
        self.note = None  # (bank, routed, routing), for each bank taken from its routing
        self.retain = None  # optional dense placement, on the consumer's stream before the region can be reused
        self.copied = [torch.cuda.Event() for _ in range(regions)]
        self.used = [torch.cuda.Event() for _ in range(regions)]
        self.transfers = [torch.cuda.Event(blocking=True) for _ in staging]
        self.pending, self.files = collections.deque(), collections.deque()
        self.staged, self.next_transfer = {}, 0
        self.sent_ahead = set()
        self.free_buffers = collections.deque(range(min(STAGING_SLOTS, len(staging))))
        self.file_buffers = collections.deque(range(STAGING_SLOTS, len(staging)))
        self.armed = [False] * len(staging)
        self.cond = threading.Condition()
        self.warming = None
        self.policy = None
        self.stream_direct = False
        self.restore_depth = 0
        self.drive_bytes = self.drive_seconds = 0
        self.planned_count = self.issued_count = self.released_count = 0
        self.stop = False
        self.error = None
        self.plan, self.batches = {}, []  # bank -> its batches for each of its uses, in order
        self.ahead = tokens >= AHEAD_TOKENS
        self.file = file_reads() if tokens >= POOL_TOKENS else None  # a long pass reads most experts once: a pass of few tokens (decoding) keeps the mapping, read again at once
        self.file_banks = file_banks  # the stage thread needs the cache plan before it can take the very first batch
        # A non-None set (even an empty one) identifies a planned Auto pass.
        self.buffered_fill = self.ahead and os.name == "nt" and file_banks is not None and read_ahead.direct_mode() == "auto"
        if self.ahead:
            for bank in banks:
                batches = self._batches(bank, np.nonzero(bank._flags == 0)[0])
                self.plan.setdefault(bank, collections.deque()).append(batches)
                # Only a planned long pass may bypass earlier RAM batches. A permanently pinned batch already has its source.
                if self.file_buffers and (self.file or self.file_banks and bank in self.file_banks):
                    for batch in batches:
                        (self.pending if batch.pinned is not None else self.files).append(batch)
                else:
                    self.pending.extend(batches)
            self._allocate()
            if timing and self.batches:
                # Choose a full batch near the middle, away from cold setup and
                # short tails. Use the same batch on both streams.
                middle = len(self.batches) // 2
                sample = max(self.batches, key=lambda b: (b.nbytes, -abs(b.index - middle)))
                self.sample_index, self.sample_bytes, self.timing = sample.index, sample.nbytes, timing
        elif sent is not None:  # locked batches sent before their routing is known: the lane of a short pass that runs ahead (_Lanes)
            for bank, parts in sent.items():
                batches = [_Batch(bank, members, self.planned_count + number, pinned, self) for number, (members, pinned) in enumerate(parts)]
                self.plan[bank] = collections.deque([batches])
                self.planned_count += len(parts)
                self.batches.extend(batches)
                self.pending.extend(batches)
            self.ring = torch.empty(min(self.regions, self.planned_count) * self.region_bytes, dtype=torch.uint8, device=self.device)
            self._own_ring()
        readers = min(len(self.file_buffers), len(self.files), READ_AHEAD_SLOTS)
        # A stalled mixed pass can lend surplus destinations to the earlier queue.
        # Without independent readers the ordinary worker can help with both.
        self.lookahead = readers >= 2 and (read_ahead._stream_reads or read_ahead._native_cache) and read_ahead.direct_mode() == "auto"
        self.independent = self.lookahead and len(self.file_buffers) > readers
        self.grow_slots = None
        self._reading = self._stalls = 0
        self._blocked_since = None
        self.threads = [threading.Thread(target=self._stage, name="mmgp_expert_stage", daemon=True)]
        self.threads += [threading.Thread(target=self._stage, args=(True,), name=f"mmgp_expert_read_{i}", daemon=True)
                         for i in range(readers)]
        self.threads += [threading.Thread(target=self._transfer, args=(stream,), name="mmgp_expert_transfer", daemon=True) for stream in self.copy_streams]
        for thread in self.threads:
            thread.start()

    def read_window(self, blocks):
        """One block of planned batches, counting only actual drive destinations against the pinned queue."""
        window = direct = 0
        # A guidance branch can revisit the same block later in this stream.
        for _, group in itertools.groupby(self.batches, key=lambda b: blocks.get(b.bank, b.bank)):
            count = reads = 0
            for batch in group:
                count += 1
                if batch.pinned is None and batch.bank in self.file_banks:
                    reads += 1
            window, direct = max(window, count), max(direct, reads)
        extra = direct - READ_AHEAD_SLOTS - READ_BACKLOG
        return window, min(MAX_EXTRA_SLOTS, max(DEFAULT_EXTRA_SLOTS, extra))

    def warm_cache(self, window, scratch):
        """Read the cold part of the planned Windows cache, independently of the two H2D staging slots."""
        self.cache_lead = 1
        worker = threading.Thread(target=self._warm_cache, args=(window, scratch), name="mmgp_expert_cache", daemon=True)
        worker.start()
        self.threads.append(worker)

    def route_remaining(self, direct, targets):
        """Switch the untouched suffix only. A later staged batch can already own
        a slot needed by an earlier batch, so never insert work before it."""
        with self.cond:
            if self.stop:
                return
            self.stream_direct = direct
            frontier = max((b.index for b in self.batches if b.started or b is self.warming), default=-1)
            used = {b.bank for b in self.batches[:frontier + 1]}
            tail = {b.bank for b in self.batches[frontier + 1:]} - used
            self.file_banks.difference_update(tail)
            self.file_banks.update(tail.intersection(targets))
            pending = sorted((*self.pending, *self.files), key=lambda b: b.index)
            self.pending.clear()
            self.files.clear()
            for batch in pending:
                queue = self.files if batch.pinned is None and batch.bank in self.file_banks else self.pending
                queue.append(batch)
            self.cond.notify_all()

    def _warm_cache(self, window, scratch):
        # The file cache holds the results, so all future groups can share one destination.
        # Never touch excluded banks, even to probe them: their direct reads bypass the cache.
        try:
            base = scratch.data_ptr()
            for batch in self.batches:
                # Check the cache selection only once the batch enters the window.
                # The controller may restore mixed reads while this thread waits.
                if batch.pinned is not None or batch.disk:
                    continue
                with self.cond:
                    while not self.stop and batch.index >= self.released_count + window * self.cache_lead:
                        self.cond.wait()
                    if self.stop or not read_ahead.cached_reads():
                        return
                    if batch.started or batch.bank in self.file_banks or batch.nbytes > REGION_BYTES:
                        continue
                    runs = batch.runs  # take() may replace the layout as routing becomes known
                    self.warming = batch
                reads = [(base + offset, file, size) for src, size, offset in runs
                         if (file := read_ahead.file_source(src, size)) is not None]
                if reads and _cold_batch(self, runs):
                    for src, size, _ in runs:
                        read_ahead.forget_cold(src, size)
                    batch.warmed = read_ahead.read_cached(reads)
                with self.cond:
                    self.warming = None
                    self.cond.notify_all()
        except BaseException as error:
            self._fail(error)

    def _allocate(self):
        if self.ring is None and self.planned_count:
            regions = min(self.regions, self.planned_count) if self.ahead else self.regions
            if allocator.active == "vmm":
                # what is free now, the pass's first activations made: a shorter ring reads the experts in more batches, where an allocation that runs short makes
                # experts leave in the middle of the pass (few can: their banks are in use), then preloaded blocks of the model
                regions = max(MIN_ALLOCATED_REGIONS, min(regions, (allocator.room(self.device) - memory_pressure.HEADROOM) // self.region_bytes))
            self.ring = torch.empty(regions * self.region_bytes, dtype=torch.uint8, device=self.device)
            self._own_ring()

    def _own_ring(self):
        """The ring is allocated on the current stream, whose queued kernels may still use its memory (the allocator reuses blocks in that
        stream's order): the copy streams, which write into it, wait for them first. Without this, a pass's first batches could be
        overwritten by the work queued before it (garbage experts, NaN outputs, from the fourth pass of a MAGI-2 preview)."""
        self.base = self.ring.data_ptr()
        self.regions = self.ring.numel() // self.region_bytes
        for copies in self.copy_streams:
            copies.wait_stream(torch.cuda.current_stream())

    def _batches(self, bank, experts, routing=None):
        count = batch_experts(bank)
        whole, experts = ([], experts) if self.kept is None else self.kept(bank, experts)
        if routing is not None and self.share:  # those routed by the fewest tokens: they cross the bus whole for little work, the CPU reads their rows where they are
            few = experts[routing[experts] <= CPU_SHARE_ROWS]
            few = few[np.argsort(routing[few], kind="stable")]
            if self.share < 0:  # where both sides end together: each expert the CPU takes costs its rows there, and spares the bus its bytes
                bus = (len(experts) - np.arange(1, len(few) + 1)) * bank.expert_nbytes / STREAM_RATE + sum(part.numel() for _, part in whole) / STREAM_RATE
                self.on_cpu = few[:int(np.searchsorted(np.cumsum(routing[few]) * pair_seconds[0] - bus, 0))]
            else:
                self.on_cpu = few[:round(self.share * len(experts))]
            if len(self.on_cpu):
                kept = np.ones(bank.num_experts, dtype=bool)
                kept[self.on_cpu] = False
                experts = experts[kept[experts]]
        parts = whole + [(experts[start:start + count], None) for start in range(0, len(experts), count)]
        batches = [_Batch(bank, part, self.planned_count + number, pinned, self) for number, (part, pinned) in enumerate(parts)]
        self.planned_count += len(batches)
        self.batches.extend(batches)
        return batches

    def _fail(self, error):
        """Reported to the thread that waits for the batches."""
        with self.cond:
            if self.error is None:
                self.error = error
            self.stop = True
            self.cond.notify_all()
            for batch in self.batches:
                batch.issued.set()

    def _stage_queue(self, ahead, buffers):
        queue, other = (self.files, self.pending) if ahead else (self.pending, self.files)
        if not ahead and not self.independent and other and (not queue or other[0].index < queue[0].index):
            # Help finish an earlier file group before occupying slots with future RAM batches.
            queue = other
        elif (not ahead and not buffers and self.cache_lead > 1 and self.independent and queue and queue[0].pinned is None
              and (not other or queue[0].index < other[0].index) and len(self.file_buffers) > READ_AHEAD_SLOTS):
            # One consumer of free_buffers. Reserve the slot here, before a possible
            # wait for the cache worker. _transfer returns it to its original queue
            # by slot number. Never borrow the two readers' last destinations.
            buffers.append(self._stage_slot(self.file_buffers))
        return queue if queue and (buffers or queue[0].pinned is not None) else None

    def _stage_slot(self, buffers):
        # A transfer returns a slot on enqueue, sometimes well before its stream gets
        # past the previous use of the VRAM region. Prefer any already completed copy.
        if self.lookahead and len(buffers) > 1:
            for slot in buffers:
                if not self.armed[slot] or self.transfers[slot].query():
                    buffers.remove(slot)
                    self.armed[slot] = False
                    return slot
        return buffers.popleft()

    def _read_started(self):
        # A slot returned on enqueue may still be in use. Count that wait too,
        # but never count time another reader spent filling a destination.
        if self._blocked_since is not None:
            blocked = time.monotonic() - self._blocked_since
            if blocked >= READ_STALL:
                self._stalls += 2 if blocked >= LONG_READ_STALL else 1
            self._blocked_since = None
        if not self._reading:
            self._busy_since = time.monotonic()
        self._reading += 1

    def _read_finished(self, size=0):
        now = time.monotonic()
        self.drive_seconds = getattr(self, "drive_seconds", 0) + now - self._busy_since
        self._busy_since = now
        self.drive_bytes = getattr(self, "drive_bytes", 0) + size
        self._reading -= 1
        if not self._reading and self.files and not self.file_buffers:
            self._blocked_since = time.monotonic()

    def _extend_read_queue(self):
        # Register RAM on the model thread outside the queue lock. The readers
        # and transfer threads can keep working during registration.
        with self.cond:
            if self.stop or len(self.files) < READ_GROWTH:
                return
            self._stalls = 0
        slots = self.grow_slots()
        if len(slots) < READ_GROWTH:
            self.grow_slots = None
        with self.cond:
            for slot in slots:
                index = len(self.staging)
                self.staging.append(slot)
                self.armed.append(False)
                self.transfers.append(torch.cuda.Event(blocking=True))
                self.file_buffers.append(index)
            self._blocked_since = None
            self.cond.notify_all()

    def _stage(self, ahead=False):
        buffers = self.file_buffers if ahead else self.free_buffers
        monitor = ahead and self.independent
        read_ahead._stream_reader.parallel = bool(self.files or self.lookahead)
        try:
            with torch.inference_mode():
                while True:
                    with self.cond:
                        while not self.stop:
                            queue = self._stage_queue(ahead, buffers)
                            if queue:
                                break
                            self.cond.wait()
                        if self.stop:
                            return
                        batch = queue.popleft()
                        batch.started = True
                        while self.warming is batch and not self.stop:
                            self.cond.wait()
                        if self.stop:
                            return
                        if batch.pinned is not None:  # nothing to copy: its transfer takes its turn
                            self.staged[batch.index] = (batch, None)
                            self.cond.notify_all()
                            continue
                        slot = self._stage_slot(buffers)
                    if self.armed[slot]:
                        self.transfers[slot].synchronize()  # the transfer that read this buffer last is complete
                    if monitor:
                        with self.cond:
                            self._read_started()
                    planned = self.file is None and bool(self.file_banks) and batch.bank in self.file_banks  # left out of the file cache by the plan
                    _copy_batch(self.staging[slot], batch, file=True if planned else self.file, uncached=planned)
                    with self.cond:
                        if monitor:
                            self._read_finished(batch.nbytes)
                        self.staged[batch.index] = (batch, slot)
                        self.cond.notify_all()
        except BaseException as error:
            self._fail(error)

    def _ready_transfer(self):
        # Called under the condition. Never queue a speculative wait on a copy stream:
        # an earlier batch might need it to run the very kernel that releases the region.
        limit = self.released_count + self.regions
        if self.next_transfer >= limit:
            return None
        if self.next_transfer in self.staged:
            index = self.next_transfer
            self.next_transfer += 1
            while self.next_transfer in self.sent_ahead:
                self.sent_ahead.remove(self.next_transfer)
                self.next_transfer += 1
            return self.staged.pop(index)
        if self.lookahead and self.staged:
            for index in sorted(self.staged):
                if index >= limit:
                    break
                batch, slot = self.staged[index]
                if slot is None or not (self.file or self.file_banks and batch.bank in self.file_banks):
                    continue
                if index < self.regions or self.used[index % self.regions].query():
                    self.sent_ahead.add(index)
                    return self.staged.pop(index)
        return None

    def _transfer(self, copies):
        try:
            with torch.inference_mode():
                while True:
                    with self.cond:
                        while not self.stop:
                            ready = self._ready_transfer()
                            if ready is not None:
                                break
                            self.cond.wait()
                        if self.stop:
                            return
                        batch, slot = ready
                    region = batch.index % self.regions
                    with torch.cuda.stream(copies):
                        if batch.index >= self.regions:
                            copies.wait_event(self.used[region])
                        start = region * self.region_bytes
                        source = batch.pinned if slot is None else self.staging[slot]
                        if batch.index == self.sample_index:
                            self.timing[0].record(copies)
                        if batch.transfers is None:
                            self.ring[start:start + batch.nbytes].copy_(source[:batch.nbytes], non_blocking=True)
                        else:  # skip the host sector padding, keep the same packed GPU layout and one completion event
                            for dst, offset, size in batch.transfers:
                                self.ring[start + dst:start + dst + size].copy_(source[offset:offset + size], non_blocking=True)
                        if batch.index == self.sample_index:
                            self.timing[1].record(copies)
                        self.copied[region].record(copies)
                        if slot is not None:
                            self.transfers[slot].record(copies)
                            self.armed[slot] = True
                    with self.cond:
                        self.issued_count += 1
                        if slot is not None:
                            (self.free_buffers if slot < STAGING_SLOTS else self.file_buffers).append(slot)
                        self.cond.notify_all()
                    batch.issued.set()
        except BaseException as error:
            self._fail(error)

    def take(self, bank, routed, routing=None):
        """The batches of bank in their order: planned ahead, or now from its routing (bool [experts]; routing: its tokens per expert). on_cpu then gives the experts left to the CPU."""
        if self.policy is not None and self.policy.sampling:
            self.policy.bank_start(bank)
        self.on_cpu = None
        uses = self.plan.get(bank)
        batches = uses.popleft() if uses else None
        if batches is not None:
            with self.cond:
                for batch in batches:
                    if not batch.started and (batch.pinned is None or not routed[batch.experts].any()):  # what the routing does not read does not cross the bus (a locked copy crosses whole: one transfer)
                        batch.layout(batch.experts[routed[batch.experts]])
        else:
            if self.note is not None:
                self.note(bank, routed, routing)
            batches = self._batches(bank, np.nonzero(routed & (bank._flags == 0))[0], routing)
            self._allocate()
            with self.cond:
                if self.error is not None:
                    raise self.error
                self.pending.extend(batches)
                self.cond.notify_all()
        return batches

    def addresses(self, bank, batches, wanted=None):
        """int64 [experts, tensors] on the GPU: where the experts of the batches of a bank land, zero for the others (and for those wanted, bool [experts], leaves out)."""
        table = np.zeros((bank.num_experts, len(bank.expert_tensor_names)), dtype=np.int64)
        for batch in batches:
            table[batch.experts] = batch.addresses(batch.stream.base + batch.index % batch.stream.regions * batch.stream.region_bytes)
        if wanted is not None:
            table[~wanted] = 0
        return torch.from_numpy(table).pin_memory().to(self.device, non_blocking=True)  # from locked RAM: a copy from pageable RAM would wait for the GPU's queued work

    def wait(self, batch):
        """What is queued next on the current stream runs after the batch's transfer."""
        stalled = None
        if 0 < self.cache_lead < 3 and not self.stream_direct and not batch.issued.is_set():
            # A full ring or a copy already being issued is not a missing source.
            with self.cond:
                if (self.next_transfer == batch.index < self.released_count + self.regions
                        and self.staged and batch.index not in self.staged and batch.pinned is None
                        and batch.bank not in self.file_banks and not self.stop):
                    stalled = time.monotonic()
        batch.issued.wait()
        if self.error is not None:
            raise self.error
        # A CPU enqueue can run just ahead of a healthy producer. Act only
        # after a sustained wait, and only expand an existing cache worker.
        if stalled is not None and time.monotonic() - stalled >= READ_STALL:
            with self.cond:
                self.cache_lead += 1
                self.cond.notify_all()
        torch.cuda.current_stream().wait_event(self.copied[batch.index % self.regions])
        if batch.index == self.sample_index:
            self.timing[2].record()

    def release(self, batch):
        if batch.index == self.sample_index:
            self.timing[3].record()
        if self.retain is not None:
            self.retain(batch)
        self.used[batch.index % self.regions].record(torch.cuda.current_stream())
        with self.cond:
            self.released_count += 1
            self.cond.notify_all()
        if self.grow_slots is not None and (self._stalls >= 2 or
                self.restore_depth and self.released_count % 32 == 1 and
                len(self.staging) < self.restore_depth + STAGING_SLOTS + READ_AHEAD_SLOTS + READ_BACKLOG):
            self._extend_read_queue()

    def close(self):
        with self.cond:
            self.stop = True
            self.cond.notify_all()
        for thread in self.threads:
            thread.join()
        if self.ring is not None:  # kernels and copies of this pass may still be queued: the next pass overwrites its memory from another stream
            torch.cuda.current_stream().synchronize()
            for copies in self.copy_streams:
                copies.synchronize()
        self.ring = None
        self.grow_slots = None
        self.staging = self.pending = self.files = self.staged = None
