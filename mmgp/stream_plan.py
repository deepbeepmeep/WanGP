# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Early, reversible choices for ordinary transformer blocks and dense expert streams."""
import collections
import dataclasses
import hashlib
import json
import math
import os
import statistics
import tempfile
import threading
import time

import torch
from tqdm import tqdm

from . import expert_stream, pinned, read_ahead
from .auto_preload import pool_preference, token_model

_lock = threading.Lock()
_version = 2
_max_age = 30 * 86400
_entries = 128
_period = 8


def _valid_hint(v, now):
    if (not isinstance(v, dict) or type(v.get("pool")) is not bool
            or type(v.get("stage", 0)) not in (int, float) or not 0 <= v.get("stage", 0) < 1e15
            or not all(type(v.get(name)) in (int, float) and 0 < v[name] < 1e15 for name in ("time", "seconds", "pcie"))
            or not 0 <= now - v["time"] < _max_age):
        return False
    if v.get("kind") == "blocks":
        return True
    return (type(v.get("drive")) in (int, float) and 0 < v["drive"] < 1e15 and type(v.get("direct")) is bool
            and type(v.get("fraction")) in (float, int) and 0 <= v["fraction"] <= 1
            and type(v.get("slots")) is int and 0 <= v["slots"] <= expert_stream.MAX_EXTRA_SLOTS)


def _shapes(value, depth=0):
    # Never copy tensor data or retain the inputs. Include conditioning layouts.
    if torch.is_tensor(value):
        return (tuple(value.shape), str(value.dtype), tuple(value.stride()))
    if depth < 3:
        if isinstance(value, (tuple, list)):
            return [_shapes(x, depth + 1) for x in value]
        if isinstance(value, dict):
            return {str(k): _shapes(v, depth + 1) for k, v in value.items()}
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {f.name: _shapes(getattr(value, f.name), depth + 1) for f in dataclasses.fields(value)}
    return type(value).__name__


def _key(*identity):
    return hashlib.sha256(json.dumps(identity, default=str, sort_keys=True).encode()).hexdigest()


def _read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("version") == _version and isinstance(data.get("plans"), dict):
            now = time.time()
            return {k: v for k, v in data["plans"].items() if _valid_hint(v, now)}
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _save(path, key, hint):
    with _lock:
        temp = None
        try:
            plans = _read(path)
            plans[key] = dict(hint, time=time.time())
            keys = sorted(plans, key=lambda k: plans[k]["time"], reverse=True)[:_entries]
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
                temp = f.name
                json.dump({"version": _version, "plans": {k: plans[k] for k in keys}}, f, allow_nan=False)
            os.replace(temp, path)
            temp = None
        except (OSError, ValueError):
            pass  # a read-only or concurrently replaced cache is optional
        finally:
            if temp is not None:
                try:
                    os.unlink(temp)
                except OSError:
                    pass


def _drive(batches):
    """Use the existing parallel drive calibration. Never benchmark in a block hook."""
    volumes, files = set(), {}
    for batch in batches:
        if batch.pinned is not None or not batch.runs:
            return None
        src, size, _ = max(batch.runs, key=lambda x: x[1])
        view = read_ahead._view_of(src, size)
        if view is None:
            return None
        path = view[2]
        if path not in files:
            known = read_ahead._direct_drives.get(path) or read_ahead._drive_of(src)
            if not known:
                return None
            volumes.add(known[0])
            stat = os.stat(path)
            files[path] = (stat.st_size, stat.st_mtime_ns)
    if len(volumes) != 1:
        return None
    volume = volumes.pop()
    entry = read_ahead._load_speeds().get(volume, {})
    gain = read_ahead._known_gain(volume)
    if gain is None or gain < read_ahead.DIRECT_TIE:
        return None
    plan = entry.get("stream_parallel_v1")
    rates = entry.get("stream_parallel_v1_GBs", {})
    rate = entry.get("direct_bytes_per_second", 0)
    if isinstance(plan, (list, tuple)) and len(plan) == 2:
        rate = rates.get(f"{plan[0] >> 20} MiB x {plan[1]}", 0) * 1e9 or rate
    if not 0 < rate < 1e14:
        return None
    return (volume, sorted(files.items()), plan), rate


def can_stream(seconds, size, rate, active=False):
    # Hysteresis keeps a small change of clocks from flipping a plan on every block.
    return seconds * rate >= size * (1.01 if active else 1.08)


def host_split(sizes, seconds, stage, wait, lock_room, ram_room):
    """Total pin target and extra VRAM to keep above the explicit preload.
    The producer can work through the computation of interleaved pinned and resident layers too."""
    total = sum(sizes)
    if not total:
        return 0, 0
    # Unknown speed (e.g. first pass from disk): get real samples before locking weights.
    plain = min(total, int(seconds * stage * len(sizes) / 1.5)) if stage else total
    if wait > 0.05 * seconds:
        plain = min(plain, int(total * seconds / (seconds + wait)))
    # Round up to a whole typical block. The pool makes the final selection
    # from actual aligned sizes and spreads it across the execution order.
    mean = total / len(sizes)
    required = round(math.ceil((total - plain) / mean) * mean)
    locked = min(required, max(0, lock_room), max(0, ram_room))
    return locked, min(total, max(0, total - ram_room, required - locked))


def destinations(initial, groups, fraction):
    """Spend only the additional drive bandwidth, in whole banks spread over each block."""
    from . import offload
    result = set(initial)
    for sizes in groups.values():
        extra = int(sum(sizes.values()) * fraction) - sum(s for b, s in sizes.items() if b in initial)
        if extra > 0:
            result.update(offload._spread_share([b for b in sizes if b not in initial], sizes, extra))
    return result


def create(residency, stream, tokens):
    m, mid = residency.manager(), residency.model_id
    auto = m.auto_preload
    if (not stream.buffered_fill or not stream.independent or not stream.file_banks
            or residency.elastic or residency.stream_pinned or residency.loaded or residency.row_banks
            or token_model(m.models[mid], mid)
            or auto is None or not (auto.planning(mid) or mid in auto.fixed) or mid in m.cuda_graphs
            or not residency.cache_plan or not all(b.dense_pass for b in residency.banks)
            or len(residency.bank_blocks) != len(residency.banks)):
        return None
    try:
        drive = _drive(stream.batches)
    except (OSError, TypeError, ValueError, AttributeError, OverflowError):
        return None
    if drive is None:
        return None
    return StreamPlan(residency, stream, tokens, *drive)


class _Timing:
    def _init_timing(self):
        self.pcie = self.gpu = 0
        self.pool = self.hit = self.sampling = False
        self.index, self.key = -1, None
        self.samples, self.copies = collections.deque(), collections.deque()
        self.events = self.plan.timing_events
        self.recent = collections.deque(maxlen=3)
        self.fastest = math.inf
        self.last_copy = -_period
        self.observed = 0
        self.stage = self.wait = 0
        self.ram_rates = collections.deque(maxlen=5)
        self.waits, self.gaps = collections.deque(), collections.deque(maxlen=4)
        self.last_wait = -1
        self.min_vram = 0
        self.locked = set()
        self.pin_target = 0 if pool_preference(self.manager, self.plan) is not None else None
        self.path = read_ahead._SPEED_PATH.with_name("mmgp_stream_plans.json")

    def _prefer_host(self, extra=0):
        # The drive controls the source of expert batches. Every batch still
        # crosses PCIe, even when its checkpoint pages are already in RAM.
        room = self._room()
        return room and self.gpu * self.pcie > 1.5 * (self.plan.largest + extra)

    def _room(self):
        from . import offload
        m, mid = self.manager, self.mid
        if pool_preference(m, self.plan) is None:
            self.pin_target = None
            return False
        sizes = {}
        self.locked.clear()
        for name in self.plan.order:
            if name in self.plan.protected or name in self.plan.rare:
                continue
            entry = mid + "/" + name
            if offload._pool.involved(m, entry):
                self.locked.add(name)
            elif m.needs_staging(entry):
                sizes[entry] = m._pool_plan(entry).nbytes
        reserved = offload._pool.reserved() + self._queue_bytes()
        available = offload.psutil.virtual_memory().available - offload._stream_floor(m, mid) - reserved
        lock_room = 0 if offload._pool.full else min(available, pinned.room(m.max_reservable_memory) - reserved)
        # A warm mapping in the working set is already paid for. Private CPU
        # weights need no additional file cache either. Count both only once.
        if available < sum(sizes.values()):
            spans = [span for entry in sizes for span in m._view_pages(entry)]
            available += max(0, sum(sizes.values()) - sum(b - a for a, b in spans)) + read_ahead.resident_bytes(spans)
        if sizes and (m.ring is None or m.ring.size < max(sizes.values())):
            if m.ring is None and m.ring_on_demand is not None:
                # The ring can be made lazily on the first streamed transfer.
                largest = max(m._ring_bound(mid), max(sizes.values()))
                ring = offload.RING_DEFAULT_BLOCKS * largest
                if not pinned.fits(reserved + ring, m.max_reservable_memory):
                    ring = 2 * largest
                    if not pinned.fits(reserved + ring, m.max_reservable_memory):
                        # Do not give up GPU copies for a pipeline that cannot
                        # even allocate its staging slots.
                        self.pin_target = None
                        return False
                available -= ring
                lock_room -= ring
            else:
                self.pin_target = None
                return False
        # Include the same held bytes on both sides. Otherwise each poll
        # would take a fraction of what is left until everything was pinned.
        held = [self.plan.sizes[name] for name in self.locked]
        used = sum(held)
        pins, self.min_vram = host_split([*held, *sizes.values()], self.gpu, self.stage, self.wait,
                                         used + max(0, lock_room), used + max(0, available))
        self.pin_target = max(used, pins)
        return True

    def sample_wait(self):
        return self.pin_target is not None and self.sampling and self.index > 0 and self.index != self.last_wait

    def wait_start(self):
        # The transfer thread is about to wait for the staging producer. Only
        # the part exposed on the consumer stream is a GPU bubble.
        self.last_wait = self.index
        return self._mark()

    def staged(self, size, seconds, mark):
        if self.pin_target is None:
            return
        warm = size >= 1 << 20 and seconds > 0
        if mark is not None:
            self.waits.append((mark, self._mark(), warm))
        elif warm and self.sample_wait():
            self.last_wait = self.index
            self.gaps.append(0)
        if warm:
            self.ram_rates.append(size / seconds)
            if len(self.ram_rates) >= 2:
                self.stage = statistics.median(self.ram_rates)

    def wants_copy(self):
        return self.index >= 0 and self.index - self.last_copy >= (1 if self.index < 2 else _period)

    def copied(self, nbytes, start, end):
        self.last_copy = self.index
        self.copies.append((nbytes, start, end))

    def event(self):
        return self.events.pop() if self.events else torch.cuda.Event(enable_timing=True)

    def _mark(self):
        event = self.event()
        event.record()
        return event

    def started(self):
        if self.sampling:
            self.start = self._mark()

    def end(self):
        if self.sampling and self.start is not None:
            self.samples.append((self.representative, self.start, self._mark(), self.markers))
        self.sampling = False

    def _collect(self):
        changed = False
        while self.waits and self.waits[0][1].query():
            start, end, warm = self.waits.popleft()
            if warm:
                self.gaps.append(start.elapsed_time(end) / 1000)
                changed = True
            self.events.extend((start, end))
        if len(self.gaps) >= 2:
            self.wait = statistics.median(self.gaps)
        while self.copies and self.copies[0][2].query():
            size, start, end = self.copies.popleft()
            duration = start.elapsed_time(end) / 1000
            self.events.extend((start, end))
            if duration > 0 and math.isfinite(duration):
                self.pcie = size / duration
                changed = True
        while self.samples and self.samples[0][2].query():
            representative, start, end, markers = self.samples.popleft()
            elapsed = start.elapsed_time(end) / 1000
            if len(markers) == 2:
                (bank, first), (_, second) = markers
                groups = self.groups[self.owner.bank_blocks[bank]]
                if len(set(groups.values())) == 1 and len(groups) > 1:
                    estimate = (start.elapsed_time(first) + first.elapsed_time(second) * len(groups)) / 1000
                    elapsed = min(elapsed, 1.05 * estimate)
            self.events.extend([start, end, *(e for _, e in markers)])
            if elapsed <= 0 or not math.isfinite(elapsed):
                continue
            if representative:
                # The first expert block can include cold reads even between its
                # first two bank markers. Keep the provisional estimate as a
                # second vote until another expert block has actually run.
                if markers and not self.observed and self.gpu:
                    self.recent.append(self.gpu)
                self.recent.append(elapsed)
                self.gpu = statistics.median_low(self.recent) if markers else statistics.median(self.recent)
                if len(markers) == 2 and sum(groups.values()) == self.size:
                    # The timing includes waits for the expert reader. A faster
                    # full-size block bounds the useful overlap, even if several
                    # later blocks wait on cold pages. Reset this bound per pass.
                    self.fastest = min(self.fastest, elapsed)
                    self.gpu = min(self.gpu, self.fastest)
                self.observed += 1
            elif not self.observed and not self.hit and not (self.samples and not self.samples[0][0]):
                # The first ordinary block includes one-time setup. If another
                # ordinary sample is already queued, use it when it completes
                # rather than making an irreversible choice from the cold one.
                self.gpu = elapsed
            changed = True
        return changed


def ordinary(manager, plan, args, kwargs):
    """Entry of a new tower pass. Never inherit a long prompt's decision on a short call."""
    from . import offload
    mid = plan.model_id
    if mid in manager.expert_residency:
        return None
    pref = pool_preference(manager, plan)
    if pref is None or (pref == "auto" and len(manager.preloaded_blocks_per_model[mid]) == len(plan.sizes)):
        return None
    # A short decoder without a model hint must not pay even the sampling cost.
    rows = offload._call_rows(args, kwargs)
    if rows <= getattr(manager.models[mid], "_mm_cpu_compute_max_rows", offload.CPU_COMPUTE_MAX_ROWS):
        return None
    return BlockPlan(manager, plan, pref)


class BlockPlan(_Timing):
    """Ordinary towers have no drive requirement. Compare sampled execution with the largest transfer."""
    def __init__(self, manager, plan, pref):
        self.manager, self.plan, self.mid = manager, plan, plan.model_id
        self.preference = pref
        self._init_timing()
        self.representative, self.markers = True, []
        self.seen = set()

    def _queue_bytes(self):
        return 0

    def _restore(self, args, kwargs):
        plan = self.plan
        plan.follow_settings()
        if plan.block_identity is None:
            model = self.manager.models[self.mid]
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            plan.block_identity = (type(model).__module__, type(model).__qualname__, tuple(plan.sizes.items()),
                                   str(props.name), props.total_memory, str(torch.__version__), torch.version.cuda)
        self.key = _key("blocks", plan.block_identity, plan.structure, _shapes((args, kwargs)), self.preference,
                        self.manager.max_reservable_memory, sorted(plan.protected), read_ahead.cache_first())
        hint = plan.block_hint if plan.block_key == self.key else _read(self.path).get(self.key)
        if hint and hint.get("kind") == "blocks":
            self.hit, self.gpu, self.pcie = True, hint["seconds"], hint["pcie"]
            self.stage = hint.get("stage", 0)
            self.pool = self._prefer_host()

    def begin(self, name, args, kwargs):
        self.index += 1
        self.seen.add(name)
        if self.key is None:
            self._restore(args, kwargs)
        if self._collect() and (self.hit or self.observed >= 2):
            use_pool = self._prefer_host()
            if self.pool != use_pool and self.manager.verboseLevel >= 2:
                target = "host RAM" if use_pool else "automatic VRAM"
                tqdm.write(f"Block placement '{self.mid}' before block {self.index + 1} - {target}, "
                           f"{self.gpu*1000:.2f} ms per block, {self.pcie/1e9:.1f} GB/s PCIe")
            self.pool = use_pool
        self.sampling = self.index < (2 if self.hit else 4) or self.index % _period == 0
        self.start = None

    def finish(self):
        # A skipped tail, exception, early stop or insufficient asynchronous measurements
        # cannot replace a known plan. Leave the last events queued rather than waiting.
        if not self.plan.order.keys() <= self.seen:
            return
        self._collect()
        if self.observed < 2 or not self.pcie:
            return
        hint = dict(kind="blocks", seconds=self.gpu, pcie=self.pcie, stage=self.stage, pool=self._prefer_host())
        previous = self.plan.block_hint if self.plan.block_key == self.key else None
        if (not previous or previous["pool"] != hint["pool"]
                or abs(previous.get("stage", 0) - self.stage) > self.stage * 0.25):
            _save(self.path, self.key, hint)
        self.plan.block_key, self.plan.block_hint = self.key, hint


class StreamPlan(_Timing):
    def __init__(self, residency, stream, tokens, files, rate):
        self.owner, self.stream = residency, stream
        self.manager, self.mid = residency.manager(), residency.model_id
        auto = self.manager.auto_preload
        self.plan = auto.plans.get(self.mid) or auto.fixed[self.mid]
        self.original = frozenset(stream.file_banks)
        sizes = collections.Counter()
        self.groups = collections.defaultdict(collections.Counter)
        for b in stream.batches:
            name = residency.bank_blocks[b.bank]
            sizes[name] += b.nbytes
            self.groups[name][b.bank] += b.nbytes
        self.blocks = set(sizes)
        self.size = max(sizes.values())
        # Only the banks outside the planned RAM cache have to be read again.
        # Completing the ordinary preload is what allows spare VRAM to keep
        # those experts on their first trip through the ring.
        self.required = max(sum(n for bank, n in group.items() if bank in self.original)
                            for group in self.groups.values())
        self.preference = pool_preference(self.manager, self.plan)
        self.calibrated = self.rate = rate
        self.fraction = 0
        self.targets = self.original
        self.bad_windows = 0
        self._init_timing()
        props = torch.cuda.get_device_properties(stream.device)
        self.identity = (files, tokens, tuple(sizes.items()), tuple(self.plan.sizes.items()), stream.regions,
                         str(props.name), props.total_memory, str(torch.__version__), torch.version.cuda,
                         read_ahead.cache_first(), getattr(self.manager, "profile_no", None),
                         self.manager.max_reservable_memory, self.mid in self.manager.pool_models,
                         self.required, self.preference)
        self.limit = stream.read_window(residency.bank_blocks)[1]

    def _queue_bytes(self):
        return max(0, self.limit - len(self.owner.extra_read_staging)) * expert_stream.REGION_BYTES

    def placement_ready(self):
        # Even with all ordinary blocks placed, retaining experts would force a
        # host-streamed pass back onto its initial mix of disk and cache reads.
        # A fast dense prefix can look drive-bound when the expert blocks
        # are not. Wait for the two samples that displace it in the median.
        return not self.pool and self.gpu > 0 and (self.hit or self.observed >= 2)

    def _choose(self, fraction):
        stream = self.stream
        if stream.stop:
            return
        # Retention is apportioned over the initial disk banks. Bypassing
        # additional cache fills now would leave holes beside those GPU
        # copies, especially when cold reads inflate a later timing sample.
        retaining = self.preference == "auto" and bool(self.owner.loaded)
        if retaining:
            fraction = 0
        direct = fraction >= 1
        targets = destinations(self.original, self.groups, fraction) if fraction else self.original
        changed = targets != self.targets or direct != stream.stream_direct
        if changed:
            self.targets = targets
            self.fraction = fraction
            stream.route_remaining(direct, targets)
            if not direct:
                stream.restore_depth = 0
            self.io_start = (stream.drive_bytes, stream.drive_seconds)
            self.limit = stream.read_window(self.owner.bank_blocks)[1]
            if len(self.owner.extra_read_staging) < self.limit:
                stream.grow_slots = lambda: self.owner._grow_read_slots(self.limit)
        # Leave ample time for the bus even if ordinary and expert transfers contend.
        use_pool = self._prefer_host(self.size)
        if use_pool and self.preference == "auto":
            # A fast bus can feed ordinary layers while SSD reads still stall
            # the GPU. Keep the activation-limited preload in that case. Once
            # experts have been retained, preserve their ordinary-block plan
            # through this pass even if a later sample is slower.
            use_pool = not retaining and can_stream(self.gpu, self.required, self.rate, self.pool)
        if self.pool != use_pool or changed:
            self.pool = use_pool
            if self.manager.verboseLevel >= 2:
                source = "direct" if direct else f"mixed ({len(targets)} direct groups)"
                ordinary = "host RAM" if use_pool else "automatic VRAM"
                tqdm.write(f"Expert stream '{self.mid}' before block {self.index + 1} - {source}, "
                           f"{ordinary}, {self.gpu:.3f} s per block, {self.rate/1e9:.2f} GB/s drive, "
                           f"{self.pcie/1e9:.1f} GB/s PCIe" + (" (cached estimate)" if self.hit and not self.index else ""))

    def _restore(self, args, kwargs):
        self.plan.follow_settings()
        self.key = _key(self.identity, self.plan.structure, _shapes((args, kwargs)))
        hint = _read(self.path).get(self.key)
        if not hint or hint.get("kind") == "blocks" or not 0.8 <= hint["drive"] / self.calibrated <= 1.25:
            # A fully preloaded tower may make no ordinary copies to time.
            # Keep only the bus estimate from this model's completed pass.
            # Any new copy replaces it. Block time still needs fresh samples.
            if self.preference == "auto":
                self.pcie = getattr(self.plan, "expert_pcie", 0)
            return
        self.hit, self.gpu, self.pcie = True, hint["seconds"], hint["pcie"]
        self.stage = hint.get("stage", 0)
        fraction = min(hint["fraction"], self._fraction(hint["direct"]))
        self._choose(fraction)
        if fraction >= 1:
            # Start restoring the learned depth during computation. Never register
            # an entire block synchronously before the first kernels can start.
            self.stream.restore_depth = min(hint["slots"], self.limit)

    def begin(self, name, args, kwargs):
        self.index += 1
        if self.key is None:
            self._restore(args, kwargs)
        self._poll()
        self.sampling = self.index < 4 or self.index % _period == 0
        self.start = None
        self.representative = name in self.blocks
        self.markers = []
        if self.representative and not self.sampling and self.observed < 2:
            needed = 2 if self.preference == "auto" and not self.hit else 1
            self.sampling = self.observed + sum(s[0] for s in self.samples) < needed

    def bank_start(self, bank):
        # Bound the cost of a cold block whose trailing batches stall on I/O.
        # Sample only the first prefetched bank, never each individual transfer.
        if self.representative and len(self.markers) < 2:
            self.markers.append((bank, self._mark()))

    def _fraction(self, active):
        if self.bad_windows >= 2:
            return 0
        if can_stream(self.gpu, self.size, self.rate, active):
            return 1
        return self.gpu * self.rate / (1.08 * self.size)

    def _poll(self):
        changed = self._collect()
        if self.stream.stream_direct:
            size, seconds = self.stream.drive_bytes, self.stream.drive_seconds
            amount, duration = size - self.io_start[0], seconds - self.io_start[1]
            if amount >= self.size and duration > 0:
                self.io_start = size, seconds
                observed = amount / duration
                self.bad_windows = self.bad_windows + 1 if not can_stream(self.gpu, self.size, observed, True) else 0
                if self.bad_windows >= 2:
                    self.rate = min(self.rate, observed)
                    changed = True
        if changed and self.gpu:
            fraction = self._fraction(self.stream.stream_direct)
            self._choose(fraction)

    def finish(self):
        # Called after the stream's normal drain. Do not persist aborted passes.
        if self.key is None or self.stream.released_count != self.stream.planned_count:
            return
        # A bypassed bank has not had a cache fill. Do not treat its absence
        # as eviction on a later pass that needs to fall back to the mixed plan.
        if self.owner.cache_plan:
            for bank in self.stream.file_banks.intersection(self.owner.cache_plan):
                self.owner.cache_plan[bank] = 0
        self._poll()
        if self.observed and self.pcie > 0:
            if self.preference == "auto":
                self.plan.expert_pcie = self.pcie
            _save(self.path, self.key, dict(seconds=self.gpu, pcie=self.pcie, stage=self.stage, drive=self.rate,
                  direct=self.stream.stream_direct, fraction=self.fraction, pool=self.pool, slots=len(self.owner.extra_read_staging)))
