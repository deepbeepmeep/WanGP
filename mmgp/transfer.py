# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Copies between the GPU and RAM of views with gaps, without a temporary of their size.

A view has gaps when its elements do not fill one range of memory: a range of an axis after others (the pages of a [layers, pages, ...]
cache, a window of frames of a [batch, channels, frames, ...] video), a step slice. PyTorch moves bytes between devices in one linear
transfer: a side with gaps, or two sides whose layouts differ, is first made contiguous in a temporary of the whole view on its own device
(the GPU for a GPU view, in both directions), a GPU copy of GBs for a long context's KV cache. Here a view is copied by parts: its
contiguous strips directly when they are large, otherwise chunks of at most STAGING_BYTES that PyTorch stages, so that no temporary
exceeds STAGING_BYTES whatever the layout. A whole tensor that is only permuted (no gaps) is moved by PyTorch as it is, in one transfer.

RamWriter: results that leave the GPU piece by piece (a decoder's tiles, chunks of frames) written to their RAM buffer without the
caller waiting for the GPU. A copy from the GPU to ordinary RAM blocks until the GPU has finished everything queued before it, and the
GPU then idles while the next operations are prepared. Only locked RAM receives such a copy asynchronously: each piece is queued into
one of a few buffers of locked RAM (mmgp.pinned: exact sizes, counted in the reserved RAM budget, unlocked at a quiet point) and moved
to its destination once the GPU has passed it, at a later write (without waiting unless every buffer is still pending) or at close().
The source stays referenced until then: its memory is not handed to anything else while the copy is pending. The locked buffers
cost a few tens of milliseconds to set up: for a result of one small piece per call, one blocking copy is faster."""
from collections import deque
from contextlib import contextmanager
import ctypes
import sys
import threading
import time
import weakref

import torch

from . import pinned

STAGING_BYTES = 16 << 20  # the largest temporary of a copy: parts of a view below it are staged by PyTorch (fewer, larger transfers)
_pause = threading.local()


@contextmanager
def _pause_buffer(manager):
    """Borrow one contiguous region without waiting for, resetting or draining the weight prefetcher."""
    size = STAGING_BYTES
    for ring in (getattr(manager, "ring", None), getattr(getattr(manager, "stager", None), "base_ring", None)):
        if ring is None:
            continue
        with ring.cond:
            if ring.cancelled or ring.jobs or ring.size < size or ring.buffer is None:
                continue
            if any(region[2] is None or not region[2].query() for region in ring.regions):
                continue
            region = ring._reserve(size)
        try:
            yield ring.buffer[region[0]:region[1]]
        finally:
            ring.release(region, torch.cuda.Event())  # drained before leaving the scope
        return
    cap = getattr(manager, "max_reservable_memory", 0)
    if not cap:
        # Standalone graph pools can also coexist with a managed model.
        managers = getattr(sys.modules.get("mmgp.offload"), "_managers", ())
        cap = min((m.max_reservable_memory for m in list(managers) if getattr(m, "max_reservable_memory", 0)), default=0)
    # Several graph pools may suspend together. Share one ring until the next
    # pinned.collect(), holding no strong reference between transfers.
    ref = getattr(_pause, "available", None)
    _pause.available = None
    buffer = ref() if ref is not None else None
    if buffer is None:
        with torch.inference_mode(False):
            buffer = pinned.empty(size, "pause ring", cap, flags=2)
        if buffer is not None:
            pinned.retire(buffer)
    try:
        yield buffer
    finally:
        if buffer is not None:
            _pause.available = weakref.ref(buffer)


def _doorbell(buffer, stream):
    # One mapped word for this stream. A stream-ordered write after the DMA signals that
    # the oldest slot can be read or overwritten. No spinning host server or kernel JIT.
    if torch.version.hip:
        return None
    from . import mapped
    try:
        address = mapped._device_pointer(buffer.data_ptr())
        write = mapped._driver.cuStreamWriteValue32_v2
    except (RuntimeError, AttributeError, OSError):
        return None
    write.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint)
    word = ctypes.c_uint32.from_address(buffer.data_ptr())
    word.value = 0
    return word, lambda ticket: write(stream.cuda_stream, address, ticket, 0) == 0


def pause_copy(pairs, *, to_ram, manager=None):
    """Synchronous handoff of (flat CUDA bytes, flat RAM bytes) pairs, on the caller's stream.
    Overlap DMA of one slot with the caller copying the other. No PyTorch CPU workers."""
    if not pairs:
        return
    def direct():
        for gpu, ram in pairs:
            if to_ram:
                ram.copy_(gpu)
            else:
                gpu.copy_(ram)

    if sum(gpu.numel() for gpu, _ in pairs) < 2 * STAGING_BYTES or not pairs[0][0].is_cuda:
        return direct()
    stream = torch.cuda.current_stream(pairs[0][0].device)
    with _pause_buffer(manager) as buffer:
        if buffer is None:
            return direct()
        bell = _doorbell(buffer, stream)
        signal = bell[1] if bell is not None else None
        chunk = (buffer.numel() // 2 - 128)  # keep the doorbell on a separate cache line
        pending = deque()

        def finish():
            ticket, event, dst, src, size = pending.popleft()
            # A bounded wait also reports failed DMA instead of spinning forever on a lost device.
            if event is not None:
                event.synchronize()
            elif bell[0].value < ticket:
                until = time.perf_counter() + 0.002
                while bell[0].value < ticket:
                    if time.perf_counter() >= until:
                        done = torch.cuda.Event(blocking=True)
                        done.record(stream)
                        done.synchronize()
                        break
            if to_ram:
                ctypes.memmove(dst, src, size)

        ticket = 0
        try:
            for gpu, ram in pairs:
                for start in range(0, gpu.numel(), chunk):
                    if len(pending) == 2:
                        finish()
                    size = min(chunk, gpu.numel() - start)
                    offset = 128 + (ticket % 2) * chunk
                    slot, part = buffer[offset:offset + size], gpu[start:start + size]
                    host = ram.data_ptr() + start
                    if to_ram:
                        slot.copy_(part, non_blocking=True)
                    else:
                        ctypes.memmove(slot.data_ptr(), host, size)
                        part.copy_(slot, non_blocking=True)
                    ticket += 1
                    event = None
                    if signal is None or not signal(ticket):
                        signal = None  # disabled stream memory operations on this device
                        event = torch.cuda.Event(blocking=True)
                        event.record(stream)
                    pending.append((ticket, event, host, slot.data_ptr(), size))
            while pending:
                finish()
        except BaseException:
            stream.synchronize()
            raise


def _dense(tensor):
    """Its elements fill one range of memory, in some order of its axes: no gaps, no overlaps."""
    expected = 1
    for size, stride in sorted(((size, stride) for size, stride in zip(tensor.shape, tensor.stride()) if size != 1), key=lambda item: item[1]):
        if stride != expected:
            return False
        expected *= size
    return True


def copy_(dst, src, non_blocking=False):
    """dst.copy_(src) for tensors of the same shape, without a temporary above STAGING_BYTES and without work for PyTorch's CPU threads
    (which then spin): a copy within RAM, a CPU side PyTorch would make contiguous first and a dtype conversion PyTorch would make on the
    CPU (a blocking copy) are done on this thread or on the GPU."""
    if dst.device.type == src.device.type == "cpu":
        return ram_copy_(dst, src)
    if dst.device == src.device or dst.stride() == src.stride() and dst.dtype == src.dtype and _dense(dst):
        return dst.copy_(src, non_blocking=non_blocking)  # on the GPU, or one transfer of the whole range
    size = dst.numel() * max(dst.element_size(), src.element_size())  # a temporary of either side
    if size > STAGING_BYTES:
        rows = dst.shape[0]
        step = STAGING_BYTES * rows // size  # rows of the first axis that fit in STAGING_BYTES together
        for start in range(0, rows, max(step, 1)):
            part = slice(start, start + step) if step > 1 else start  # a chunk, or a row copied by its own parts
            copy_(dst[part], src[part], non_blocking)
        return dst
    if src.device.type == "cpu":  # to the GPU: a contiguous source in its own dtype, converted on the GPU
        if not src.is_contiguous():
            src = ram_copy_(torch.empty(src.shape, dtype=src.dtype), src)
        return dst.copy_(src if src.dtype == dst.dtype else src.to(dst.device, non_blocking=non_blocking), non_blocking=non_blocking)
    source = src if src.dtype == dst.dtype else src.to(dst.dtype)  # to RAM: converted on the GPU
    if dst.is_contiguous():
        return dst.copy_(source, non_blocking=non_blocking)
    return ram_copy_(dst, source.to("cpu"))  # into dst's layout on this thread


def move(tensor, device, dtype=None, non_blocking=False):
    """tensor.to(device, dtype, copy=True) without a temporary above STAGING_BYTES (a dtype conversion converts the whole tensor in one
    otherwise): a tensor without gaps keeps its layout if its dtype is kept, the result is contiguous otherwise."""
    dtype = tensor.dtype if dtype is None else dtype
    if dtype == tensor.dtype and _dense(tensor):
        return tensor.to(device, copy=True, non_blocking=non_blocking)
    return copy_(torch.empty(tensor.shape, dtype=dtype, device=device), tensor, non_blocking)


_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def ram_copy_(destination, source):
    """destination.copy_(source) between CPU tensors of one dtype, on the calling thread alone. PyTorch copies large tensors with its
    pool of threads, which then spin for a while: pieces copied one after the other while the GPU works (tiles, chunks of frames)
    would keep every core busy for little work."""
    if destination.dtype != source.dtype or destination.device.type != "cpu" or source.device.type != "cpu" or destination.element_size() not in _BITS:
        return destination.copy_(source)
    bits = _BITS[destination.element_size()]  # (their bytes: NumPy has no bfloat16)
    destination.detach().view(bits).numpy()[...] = source.detach().view(bits).numpy()
    return destination


def from_ram(tensor, device):
    """tensor.to(device) for a tensor in RAM; a view with gaps is first made contiguous on the calling thread alone (ram_copy_)."""
    if tensor.device.type != "cpu" or _dense(tensor):
        return tensor.to(device)
    return ram_copy_(torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu"), tensor).to(device)


class RamWriter:
    """write(destination, source, done=None): destination (a CPU tensor, or a view of one) receives source (a CUDA tensor of the same
    shape and dtype) without the caller waiting for the GPU nor copying: a helper thread lands each piece once the GPU has passed it (one
    thread, asleep while it waits, copying on its own: PyTorch's pool of threads would spin between the pieces), then calls done(), on
    that thread (on the caller's for a blocking copy; not for a piece abandoned). close() waits for
    what is pending and retires the buffers. depth: pieces that may be pending at once; max_bytes: locked RAM they may hold (None:
    no limit but depth). The caller waits only when every buffer is pending: a writer whose caller must not wait in the middle of its
    work (the GPU runs dry while the next operations are issued) takes a large depth and bounds the bytes. Where locked RAM is
    refused (budget, driver) or source is not on a CUDA device, the copy is the ordinary blocking one. Use as a context manager: an
    exception in its block abandons what is pending."""

    POLL = 0.0005  # seconds between two looks at the GPU's progress by the helper thread

    def __init__(self, kind="decoded output", depth=4, max_bytes=None):
        self.free, self.pending, self.max_bytes, self.bytes = [pinned.Buffer(kind) for _ in range(depth)], deque(), max_bytes, 0
        self.state, self.thread, self.closing, self.abandoned, self.error = threading.Condition(), None, False, False, None

    def __enter__(self):
        return self

    def __exit__(self, kind, *exc):
        self.abandoned = kind is not None
        self.close()

    def _land(self):
        """The helper thread: the oldest pending piece once the GPU has passed it, then its buffer back to the caller."""
        while True:
            with self.state:
                while not self.pending and not self.closing:
                    self.state.wait()
                if not self.pending:
                    return
                target, staged, event, _, buffer, nbytes, done = self.pending[0]
            try:
                while not self.abandoned and not event.query():
                    time.sleep(RamWriter.POLL)  # (asleep, not spinning as a synchronization would)
                if not self.abandoned and self.error is None:
                    target[...] = staged
                    if done is not None:
                        done()
            except BaseException as error:  # reported by close()
                self.error = error
            with self.state:
                self.pending.popleft()
                self.bytes -= nbytes
                self.free.append(buffer)
                self.state.notify_all()

    def _wait(self, ready):
        with self.state:
            while self.pending and not ready():
                self.state.wait()

    def write(self, destination, source, done=None):
        nbytes = source.numel() * source.element_size()
        self._wait(lambda: self.free and (self.max_bytes is None or self.bytes + nbytes <= self.max_bytes))
        with self.state:
            buffer = self.free.pop()
        bits = _BITS.get(source.element_size())
        staging = buffer.get(nbytes) if source.is_cuda and nbytes and bits is not None and destination.dtype == source.dtype else None
        if staging is None:
            with self.state:
                self.free.append(buffer)
            self._wait(lambda: False)
            destination.copy_(source)
            if done is not None:
                done()
            return
        source = source.contiguous()
        staged = staging[:nbytes].view(source.dtype).view(source.shape)
        staged.copy_(source, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        with self.state:  # (their bytes as NumPy arrays, made here: the helper thread only copies)
            self.pending.append((destination.detach().view(bits).numpy(), staged.view(bits).numpy(), event, source, buffer, nbytes, done))
            self.bytes += nbytes
            if self.thread is None:
                self.thread = threading.Thread(target=self._land, name="RamWriter", daemon=True)
                self.thread.start()
            self.state.notify_all()

    def close(self, abandon=False):
        """Waits for the pending pieces and retires the buffers; abandon: the pieces still pending are dropped (their done() not called)."""
        self.abandoned = self.abandoned or abandon
        with self.state:
            self.closing = True
            self.state.notify_all()
        if self.thread is not None:
            self.thread.join()
        for buffer in self.free:
            buffer.release()
        if self.error is not None and not self.abandoned:
            raise self.error
