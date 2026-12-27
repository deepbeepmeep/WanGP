# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Per-layer KV storage and temporal addressing for causal attention.

MMGP controls placement. The model supplies the number of committed rows,
the stationary prefix, positions and the point at which writes become visible.
No block advances a shared Python cursor during CUDA graph replay.
"""
import torch
from mmgp import cuda_graphs, offload, runtime

from shared import attention_kit
from shared.kernels import ops


def retained_steps(window, steps=None):
    """Space needed for a read-before-write window. None means an open stream.

    A bounded job need only commit steps that have a subsequent reader.
    """
    return window if steps is None else min(window, max(0, steps - 1))


def spans(start, count, capacity, offset=0, stride=1):
    """Physical slices in chronological order. start/count/capacity count items, offset counts rows."""
    if start < 0 or not 0 <= count <= capacity or capacity <= 0 or stride <= 0 or offset < 0:
        raise ValueError("Invalid circular history range.")
    first = start % capacity
    before_wrap = min(count, capacity - first)
    if before_wrap:
        yield slice(offset + first * stride, offset + (first + before_wrap) * stride)
    if count > before_wrap:
        yield slice(offset, offset + (count - before_wrap) * stride)


def record_shapes(rows, heads, dim, dtype, precision):
    """One K or V record with its optional per-group scales."""
    if precision == "bf16":
        return [((rows, heads, dim), dtype)]
    if precision not in ("int8", "q4") or dim % attention_kit.GROUP:
        raise ValueError(f"Unsupported KV precision {precision!r} or head dimension {dim}.")
    width, storage = (dim // 2, torch.uint8) if precision == "q4" else (dim, torch.int8)
    return [((rows, heads, width), storage), ((rows, heads, dim // attention_kit.GROUP), torch.float16)]


def plane_shapes(rows, heads, dim, dtype, precision):
    """Two records, K then V."""
    return record_shapes(rows, heads, dim, dtype, precision) * 2


class History:
    """One bounded pair of K/V records per layer.

    Set fixed to the number of leading rows excluded from rotation (zero
    for a pure ring). Leave it unset for externally addressed banks. With
    whole, present a single aligned input to a graph shared across layers.
    """
    def __init__(self, blocks, name, rows, heads, dtype, precision="bf16", *, dim=128, fixed=None, whole=False, stream=False):
        if fixed is not None and not 0 <= fixed < rows:
            raise ValueError("Rolling history needs addressable rows and a nonempty window.")
        self.name, self.rows, self.fixed = name, rows, fixed
        self.shapes = plane_shapes(rows, heads, dim, dtype, precision)
        self.planes = ()
        if whole:
            self.planes = tuple((shape, kind, torch.Size(shape).numel() * kind.itemsize) for shape, kind in self.shapes)
            size = sum(n for _, _, n in self.planes)
            align = offload.BLOCK_ALIGN
            self.shapes = [((-(-size // align) * align,), torch.uint8)]
            self.byte_rows = []
            offset = 0
            for _, _, n in self.planes:
                self.byte_rows.append((offset, n // rows))
                offset += n
        self.handles = []
        self.depth = len(blocks)
        if stream:  # fixed-budget profiles that stream the history with the weights
            self.ring = runtime.state_ring(blocks, name)
        else:
            self.ring = runtime.state_ring(blocks, name, resident="dynamic") if runtime.dynamic_state(blocks) else None
        self.order = self.slots = None

    def open(self, owner, device):
        self.written = 0
        if self.ring is None:
            size = len(self.shapes)
            data = cuda_graphs.state_tensors(owner, self.name, self.shapes * self.depth, device)
            self.handles = [data[i:i+size] for i in range(0, len(data), size)]
        else:
            self.handles = [None] * self.depth
        if self.fixed is not None:
            self.order, = cuda_graphs.state_tensors(owner, self.name + " Order", [((self.rows,), torch.int64)], device)
            self.slots = torch.arange(self.fixed, self.rows, device=device).repeat(2)
            if self.fixed:
                torch.arange(self.fixed, device=device, out=self.order[:self.fixed])

    def window(self, committed, *, stable=True):
        """Prepare once before the layer loop. A concurrent second pass needs a separate order."""
        fixed, size = self.fixed, self.rows - self.fixed
        offset = max(0, committed - self.rows) % size
        slots = self.slots[offset:offset + size]
        if stable:
            self.order[fixed:].copy_(slots)
            order = self.order
        else:
            order = torch.cat((self.order[:fixed], slots)) if fixed else slots
        return min(committed, self.rows), fixed, order

    def changed(self, committed, count):
        """The one contiguous run written by an aligned update, in physical rows."""
        start = committed if committed < self.rows else self.fixed + (committed - self.rows) % (self.rows - self.fixed)
        if count <= 0 or start + count > self.rows:
            raise ValueError("Split a wrapping update into contiguous history spans.")
        return start, start + count

    def layer(self, index):
        if self.handles[index] is None:
            self.handles[index] = self.ring.reserve(index, self.shapes)
            if self.planes:
                self.handles[index][0].zero_()
        return self.handles[index]

    @staticmethod
    def unpack(record, planes):
        if not record or not planes:
            return record
        offset, parts = 0, []
        for shape, kind, n in planes:
            parts.append(record[0][offset:offset+n].view(kind).view(shape))
            offset += n
        return parts

    def commit(self, index, start, end, initial):
        """Notify MMGP outside the block graph, preserving the other rows in its backing record."""
        if self.ring is None:
            return
        if self.planes:
            # MMGP addresses the first dimension. Byte rows preserve direct
            # graph adoption and let streamed blocks save just the changed
            # portions of each packed plane. Initialize the full record once.
            if initial:
                self.ring.store(index, self.handles[index], current=True)
            else:
                for offset, stride in self.byte_rows:
                    self.ring.update(index, slice(offset + start * stride, offset + end * stride))
            return
        self.written = max(self.written, end)
        skip = slice(self.written, self.rows) if self.written < self.rows else None
        if initial:
            self.ring.store(index, self.handles[index], current=True, rows=slice(0, end), skip=skip)
        else:
            self.ring.update(index, slice(start, end), skip=skip)

    def close(self, owner):
        if self.order is not None:
            cuda_graphs.park_state(owner, self.name + " Order")
            self.order = self.slots = None
        if self.handles:
            self.handles = []
            if self.ring is not None:
                self.ring.park()
            else:
                cuda_graphs.park_state(owner, self.name)

    def release(self):
        if self.ring is not None:
            self.ring.release()


def plane(bank, which):
    """Separate K (1) or V (2) and its scales from a layer's borrowed record."""
    half = len(bank) // 2
    return bank[:half] if which == 1 else bank[half:]


def store_rows(record, current, heads, rows, *, whole_fallback=False):
    """Write one contiguous physical interval directly from a borrowed projection head group."""
    selected = slice(heads.start, heads.stop)
    data = record[0][None, rows, selected]
    if len(record) == 1:
        data.copy_(current)
    elif data.dtype == torch.uint8:
        attention_kit.quantize_q4_into(current, data, record[1][None, rows, selected])
    else:
        attention_kit.quantize_q8_into(current, data, record[1][None, rows, selected], whole_fallback=whole_fallback)


def store(record, current, heads, window):
    """Append one run validated by History.changed. Overwrite the oldest slot only after its last read."""
    visible, fixed, order = window
    count = current.size(1)
    if visible == len(record[0]):
        selected = slice(heads.start, heads.stop)
        data = record[0][:, selected]
        rows = order[fixed:fixed+count]
        if len(record) == 1:
            data.index_copy_(0, rows, current[0])
        else:
            attention_kit.store_cache_run(current[0], data, record[1][:, selected], rows)
    else:
        store_rows(record, current, heads, slice(visible, visible + count))


def join(record, current, heads, window, *, prefix=None, rope=None, rotate=slice(None), interleaved=False, pack=None):
    """Read [external prefix, fixed rows, rolling rows, live rows] and rotate in logical order."""
    length, fixed, order = window
    full = length > 0 and length == len(record[0])
    if length:
        joined = attention_kit.join_history(
            current, heads, (record[0], record[1] if len(record) > 1 else None), [slice(0, length)],
            extra=None if prefix is None else (prefix, None), rope=rope, rotate=rotate,
            interleaved=interleaved, pack=pack, origin=order[fixed:fixed+1] if full else None,
            fixed=fixed if full else 0)
        if joined is not None:
            return joined
    selected = slice(heads.start, heads.stop)
    start = 0 if prefix is None else len(prefix)
    end = start + length
    joined = current.new_empty(1, end + current.size(1), *current.shape[2:])
    if start:
        joined[:, :start].copy_(prefix[None, :, selected])
    if length:
        def read(t):
            return t[:, selected].index_select(0, order) if full else t[:length, selected]
        if len(record) == 1:
            joined[0, start:end].copy_(read(record[0]))
        else:
            attention_kit.dequantize_prefix_into(joined[:, start:end], read(record[0])[None], read(record[1])[None])
    joined[:, end:].copy_(current)
    if rope is not None:
        ops.rounded_norm_rope_(joined[:, rotate], rope, interleaved=interleaved)
    return joined
