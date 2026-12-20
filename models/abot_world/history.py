# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Iris's clean rolling KV window. The reference slots precede circular video rows.

Only completed clean rows are written to MMGP's CPU records. Denoising reads
the old window plus this pass's unquantized current block. Rebase temporal
RoPE after eviction, so the archived keys must remain normalized but unrotated.
"""
import torch
from mmgp import runtime

from shared import attention_kit
from shared.kernels import ops


def spans(start, count, capacity, offset, stride):
    """Contiguous physical row ranges, in logical time order, across a wrap."""
    slot = start % capacity
    first = min(count, capacity - slot)
    if first:
        yield slice(offset + slot * stride, offset + (slot + first) * stride)
    if count > first:
        yield slice(offset, offset + (count - first) * stride)


class IrisHistory:
    def __init__(self, blocks, window, patches, reference_rows):
        self.window, self.patches, self.refs = window, patches, reference_rows
        self.frames = 0
        self.ring = runtime.state_ring(blocks, "Iris World History", resident=False)
        self.handles = [None] * len(blocks)
        rows = reference_rows + patches * window
        self.shapes = [((rows, 24, 128), torch.int8), ((rows, 24, 4), torch.float16)] * 2

    def prepare(self, frames, write):
        first = max(0, self.frames + frames - self.window)
        self.past = self.frames - first
        self.reads = ([slice(0, self.refs)] if self.frames else []) + list(
            spans(first, self.past, self.window, self.refs, self.patches))
        self.writes = []
        if write:
            self.writes = list(spans(self.frames, frames, self.window, self.refs, self.patches))
            if self.frames == 0:
                self.writes[0] = slice(0, self.writes[0].stop)

    def prefix(self, layer, rope):
        if self.handles[layer] is None:
            self.handles[layer] = self.ring.reserve(layer, self.shapes)
        bank = self.handles[layer]

        @attention_kit.rolling_prefix
        def join(which, current, head_range, *, pack=None):
            data, scales = bank[2 * (which - 1):2 * which]
            heads = slice(head_range.start, head_range.stop)
            prefix_rows = rope.shape[1] - current.shape[1]
            joined = attention_kit.join_history(current, head_range, (data, scales), self.reads,
                                                 rope=rope if which == 1 else None, interleaved=True, pack=pack)
            fused = joined is not None
            if not fused:
                joined = current if not prefix_rows else current.new_empty(1, rope.shape[1], *current.shape[2:])
                offset = 0
                for rows in self.reads:
                    stop = offset + rows.stop - rows.start
                    attention_kit.dequantize_q8_into(joined[:, offset:stop], data[None, rows, heads], scales[None, rows, heads])
                    offset = stop
                if prefix_rows:
                    joined[:, offset:].copy_(current)
            offset = 0
            for rows in self.writes:
                stop = offset + rows.stop - rows.start
                attention_kit.quantize_q8_into(current[:, offset:stop], data[None, rows, heads], scales[None, rows, heads])
                offset = stop
            if which == 1 and not fused:
                ops.rounded_norm_rope_(joined, rope, interleaved=True)
            return joined
        return join

    def commit_layer(self, layer):
        for rows in self.writes:
            skip = None
            capacity = self.shapes[0][0][0]
            if self.frames < self.window and len(self.writes) == 1 and rows.stop < capacity:
                skip = slice(rows.stop, capacity)
            if self.frames == 0:
                self.ring.store(layer, self.handles[layer], current=True, rows=rows, skip=skip)
            else:
                self.ring.update(layer, rows, skip=skip)

    def close(self):
        self.ring.release()
        self.handles.clear()
