# Streaming KV layout adapted from Robbyant LingBot-Map 2.0, copyright 2026 The Robbyant Team Authors.
# WanGP adaptation: per-block MMGP storage, groupwise INT8 history and shared attention. See LICENSE.txt and LICENSES/.
from contextlib import ExitStack

import torch
from mmgp import runtime

from shared import attention_kit

PREFIX = 8
WINDOW = 64
PAST_WINDOW = WINDOW - 1  # the current frame already supplies the last slot
SPECIAL = 5


class BlockBank:
    """Per-block storage. A dynamic ring keeps the cache with its streamed weights when the allocator supports it."""
    def __init__(self, blocks, name, shapes, device, *, with_weights=False):
        self.shapes, self.device = shapes, device
        self.handles = [None] * len(blocks)
        self.ring = None
        if with_weights and device.type == "cuda" and not runtime.dynamic_preload(blocks) and not runtime.weights_resident(blocks):
            self.ring = runtime.state_ring(blocks, name, minimal=True)
        elif runtime.dynamic_state(blocks):
            self.ring = runtime.state_ring(blocks, name, resident=True if with_weights else "dynamic")
        elif device.type == "cuda" and not runtime.weights_resident(blocks):
            self.ring = runtime.state_ring(blocks, name, resident=True)
        self.stored = set()

    def get(self, layer):
        if self.handles[layer] is None:
            self.handles[layer] = (self.ring.reserve(layer, self.shapes) if self.ring is not None else
                                   [torch.empty(shape, dtype=dtype, device=self.device) for shape, dtype in self.shapes])
        return self.handles[layer]

    def commit(self, layer, rows, skip=None):
        if self.ring is None:
            return
        if layer in self.stored:
            self.ring.update(layer, rows, skip=skip)
        else:
            self.ring.store(layer, list(self.handles[layer]), current=True, rows=rows, skip=skip)
            self.stored.add(layer)

    def close(self):
        if self.ring is not None:
            self.ring.release()
        self.handles.clear()


def patch_ranges(start, patches):
    """Chronological runs visible *before* this arrival. The new frame uses one of the 64 window slots."""
    prefix = min(start, PREFIX)
    if prefix:
        yield slice(0, prefix * patches)
    first = max(PREFIX, start - WINDOW + 1)
    if first < start:
        slot = (first - PREFIX) % PAST_WINDOW
        before_wrap = min(start - first, PAST_WINDOW - slot)
        yield slice((PREFIX + slot) * patches, (PREFIX + slot + before_wrap) * patches)
        if first + before_wrap < start:
            yield slice(PREFIX * patches, (PREFIX + start - first - before_wrap) * patches)


class StreamHistory:
    def __init__(self, model, capacity, patches, device):
        self.patches = patches
        self.capacity = capacity
        self.device = device
        self.model = model
        self.resources = ExitStack()

    def prepare(self):
        # Choose the ring after the model's MMGP forward hook has established its actual preload.
        if self.model is None:
            return
        model, device, capacity, patches = self.model, self.device, self.capacity, self.patches
        def shapes(rows):
            return [((rows, 16, 64), torch.int8), ((rows, 16, 64 // attention_kit.GROUP), torch.float16)] * 2
        blocks = model.aggregator.global_blocks
        with ExitStack() as setup:
            # A streamed block reads the large patch bank once for the whole group of arrivals.
            self.patch = BlockBank(blocks, "LingBot Patch History", shapes(min(capacity, PREFIX + PAST_WINDOW) * patches), device, with_weights=True)
            setup.callback(self.patch.close)
            self.special = BlockBank(blocks, "LingBot Camera and Register Tokens", shapes(capacity * SPECIAL), device)
            setup.callback(self.special.close)
            self.camera = BlockBank(model.camera_head.trunk, "LingBot Pose History", [((capacity * 4, 16, 128), torch.bfloat16)] * 2, device)
            setup.callback(self.camera.close)
            self.resources = setup.pop_all()
        self.model = None

    def close(self):
        self.resources.close()

    def commit(self, layer, arrivals, iteration):
        """Write back all new rows while this block owns its slot. A group crossing the end of the patch ring has two spans."""
        start = arrivals[0][0]
        count = sum(n for _, n, keep in arrivals if keep)
        if not count:
            return
        end = start + count
        if iteration is not None:
            offset = iteration * self.capacity
            self.camera.commit(layer, slice(offset + start, offset + end))
            return
        slot = start if start < PREFIX else PREFIX + (start - PREFIX) % PAST_WINDOW
        limit = min(self.capacity, PREFIX + PAST_WINDOW)
        before_wrap = min(count, limit - slot)
        p = self.patches
        skip = slice(end * p, limit * p) if end < limit else None
        self.patch.commit(layer, slice(slot * p, (slot + before_wrap) * p), skip=skip)
        if before_wrap < count:
            self.patch.commit(layer, slice(PREFIX * p, (PREFIX + count - before_wrap) * p))
        self.special.commit(layer, slice(start * SPECIAL, end * SPECIAL), skip=slice(end * SPECIAL, self.capacity * SPECIAL))

    def global_prefix(self, layer, start, count, persistent):
        """Packed order matches the release: prefix/window patches, current patches, then all chronological special tokens."""
        if not start and not persistent:  # an eight-view reconstruction ends at initialization
            return None
        patches = self.patches
        slot = start if start < PREFIX else PREFIX + (start - PREFIX) % PAST_WINDOW
        added = count * patches
        patch_rows = slice(slot * patches, slot * patches + added)
        special_rows = slice(start * SPECIAL, (start + count) * SPECIAL)
        ranges = list(patch_ranges(start, patches))
        past = sum(r.stop - r.start for r in ranges)
        patch_bank, special_bank = self.patch.get(layer), self.special.get(layer)

        @attention_kit.rolling_prefix
        def join(which, current, head_range, *, pack=None):
            heads = slice(head_range.start, head_range.stop)
            bank_index = 2 * (which - 1)
            p, ps = patch_bank[bank_index:bank_index + 2]
            s, ss = special_bank[bank_index:bank_index + 2]
            joined = attention_kit.join_history(current, head_range, (p, ps), ranges,
                                                extra=(s[:special_rows.start], ss[:special_rows.start]), insert=past + added, pack=pack) if start else current
            if joined is None:
                joined = current.new_empty(1, past + added + special_rows.stop, *current.shape[2:])
                offset = 0
                for rows in ranges:
                    end = offset + rows.stop - rows.start
                    attention_kit.dequantize_q8_into(joined[:, offset:end], p[None, rows, heads], ps[None, rows, heads])
                    offset = end
                joined[:, past:past + added].copy_(current[:, :added])
                offset = past + added
                attention_kit.dequantize_q8_into(joined[:, offset:offset + special_rows.start],
                                                s[None, :special_rows.start, heads], ss[None, :special_rows.start, heads])
                joined[:, offset + special_rows.start:].copy_(current[:, added:])
            if persistent:
                attention_kit.quantize_q8_into(current[:, :added], p[None, patch_rows, heads], ps[None, patch_rows, heads])
                attention_kit.quantize_q8_into(current[:, added:], s[None, special_rows, heads], ss[None, special_rows, heads])
            return joined

        return join
