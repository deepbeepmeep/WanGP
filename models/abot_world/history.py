# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Iris's clean rolling KV window. The reference slots precede circular video rows.

Only completed clean rows are committed to MMGP. Denoising reads
the old window plus this pass's unquantized current block. Rebase temporal
RoPE after eviction, so the archived keys must remain normalized but unrotated.
"""
import torch
from mmgp import cuda_graphs, runtime

from shared import attention_kit, kv_history


class IrisHistory:
    def __init__(self, owner, window, patches, reference_rows, total):
        self.owner, self.total, self.window = owner, total, window
        self.patches, self.refs = patches, reference_rows
        # The three current frames are always live, never read from the ring.
        # The anchor contributes one row of frames before the first block.
        self.capacity = min(window - 3, 1 + 3 * kv_history.retained_steps(window // 3, total))
        self.frames = 0
        self.rope = self.conditioning = None
        self.dynamic = runtime.dynamic_preload(owner.blocks) and runtime.dynamic_state(owner.blocks)
        rows = self.refs + patches * self.capacity
        if owner.video_bank is not None and owner.video_bank.rows != rows:
            owner.video_bank.release()
            owner.video_bank = None
        if owner.video_bank is None:
            owner.video_bank = kv_history.History(owner.blocks, "Iris World History", rows, 24, torch.bfloat16,
                                                   "int8", fixed=self.refs, stream=not self.dynamic)
            runtime.on_release(owner, owner.release_cache)
        self.bank = owner.video_bank
        self.ring = self.bank.ring
        self.bank.open(owner, runtime.execution_device(owner))

    def text_cache(self):
        if self.owner.text_bank is None:
            self.owner.text_bank = attention_kit.PrefixCache(self.owner.blocks, dynamic=True, name="Iris Text")
        return self.owner.text_bank

    def prepare(self, frames, write):
        self.past = min(self.frames, self.capacity)
        self.read_window = self.bank.window(self.refs + self.frames * self.patches if self.frames else 0)
        self.writes = ()
        if write:
            spans = list(kv_history.spans(self.frames, frames, self.capacity, self.refs, self.patches))
            if self.frames == 0:
                spans[0] = slice(0, spans[0].stop)
            self.writes = tuple((rows.start, rows.stop) for rows in spans)

    @staticmethod
    def store(bank, which, current, head_range, window, runs):
        record = kv_history.plane(bank, which)
        if len(runs) == 1:
            # One address-independent graph for every contiguous clean update.
            kv_history.store(record, current, head_range, window)
        else:
            tail, head = runs
            fixed = window[1]
            kv_history.store_rows(record, current[:, :tail], head_range, slice(len(record[0]) - tail, None))
            kv_history.store_rows(record, current[:, tail:], head_range, slice(fixed, fixed + head))

    @staticmethod
    def prefix(bank, window, runs, rope):
        @attention_kit.rolling_prefix
        def join(which, current, head_range, *, pack=None):
            joined = kv_history.join(kv_history.plane(bank, which), current, head_range, window,
                                     rope=rope if which == 1 else None, interleaved=True, pack=pack)
            if runs:
                IrisHistory.store(bank, which, current, head_range, window, runs)
            return joined
        return join

    def commit_layer(self, layer):
        for start, end in self.writes:
            self.bank.commit(layer, start, end, self.frames == 0)

    def close(self):
        self.bank.close(self.owner)
        self.owner.inputs.park(self.owner)
        cuda_graphs.park_state(self.owner, "Iris Positions")
        self.rope = None
