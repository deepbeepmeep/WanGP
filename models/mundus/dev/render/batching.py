# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Batches as large as the card allows."""

from collections.abc import Callable

import torch

from mmgp import allocator, runtime
from shared.utils.phase_progress import check_abort

MAX_BATCH = 16
VRAM_FRACTION = 0.6
MIN_SAMPLE_BYTES = 64 << 20


def run_microbatched(
    count: int,
    batch_size: int | None,
    step: Callable[[int, int], None],
    limit: int = MAX_BATCH,
) -> int:
    """Run a step over `count` items, measuring how many fit at once and halving the batch when memory runs out."""
    start = 0
    if not count:
        return 0
    if batch_size is None:
        batch_size = _probe_batch_size(step, limit)
        start = 1
    while start < count:
        check_abort()
        end = min(count, start + batch_size)
        try:
            step(start, end)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            continue
        start = end
    return batch_size


def _probe_batch_size(step: Callable[[int, int], None], limit: int) -> int:
    device = torch.device("cuda", torch.cuda.current_device())
    if allocator.active == "vmm":
        allocator.probe_reset(device)
        live_before = allocator.probe_now(device)
    else:
        live_before = torch.cuda.memory_allocated(device)
    step(0, 1)
    peak = allocator.probe_peak(device) if allocator.active == "vmm" else torch.cuda.max_memory_allocated(device)
    per_sample = max(MIN_SAMPLE_BYTES, peak - live_before)
    return int(max(1, min(limit, (runtime.free_vram() * VRAM_FRACTION) // per_sample)))
