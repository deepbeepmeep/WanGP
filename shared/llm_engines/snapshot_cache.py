# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Immutable CPU cache segments: share a stable prefix, copy only the changed tail."""

import torch

from mmgp import transfer


def cache_prefix(snapshot, count):
    """A read-only view over the first count rows/pages, in sequence order."""
    segments = []
    axis = snapshot["axis"]
    for start, saved in snapshot["segments"]:
        take = min(count, saved.shape[axis])
        if not take:
            break
        segments.append((start, saved.narrow(axis, 0, take)))
        count -= take
    if count:
        raise ValueError("Saved cache does not cover its reusable prefix.")
    return dict(snapshot, segments=segments)


def snapshot_cache(tensor, ranges, *, axis, previous=None, reuse=0):
    segments = cache_prefix(previous, reuse)["segments"] if reuse else []
    remaining = reuse
    for start, end in ranges:
        skipped = min(remaining, end - start)
        start += skipped
        remaining -= skipped
        if start < end:
            segments.append((start, transfer.move(tensor.detach().as_subclass(torch.Tensor).narrow(axis, start, end - start), "cpu")))
    return {"shape": tuple(tensor.shape), "axis": axis, "segments": segments}


def restore_cache(tensor, snapshot):
    axis = snapshot["axis"]
    for start, saved in snapshot["segments"]:
        transfer.copy_(tensor.narrow(axis, start, saved.shape[axis]), saved)
