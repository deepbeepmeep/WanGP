# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Statistics over the rows of attention keys and values that SageAttention's quantizers compute at every call (the partial sums of the
key mean by spans of rows: token_mean; the maxima of the values by groups of 128 rows: sage2_sm120.pack_value), kept between calls for
the rows that did not change. A model whose KV cache is rewritten in known ranges of rows between its attention calls keeps, for its keys
and values, a buffer of partials that lives with its cache (partial_buffer of these modules, registered with the cache as CUDA graph
state) and gives at each call the ranges of rows changed since that buffer was filled (an int32 device tensor (RANGES, 2): CUDA graphs
copy it at each replay, nothing is decided at capture). The spans and groups that no changed range overlaps keep their partials, the
others are computed again as before: the results are those of computing them all, bit for bit. A first call must mark every row changed.

    with row_statistics.reuse(Rows(keys_view, key_partial, key_ranges), Rows(values_view, value_partial, value_ranges)):
        attention(q, keys_view, values_view)

The quantizers look up the exact tensor they receive (address, shape and strides): a call on any other tensor (another attention, a copy
the attention made first) computes everything."""
import contextlib
from typing import NamedTuple

import torch

RANGES = 4  # changed ranges per tensor: unused entries are empty ranges (0, 0)


class Rows(NamedTuple):
    tensor: torch.Tensor  # the keys or values the quantizer receives
    partial: torch.Tensor  # the partials kept between calls
    stale: torch.Tensor  # int32 (RANGES, 2): the rows [start, stop) changed since the partials were made


_active = {}


def _identity(tensor):
    return tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride())


@contextlib.contextmanager
def reuse(*entries):
    saved = dict(_active)
    _active.update({_identity(entry.tensor): entry for entry in entries})
    try:
        yield
    finally:
        _active.clear()
        _active.update(saved)


def lookup(tensor):
    """The Rows entry of this exact tensor in the current reuse scope, else None."""
    return _active.get(_identity(tensor)) if _active else None


def ranges(spans, device):
    """The int32 (RANGES, 2) device tensor of row ranges [(start, stop), ...] (at most RANGES)."""
    rows = list(spans) + [(0, 0)] * (RANGES - len(spans))
    return torch.tensor(rows[:RANGES], dtype=torch.int32, device=device)
