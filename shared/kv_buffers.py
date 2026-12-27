# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Torch-only KV storage for eager, independently owned streams."""
import torch


def select_rows(key, value, indices, prefix=0):
    """Keep the leading tokens and a per-head selection from the remaining rows.

    Inputs are [batch, heads, tokens, channels]. Build the small row map once
    so neither plane needs an intermediate gather followed by a concatenation.
    """
    if prefix:
        anchors = torch.arange(prefix, device=indices.device).expand(*indices.shape[:-1], prefix)
        indices = torch.cat((anchors, indices + prefix), dim=-1)
    rows = indices.unsqueeze(-1)
    return (key.gather(-2, rows.expand(*indices.shape, key.size(-1))),
            value.gather(-2, rows.expand(*indices.shape, value.size(-1))))


class AppendCache:
    """An eager, single-writer history with full prefix visibility. No eviction.

    Append inference-only [batch, heads, tokens, channels] pairs. Returned
    views borrow the storage. The owning stream discards the cache on reset.
    """
    def __init__(self):
        self.size = 0
        self.planes = None

    def views(self):
        if self.planes is None:
            return None
        return self.planes[0][..., :self.size, :], self.planes[1][..., :self.size, :]

    def append(self, key, value):
        if key.shape[:-1] != value.shape[:-1]:
            raise ValueError("Key and value rows must match.")
        if self.planes is not None:
            for dst, src in zip(self.planes, (key, value)):
                if (dst.shape[:-2] != src.shape[:-2] or dst.size(-1) != src.size(-1)
                        or dst.dtype != src.dtype or dst.device != src.device):
                    raise ValueError("Reset the stream before changing the cache layout.")
        end = self.size + key.size(-2)
        if self.planes is None or end > self.planes[0].size(-2):
            # Grow by at most 1/8 plus rounding to a row. Do not retain an
            # entire extra copy at the end of long speech sessions.
            capacity = end + end // 8
            planes = tuple(x.new_empty((*x.shape[:-2], capacity, x.size(-1))) for x in (key, value))
            if self.planes is not None:
                for dst, src in zip(planes, self.planes):
                    dst[..., :self.size, :].copy_(src[..., :self.size, :])
            self.planes = planes
        for dst, src in zip(self.planes, (key, value)):
            dst[..., self.size:end, :].copy_(src)
        self.size = end
        return self.views()
