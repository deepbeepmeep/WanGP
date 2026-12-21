# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Paired gate/up row maps shared by offline packing and the read-only loader."""
import numpy as np
import torch


def live_order(directory):
    gate, up = np.split(directory.numpy(), 2, axis=1)
    if not np.array_equal(gate == 0, up == 0):
        return None
    dead = gate == 0
    order = np.argsort(dead, axis=1, kind="stable")
    signed = order.astype(np.int16)
    signed[np.take_along_axis(dead, order, axis=1)] |= np.int16(-32768)
    return torch.from_numpy(signed)


def check_order(order, offsets, shape, count):
    """Validate all scatter destinations and packed ranges before the kernels read them."""
    experts, n = shape
    half = n // 2
    if (n % 32 or half > 32768 or order.dtype != torch.int16 or order.shape != (experts, half)
            or offsets.dtype != torch.int32 or offsets.shape != (experts + 1,)):
        raise ValueError("Invalid pruned expert map shape or dtype")
    signed = order.numpy()
    logical = signed & 32767
    if logical.max() >= half:
        raise ValueError("Invalid pruned expert destination")
    seen = np.zeros_like(signed, dtype=bool)
    seen[np.arange(experts)[:, None], logical] = True
    if not seen.all():
        raise ValueError("Duplicate pruned expert destination")
    # Row zero is shared by inactive lanes of a partially populated tile.
    edges = offsets.numpy().astype(np.int64)
    lengths = (signed >= 0).sum(axis=1)
    if (edges[0] != 1 or edges[-1] != count or not np.array_equal(np.diff(edges), 2 * lengths)
            or not np.array_equal(signed >= 0, np.arange(half) < lengths[:, None])):
        raise ValueError("Invalid pruned expert ranges")
