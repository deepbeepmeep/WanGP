# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""2D neighborhood attention: each token of a grid attends the window x window tokens around it (NATTEN na2d semantics, dilation 1), the
window shifted inward at the borders. A fixed pattern the model was trained with: computed exactly, never approximated by blocks."""
from functools import lru_cache

import torch

from shared.attention import pay_attention
from shared.kernels.dispatch import choose

from . import sparse_kernels

QUERY_BLOCK = 16  # rows and columns of query tokens per masked attention of the PyTorch path


@lru_cache(None)
def _triton_kernel(device):
    if not sparse_kernels.triton_available(device):
        return None
    from shared.kernels.dispatch import triton_dtype_supported
    if not triton_dtype_supported(device, torch.bfloat16):
        return None
    from shared.kernels import neighborhood_attn_triton
    return neighborhood_attn_triton


def _spans(length, window, device):
    """Per block of query rows (or columns): its range, the range of the union of its windows, and which of those each query attends."""
    for start in range(0, length, QUERY_BLOCK):
        stop = min(start + QUERY_BLOCK, length)
        first = (torch.arange(start, stop, device=device) - window // 2).clamp_(0, length - window)
        low = min(max(start - window // 2, 0), length - window)
        high = min(max(stop - 1 - window // 2, 0), length - window) + window
        offset = torch.arange(low, high, device=device) - first[:, None]
        yield slice(start, stop), slice(low, high), (offset >= 0) & (offset < window)


def attention(qkv_list, height, width, window):
    """The attention of q, k, v (batch, height * width, heads, dim), handed off in qkv_list, written over q and returned. window: odd, cut
    to the grid's shorter side."""
    q, k, v = qkv_list
    qkv_list.clear()
    window = min(window, height, width)
    window -= 1 - window % 2
    kernel = _triton_kernel(q.device) if q.dtype == torch.bfloat16 else None
    if choose("Neighborhood Attention", owned_triton=kernel is not None):
        for item in range(q.shape[0]):
            kernel.neighborhood_attention_(q[item], k[item], v[item], height, width, window)
        return q
    q_grid, k_grid, v_grid = (x.view(x.shape[0], height, width, *x.shape[2:]) for x in (q, k, v))
    for rows, key_rows, row_mask in _spans(height, window, q.device):
        for cols, key_cols, col_mask in _spans(width, window, q.device):
            mask = (row_mask[:, None, :, None] & col_mask[None, :, None, :]).flatten(2).flatten(0, 1)
            block = q_grid[:, rows, cols]  # read by this block only: its attention replaces it
            keys, values = (x[:, key_rows, key_cols].flatten(1, 2) for x in (k_grid, v_grid))
            block.copy_(pay_attention([block.flatten(1, 2), keys, values], attention_mask=mask[None, :, None], force_attention="sdpa").reshape(block.shape))
    return q
