# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""RVRT's guided deformable attention (Liang et al. 2022).

Shapes (``N = B · clip``, query-frame major):

- ``q      [N, 1, C, H, W]``: projected queries
- ``kv     [B, clip, 2C, H, W]``: projected keys and values of the clip, concatenated on channels
- ``offset [N, clip · G · K · 2, H, W]``: sampling offsets (dy, dx) in LR px for every query frame,
  clip frame, deformable group and kernel position (``K = kernel_h · kernel_w``)

Semantics, as :func:`deform_attn_reference` computes them:

- Query frame ``b`` sees the frames of its clip in the order ``(n + b) % clip`` (n = 0..clip−1);
  ``offset`` holds one block per n.
- The 2C key/value channels are split into G deformable groups, so the first G/2 groups sample
  the keys and the last G/2 the values, each with its own offsets.
- Sampling is bilinear with zero padding in pixel coordinates (``grid_sample`` with
  ``align_corners=True``) at ``(y − pad + i + dy, x − pad + j + dx)``.
- Each of the ``heads`` heads (``C / heads`` channels) attends over the clip · K samples
  with scale ``(C / heads)^−½``.

The op always runs in FP32 (autocast off): sampling positions in BF16 would round to ~1 px. On CUDA
the fused Triton kernels of ``deform_attn_triton`` run it; :func:`deform_attn_reference` is the pure
PyTorch version (CPU, and the test oracle for the kernels).
"""

from __future__ import annotations

import importlib.util

import torch
import torch.nn.functional as F

if importlib.util.find_spec("triton") is not None:
    from postprocessing.obssplat.core.models.encoders.rvrt import deform_attn_triton
else:  # CPU-only installs without triton: the reference remains
    deform_attn_triton = None

def _check(
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    kernel: tuple[int, int],
    heads: int,
    groups: int,
    clip: int,
):
    n, one, channels, height, width = q.shape
    if one != 1 or kv.shape != (n // clip, clip, 2 * channels, height, width) or n % clip:
        raise ValueError(
            f"expected q [B·clip, 1, C, H, W] and kv [B, clip, 2C, H, W]; got {tuple(q.shape)}, {tuple(kv.shape)}"
        )
    if offset.shape != (n, clip * groups * kernel[0] * kernel[1] * 2, height, width):
        raise ValueError(
            f"offset shape {tuple(offset.shape)} does not match clip {clip}, groups {groups}, kernel {kernel}"
        )
    if channels % heads or (2 * channels) % groups:
        raise ValueError(f"C = {channels} must divide into {heads} heads and 2C into {groups} groups")


def deform_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    kernel: tuple[int, int] = (3, 3),
    heads: int = 12,
    groups: int = 12,
    clip: int = 2,
) -> torch.Tensor:
    """Guided deformable attention ``[N, 1, C, H, W]`` in FP32 (see the module docstring)."""
    from postprocessing.obssplat.core.utils.triton_compat import triton_enabled

    _check(q, kv, offset, kernel, heads, groups, clip)
    with torch.autocast(q.device.type, enabled=False):
        if (
            q.is_cuda
            and triton_enabled()
            and deform_attn_triton is not None
            and deform_attn_triton.supported(q.shape[2], heads, groups)
        ):
            return deform_attn_triton.deform_attn(q, kv, offset.float(), kernel, heads, groups, clip)
        q, kv, offset = (t.float().contiguous() for t in (q, kv, offset))
        return deform_attn_reference(q, kv, offset, kernel, heads, groups, clip)


def _deform_attn_reference_chunked(
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    kernel: tuple[int, int],
    heads: int,
    groups: int,
    clip: int,
) -> torch.Tensor:
    """Memory-bounded no-grad CUDA path for :func:`deform_attn_reference`.

    Avoids materializing ``[N*clip*G, taps*H, W, per_group]`` (which spikes to >10 GiB on
    large tiles) by streaming per query frame, clip frame, tap, and spatial row strips with
    exact online softmax in FP32.
    """
    n, _, channels, height, width = q.shape
    k_h, k_w = kernel
    taps = k_h * k_w
    dtype, device = q.dtype, q.device
    dim = channels // heads
    per_group = 2 * channels // groups
    scale = dim**-0.5

    # Target <= 64 MiB per sampled strip across all groups.
    max_strip_pixels = max(width, (64 << 20) // max(2 * channels * q.element_size(), 1))
    row_chunk = max(8, min(height, max_strip_pixels // max(width, 1)))

    ki, kj = torch.meshgrid(
        torch.arange(k_h, dtype=dtype, device=device),
        torch.arange(k_w, dtype=dtype, device=device),
        indexing="ij",
    )
    tap_dy = (ki.reshape(-1) - k_h // 2).tolist()
    tap_dx = (kj.reshape(-1) - k_w // 2).tolist()
    xs = torch.arange(width, dtype=dtype, device=device)
    inv_w = 2.0 / max(width - 1, 1)
    inv_h = 2.0 / max(height - 1, 1)

    off = offset.view(n, clip, groups, taps, 2, height, width)
    out = q.new_empty((n, 1, channels, height, width))
    neg_inf = float("-inf")

    for b_idx in range(n):
        batch_id = b_idx // clip
        q_b = q[b_idx, 0].view(heads, dim, height, width)
        for y0 in range(0, height, row_chunk):
            y1 = min(height, y0 + row_chunk)
            rows = y1 - y0
            ys = torch.arange(y0, y1, dtype=dtype, device=device)
            q_strip = q_b[:, :, y0:y1, :] * scale  # [heads, dim, rows, width]
            m = torch.full((heads, rows, width), neg_inf, dtype=dtype, device=device)
            denom = torch.zeros((heads, rows, width), dtype=dtype, device=device)
            acc = torch.zeros((heads, dim, rows, width), dtype=dtype, device=device)

            for c_idx in range(clip):
                src_frame = (c_idx + b_idx) % clip
                data = kv[batch_id, src_frame].reshape(groups, per_group, height, width)
                off_bc = off[b_idx, c_idx]  # [G, taps, 2, H, W]
                for t_idx in range(taps):
                    pos_y = ys[:, None] + (tap_dy[t_idx] + off_bc[:, t_idx, 0, y0:y1, :])
                    pos_x = xs[None, :] + (tap_dx[t_idx] + off_bc[:, t_idx, 1, y0:y1, :])
                    grid = torch.stack((pos_x * inv_w - 1.0, pos_y * inv_h - 1.0), dim=-1)
                    sampled = F.grid_sample(
                        data, grid, mode="bilinear", padding_mode="zeros", align_corners=True
                    )
                    keys, vals = sampled.view(2, heads, dim, rows, width).unbind(0)
                    logit = (q_strip * keys).sum(1)  # [heads, rows, width]
                    new_m = torch.maximum(m, logit)
                    alpha = torch.exp(m - new_m)
                    beta = torch.exp(logit - new_m)
                    denom = denom * alpha + beta
                    acc = acc * alpha.unsqueeze(1) + vals * beta.unsqueeze(1)
                    m = new_m
            out[b_idx, 0, :, y0:y1, :] = (acc / denom.unsqueeze(1)).reshape(channels, rows, width)
    return out


def deform_attn_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    offset: torch.Tensor,
    kernel: tuple[int, int] = (3, 3),
    heads: int = 12,
    groups: int = 12,
    clip: int = 2,
) -> torch.Tensor:
    """Pure PyTorch version of :func:`deform_attn` (test oracle, CPU fallback), in the input dtype."""
    _check(q, kv, offset, kernel, heads, groups, clip)
    n, _, channels, height, width = q.shape
    if not torch.is_grad_enabled() and q.is_cuda and n * height * width > 8192:
        return _deform_attn_reference_chunked(q, kv, offset, kernel, heads, groups, clip)
    k_h, k_w = kernel
    taps = k_h * k_w
    dtype, device = q.dtype, q.device

    # kv frames seen by every query frame b, in the op's order: frame (n + b) % clip of sample b // clip
    b = torch.arange(n, device=device)
    frame = (torch.arange(clip, device=device)[None] + b[:, None]) % clip  # [N, clip]
    kv_seen = kv[(b // clip)[:, None], frame]  # [N, clip, 2C, H, W]

    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=device),
        torch.arange(width, dtype=dtype, device=device),
        indexing="ij",
    )
    ki, kj = torch.meshgrid(
        torch.arange(k_h, dtype=dtype, device=device),
        torch.arange(k_w, dtype=dtype, device=device),
        indexing="ij",
    )
    base_y = ys + ki.reshape(-1, 1, 1) - k_h // 2  # [K, H, W]
    base_x = xs + kj.reshape(-1, 1, 1) - k_w // 2
    off = offset.view(n, clip, groups, taps, 2, height, width)
    pos_y, pos_x = base_y + off[:, :, :, :, 0], base_x + off[:, :, :, :, 1]  # [N, clip, G, K, H, W]
    grid = torch.stack([2 * pos_x / (width - 1) - 1, 2 * pos_y / (height - 1) - 1], dim=-1)
    grid = grid.reshape(n * clip * groups, taps * height, width, 2)

    per_group = 2 * channels // groups
    data = kv_seen.reshape(n * clip * groups, per_group, height, width)
    sampled = F.grid_sample(data, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    # [N, clip, 2C, K, H, W] → keys and values per head
    sampled = sampled.view(n, clip, 2, heads, channels // heads, taps, height, width)
    keys, values = sampled[:, :, 0], sampled[:, :, 1]  # [N, clip, heads, dim, K, H, W]

    dim = channels // heads
    query = q.view(n, 1, heads, dim, 1, height, width) * dim**-0.5
    logits = (query * keys).sum(3)  # [N, clip, heads, K, H, W]
    attn = logits.transpose(1, 2).reshape(n, heads, clip * taps, height, width).softmax(2)
    attn = attn.view(n, heads, clip, taps, height, width).transpose(1, 2).unsqueeze(3)
    out = (attn * values).sum((1, 4))  # [N, heads, dim, H, W]
    return out.reshape(n, 1, channels, height, width)
