# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Exact 2D neighborhood attention (NATTEN na2d semantics, dilation 1, no causality) of BF16 tokens.

Each token of a row-major height x width grid attends the window x window tokens around it; near a border the window is shifted inward,
so that every query sees exactly window^2 keys. A program takes a query tile of QH x QW tokens and visits the key tiles of KH x KW tokens
that cover the union of its queries' windows (a rectangle computed from the coordinates: no lists, nothing to build per resolution);
a per-key window test masks the keys outside each query's own window. The tokens keep their order: a tile is gathered by rows.
FP32 scores, softmax and accumulation; P (in [0, 1]) and V multiply in FP16, 3 more bits than BF16."""

import torch
import triton
import triton.language as tl

# compiled once per head dim and tile shape: the grid's size, the window and the scale are runtime values
_NA_INTS = ["height", "width", "window", "sm_scale"]


@triton.jit(do_not_specialize=_NA_INTS)
def _na2d_fwd(Q, K, V, stride_qn, stride_qh, stride_kn, stride_kh, stride_vn, stride_vh, height, width, window, sm_scale,
              HEAD_DIM: tl.constexpr, QH: tl.constexpr, QW: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr):
    tile = tl.program_id(0)
    off_h = tl.program_id(1).to(tl.int64)
    tiles_w = tl.cdiv(width, QW)
    r0 = (tile // tiles_w) * QH
    c0 = (tile % tiles_w) * QW
    lm = tl.arange(0, QH * QW)
    qr = r0 + lm // QW
    qc = c0 + lm % QW
    q_in = (qr < height) & (qc < width)
    offs_k = tl.arange(0, HEAD_DIM)
    q_ptrs = Q + off_h * stride_qh + (qr.to(tl.int64) * width + qc)[:, None] * stride_qn + offs_k[None, :]
    q = tl.load(q_ptrs, mask=q_in[:, None], other=0)
    half = window // 2
    top = tl.minimum(tl.maximum(qr - half, 0), height - window)  # each query's first window row and column
    left = tl.minimum(tl.maximum(qc - half, 0), width - window)
    row_lo = tl.minimum(tl.maximum(r0 - half, 0), height - window)  # the union of the tile's windows (the starts grow with the query)
    row_hi = tl.minimum(tl.maximum(tl.minimum(r0 + QH, height) - 1 - half, 0), height - window) + window
    col_lo = tl.minimum(tl.maximum(c0 - half, 0), width - window)
    col_hi = tl.minimum(tl.maximum(tl.minimum(c0 + QW, width) - 1 - half, 0), width - window) + window
    ln = tl.arange(0, KH * KW)
    m_i = tl.zeros([QH * QW], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([QH * QW], dtype=tl.float32)
    acc = tl.zeros([QH * QW, HEAD_DIM], dtype=tl.float32)
    for kr0 in range(row_lo, row_hi, KH):
        for kc0 in range(col_lo, col_hi, KW):
            kr = kr0 + ln // KW
            kc = kc0 + ln % KW
            k_in = (kr < row_hi) & (kc < col_hi)
            rows = kr.to(tl.int64) * width + kc
            k = tl.load(K + off_h * stride_kh + rows[None, :] * stride_kn + offs_k[:, None], mask=k_in[None, :], other=0)
            qk = tl.dot(q, k, out_dtype=tl.float32) * sm_scale
            keep = (kr[None, :] >= top[:, None]) & (kr[None, :] < top[:, None] + window)
            keep = keep & (kc[None, :] >= left[:, None]) & (kc[None, :] < left[:, None] + window)
            qk = tl.where(keep, qk, -float("inf"))
            new_m = tl.maximum(m_i, tl.max(qk, 1))
            safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.math.exp2(qk - safe_m[:, None])
            alpha = tl.math.exp2(m_i - safe_m)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + off_h * stride_vh + rows[:, None] * stride_vn + offs_k[None, :], mask=k_in[:, None], other=0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16), out_dtype=tl.float32)
            m_i = new_m
    acc = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    tl.store(q_ptrs, acc.to(Q.type.element_ty), mask=q_in[:, None])


from shared.kernels.triton_tuner import LaunchTuner  # noqa: E402 (here: the kernel keeps its lines, its cache key)

TILES = 8, 16, 8, 8  # QH, QW, KH, KW: the fastest of five shapes (RTX 5090), 6 to 34 % ahead of the others; 128-key tiles take 3 times longer
_TUNER = LaunchTuner("wangp_neighborhood_attention", 1, "Neighborhood Attention")
_CONFIGS = ((8, 2), (8, 3), (4, 2))  # num_warps, num_stages: tuned once per GPU on the first rows of a real grid
_TUNE_HEIGHT = 64


def neighborhood_attention_(q, k, v, height, width, window):
    """q [height * width, heads, D] becomes its attention over k / v (same shape), all BF16: a query's rows are read by its own program
    only, before it writes them. window: odd, at most min(height, width)."""
    qh, qw, kh, kw = TILES

    def launch(target, rows, config):
        _na2d_fwd[(triton.cdiv(rows, qh) * triton.cdiv(width, qw), q.shape[1])](
            target, k, v, target.stride(0), target.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), rows, width, window, q.shape[2] ** -0.5 * 1.44269504,
            HEAD_DIM=q.shape[2], QH=qh, QW=qw, KH=kh, KW=kw, num_warps=config[0], num_stages=config[1])

    def scratch():
        rows = min(height, _TUNE_HEIGHT)
        target = q[:rows * width].clone()
        return lambda config: launch(target, rows, config)
    launch(q, height, _TUNER.config("neighborhood_attention", f"d{q.shape[2]}", q.device, _CONFIGS, scratch, min(height, width) >= _TUNE_HEIGHT))
    torch.autograd.graph.increment_version(q)
    return q


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
