# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fused Triton window attention for RVRT's Swin layers.

Same function as ``WindowAttention``'s SDPA / FlexAttention paths: per window b and head h,
``softmax(q kᵀ · d^−½ + bias_h [+ shift mask]) v`` over the window's N ≤ 128 tokens, with the additive
term (relative-position bias, plus −100 between different shift regions) rounded to the inputs'
dtype and added to the FP32 scores, as the SDPA masks are.

Why a kernel of its own: a window
is tiny (128 tokens × 32 channels per head), and FlexAttention spends ~80 % of its time on the bias:
its ``score_mod`` loads it per score, and its backward accumulates the gradient of the table, shared
by all 256 windows, with one atomic add per score. Here:
- two layouts. ``window_attention``: the qkv projection's output of partitioned windows
  ``[BW, N, 3C]`` → ``[BW, N, C]``. ``window_attention_grid``: the qkv projection's output of the
  *unpartitioned* clip ``[B, D, H, W, 3C]`` → ``[B, D, H, W, C]``; the kernels gather a window's tokens
  with the cyclic shift as index arithmetic (the token at shifted position i is the one at
  ``(i + shift) mod padded``), so the pad / roll / window partition / reverse copies of ``STL`` and
  their backward copies disappear, and the LayerNorm before writes a contiguous tensor. Padding tokens
  (after the norm: zeros, so their q, k, v are the qkv linear's bias) are read as that bias
  (forward only; training crops are multiples of the window);
- a window's row fits whole (N ≤ 128): one-pass softmax, no online rescaling;
- a program handles several windows of one head (``CONFIG``): it loads its bias block once and, in
  the backward, sums the bias gradient over its windows in registers (one atomic add per program);
- the shift mask is arithmetic: a token's region depends only on its position inside the window and
  on whether the window is the last one along each shifted axis (``layers._shift_regions``), so a
  program keeps ``round(bias)`` and ``round(bias − 100)`` and selects per window (no mask table);
- backward in two kernels (no atomics on q / k / v): dQ (+ δ = rowsum(dO ∘ O)) per query block,
  dK, dV and dBias per key block, both recomputing P from the saved log-sum-exp.

Numerics: q, k, v products with FP32 accumulation (IEEE for FP32 inputs); P rounded to the inputs'
dtype before P·V and dS before dS·K / dSᵀ·Q (as flash attention does); the bias gradient is summed in
FP32. Supported: N ≤ 128, head dim a power of two in [16, 128] (``supported``).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# launch configuration per (kernel, shifted): rows per program, windows per program, warps, stages,
# tuned on the GH200 for the grid layout with 4 heads; every forward configuration returns the same
# bits (the row reductions follow the MMA accumulator layout)
CONFIG = {
    ("fwd", False): {"BLOCK": 128, "WINDOWS": 8, "warps": 8, "stages": 3},
    ("fwd", True): {"BLOCK": 64, "WINDOWS": 1, "warps": 4, "stages": 1},
    ("dq", False): {"BLOCK": 64, "WINDOWS": 8, "warps": 4, "stages": 3},
    ("dq", True): {"BLOCK": 64, "WINDOWS": 1, "warps": 4, "stages": 1},
    ("dkv", False): {"BLOCK": 64, "WINDOWS": 8, "warps": 8, "stages": 3},
    ("dkv", True): {"BLOCK": 32, "WINDOWS": 2, "warps": 4, "stages": 3},
    # one-kernel backward (dQ, dK, dV, dbias of whole windows; BLOCK: query rows per step; REPL:
    # copies of the bias gradient the programs' atomic adds are spread over)
    ("fused", False): {"BLOCK": 64, "WINDOWS": 1, "warps": 4, "stages": 1, "REPL": 1},
    ("fused", True): {"BLOCK": 64, "WINDOWS": 1, "warps": 4, "stages": 1, "REPL": 1},
    # per padded window size NP (third key; else the entries above): RVRT's 1 × 8 × 8 windows
    # (feature extraction, reconstruction: 3584 windows of 64 tokens in training)
    ("fwd", False, 64): {"BLOCK": 64, "WINDOWS": 16, "warps": 4, "stages": 3},
    ("fwd", True, 64): {"BLOCK": 64, "WINDOWS": 1, "warps": 4, "stages": 2},
    ("fused", False, 64): {"BLOCK": 64, "WINDOWS": 1, "warps": 4, "stages": 1, "REPL": 4},
    ("fused", True, 64): {"BLOCK": 64, "WINDOWS": 1, "warps": 4, "stages": 1, "REPL": 4},
}
MASK_VALUE = tl.constexpr(-100.0)  # RVRT's shifted-window mask (layers._shift_regions)


def supported(n: int, head_dim: int) -> bool:
    return 1 <= n <= 128 and 16 <= head_dim <= 128 and head_dim & (head_dim - 1) == 0


@triton.jit
def _bias_tables(BIAS, h, offs_q, offs_k, q_ok, k_ok, s_bias_h, s_bias_q, s_bias_k, DT: tl.constexpr):
    """``round(bias)`` and ``round(bias − 100)`` in the inputs' dtype (both exact in it)."""
    bias = tl.load(
        BIAS + h * s_bias_h + offs_q[:, None] * s_bias_q + offs_k[None, :] * s_bias_k,
        mask=q_ok[:, None] & k_ok[None, :],
        other=0.0,
    ).to(tl.float32)
    return bias.to(DT), (bias + MASK_VALUE).to(DT)


@triton.jit
def _regions(offs, WD: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, SD: tl.constexpr, SH: tl.constexpr,
             SW: tl.constexpr):  # fmt: skip
    """Per token of a window: in the shifted-in part along D, H, W (only matters in the last window)."""
    return (offs // (WH * WW)) >= WD - SD, ((offs // WW) % WH) >= WH - SH, (offs % WW) >= WW - SW


@triton.jit
def _additive(
    plain, masked, b, ND, NH, NW, rq, rk, k_ok, SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    HAS_MASK: tl.constexpr,
):  # fmt: skip
    """The FP32 additive term of window b; −inf on padded keys. Only the last windows along a shifted
    axis hold several regions (an 8 × 8 grid: 15 of 64 windows; RVRT's D axis is never shifted)."""
    add = tl.where(k_ok[None, :], plain.to(tl.float32), float("-inf"))
    if HAS_MASK:
        wi = b % (ND * NH * NW)
        last_d = ((wi // (NH * NW)) == ND - 1) & (SD > 0)
        last_h = (((wi // NW) % NH) == NH - 1) & (SH > 0)
        last_w = ((wi % NW) == NW - 1) & (SW > 0)
        if last_d | last_h | last_w:
            rq_d, rq_h, rq_w = rq
            rk_d, rk_h, rk_w = rk
            other = (
                (last_d & (rq_d[:, None] != rk_d[None, :]))
                | (last_h & (rq_h[:, None] != rk_h[None, :]))
                | (last_w & (rq_w[:, None] != rk_w[None, :]))
            )
            add = tl.where(k_ok[None, :], tl.where(other, masked, plain).to(tl.float32), float("-inf"))
    return add


@triton.jit
def _local(offs, WH: tl.constexpr, WW: tl.constexpr):
    """(d, h, w) of window tokens ``offs`` inside their window (independent of the window)."""
    return offs // (WH * WW), (offs // WW) % WH, offs % WW


@triton.jit
def _coords(
    b, offs, local, ND, NH, NW, DD, DH, DW,
    WD: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    GRID: tl.constexpr,
):  # fmt: skip
    """Memory coordinates (c0, c1, c2, c3) of window b's tokens ``offs`` (``local``: their
    ``_local`` coordinates) and whether they are real tokens (not padding). GRID: (batch, d, h, w) of
    the unpartitioned clip, the shifted window's token i being the one at ``(i + shift) mod padded``;
    else (window, token, 0, 0)."""
    if GRID:
        nwin = ND * NH * NW
        wi = b % nwin
        td, th, tw = local
        c1 = ((wi // (NH * NW)) * WD + SD + td) % (ND * WD)
        c2 = (((wi // NW) % NH) * WH + SH + th) % (NH * WH)
        c3 = ((wi % NW) * WW + SW + tw) % (NW * WW)
        return (b // nwin).to(tl.int64), c1, c2, c3, (c1 < DD) & (c2 < DH) & (c3 < DW)
    else:
        return b.to(tl.int64), offs, offs * 0, offs * 0, offs >= 0


@triton.jit
def _offsets(c, s0, s1, s2, s3, I64: tl.constexpr):
    c0, c1, c2, c3, _ = c
    if I64:  # tensors of >= 2^31 elements (long windows of large frames): c1 · s1 overflows int32
        c1, c2, c3 = c1.to(tl.int64), c2.to(tl.int64), c3.to(tl.int64)
    return c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3


@triton.jit
def _fwd_kernel(
    QKV, QKV_BIAS, BIAS, O, LSE,
    sq0, sq1, sq2, sq3, so0, so1, so2, so3, s_bias_h, s_bias_q, s_bias_k,
    BW, ND, NH, NW, DD, DH, DW, scale,
    C: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr, NP: tl.constexpr,
    WD: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    BLOCK: tl.constexpr, WINDOWS: tl.constexpr, HAS_MASK: tl.constexpr, GRID: tl.constexpr,
    HAS_PAD: tl.constexpr, PREC: tl.constexpr, STAGES: tl.constexpr, I64: tl.constexpr,
):  # fmt: skip
    pid, h, qb = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    offs_q = qb * BLOCK + tl.arange(0, BLOCK)
    offs_k = tl.arange(0, NP)
    offs_d = tl.arange(0, D)
    q_ok, k_ok = offs_q < N, offs_k < N
    DT = QKV.dtype.element_ty
    plain, masked = _bias_tables(BIAS, h, offs_q, offs_k, q_ok, k_ok, s_bias_h, s_bias_q, s_bias_k, DT)
    rq, rk = _regions(offs_q, WD, WH, WW, SD, SH, SW), _regions(offs_k, WD, WH, WW, SD, SH, SW)
    lq, lk = _local(offs_q, WH, WW), _local(offs_k, WH, WW)
    add = _additive(plain, masked, 0, ND, NH, NW, rq, rk, k_ok, SD, SH, SW, False)
    if HAS_PAD:  # padding tokens: q, k, v = the qkv linear's bias
        pad_q = tl.load(QKV_BIAS + h * D + offs_d).to(DT)
        pad_k = tl.load(QKV_BIAS + C + h * D + offs_d).to(DT)
        pad_v = tl.load(QKV_BIAS + 2 * C + h * D + offs_d).to(DT)
    for i in tl.range(WINDOWS, num_stages=STAGES):
        b = pid * WINDOWS + i
        w_ok = b < BW  # masks instead of a branch: the loop stays pipelined
        cq = _coords(b, offs_q, lq, ND, NH, NW, DD, DH, DW, WD, WH, WW, SD, SH, SW, GRID)
        ck = _coords(b, offs_k, lk, ND, NH, NW, DD, DH, DW, WD, WH, WW, SD, SH, SW, GRID)
        real_q, real_k = cq[4] & q_ok & w_ok, ck[4] & k_ok & w_ok
        rows_q = _offsets(cq, sq0, sq1, sq2, sq3, I64)[:, None] + h * D + offs_d[None, :]
        rows_k = _offsets(ck, sq0, sq1, sq2, sq3, I64)[:, None] + h * D + offs_d[None, :]
        q = tl.load(QKV + rows_q, mask=real_q[:, None], other=0.0)
        k = tl.load(QKV + C + rows_k, mask=real_k[:, None], other=0.0)
        v = tl.load(QKV + 2 * C + rows_k, mask=real_k[:, None], other=0.0)
        if HAS_PAD:
            q = tl.where(real_q[:, None], q, pad_q[None, :])
            k = tl.where(real_k[:, None] | ~k_ok[:, None], k, pad_k[None, :])
            v = tl.where(real_k[:, None] | ~k_ok[:, None], v, pad_v[None, :])
        if HAS_MASK:
            add = _additive(plain, masked, b, ND, NH, NW, rq, rk, k_ok, SD, SH, SW, True)
        s = tl.dot(q, tl.trans(k), input_precision=PREC) * scale + add
        m = tl.max(s, 1)
        p = tl.exp(s - m[:, None])
        l = tl.sum(p, 1)
        o = tl.dot(p.to(DT), v, input_precision=PREC) / l[:, None]
        rows_o = _offsets(cq, so0, so1, so2, so3, I64)[:, None] + h * D + offs_d[None, :]
        tl.store(O + rows_o, o.to(DT), mask=real_q[:, None])
        tl.store(LSE + (b * H + h) * N + offs_q, m + tl.log(l), mask=q_ok & w_ok)


@triton.jit
def _bwd_dq_kernel(
    QKV, BIAS, O, LSE, DO, DQKV, DELTA,
    sq0, sq1, sq2, sq3, so0, so1, so2, so3, sdo0, sdo1, sdo2, sdo3, sdq0, sdq1, sdq2, sdq3,
    s_bias_h, s_bias_q, s_bias_k,
    BW, ND, NH, NW, DD, DH, DW, scale,
    C: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr, NP: tl.constexpr,
    WD: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    BLOCK: tl.constexpr, WINDOWS: tl.constexpr, HAS_MASK: tl.constexpr, GRID: tl.constexpr,
    PREC: tl.constexpr, STAGES: tl.constexpr, I64: tl.constexpr,
):  # fmt: skip
    """dQ for a block of query rows (all keys of the window) and δ = rowsum(dO ∘ O)."""
    pid, h, qb = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    offs_q = qb * BLOCK + tl.arange(0, BLOCK)
    offs_k = tl.arange(0, NP)
    offs_d = tl.arange(0, D)
    q_ok, k_ok = offs_q < N, offs_k < N
    DT = QKV.dtype.element_ty
    plain, masked = _bias_tables(BIAS, h, offs_q, offs_k, q_ok, k_ok, s_bias_h, s_bias_q, s_bias_k, DT)
    rq, rk = _regions(offs_q, WD, WH, WW, SD, SH, SW), _regions(offs_k, WD, WH, WW, SD, SH, SW)
    lq, lk = _local(offs_q, WH, WW), _local(offs_k, WH, WW)
    add = _additive(plain, masked, 0, ND, NH, NW, rq, rk, k_ok, SD, SH, SW, False)
    for i in tl.range(WINDOWS, num_stages=STAGES):
        b = pid * WINDOWS + i
        w_ok = b < BW
        cq = _coords(b, offs_q, lq, ND, NH, NW, DD, DH, DW, WD, WH, WW, SD, SH, SW, GRID)
        ck = _coords(b, offs_k, lk, ND, NH, NW, DD, DH, DW, WD, WH, WW, SD, SH, SW, GRID)
        qv = q_ok & w_ok
        qm, km = qv[:, None], (k_ok & w_ok)[:, None]
        rows_q = _offsets(cq, sq0, sq1, sq2, sq3, I64)[:, None] + h * D + offs_d[None, :]
        rows_k = _offsets(ck, sq0, sq1, sq2, sq3, I64)[:, None] + h * D + offs_d[None, :]
        q = tl.load(QKV + rows_q, mask=qm, other=0.0)
        k = tl.load(QKV + C + rows_k, mask=km, other=0.0)
        v = tl.load(QKV + 2 * C + rows_k, mask=km, other=0.0)
        do = tl.load(
            DO + _offsets(cq, sdo0, sdo1, sdo2, sdo3, I64)[:, None] + h * D + offs_d[None, :],
            mask=qm,
            other=0.0,
        )
        o = tl.load(
            O + _offsets(cq, so0, so1, so2, so3, I64)[:, None] + h * D + offs_d[None, :], mask=qm, other=0.0
        )
        delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
        tl.store(DELTA + (b * H + h) * N + offs_q, delta, mask=qv)
        lse = tl.load(LSE + (b * H + h) * N + offs_q, mask=qv, other=0.0)
        if HAS_MASK:
            add = _additive(plain, masked, b, ND, NH, NW, rq, rk, k_ok, SD, SH, SW, True)
        p = tl.exp(tl.dot(q, tl.trans(k), input_precision=PREC) * scale + add - lse[:, None])
        dp = tl.dot(do, tl.trans(v), input_precision=PREC)
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(DT), k, input_precision=PREC) * scale
        tl.store(
            DQKV + _offsets(cq, sdq0, sdq1, sdq2, sdq3, I64)[:, None] + h * D + offs_d[None, :],
            dq.to(DT),
            mask=qm,
        )


@triton.jit
def _bwd_dkv_kernel(
    QKV, BIAS, LSE, DO, DQKV, DELTA, DBIAS,
    sq0, sq1, sq2, sq3, sdo0, sdo1, sdo2, sdo3, sdq0, sdq1, sdq2, sdq3, s_bias_h, s_bias_q, s_bias_k,
    BW, ND, NH, NW, DD, DH, DW, scale,
    C: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr, NP: tl.constexpr,
    WD: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    BLOCK: tl.constexpr, WINDOWS: tl.constexpr, HAS_MASK: tl.constexpr, GRID: tl.constexpr,
    PREC: tl.constexpr, STAGES: tl.constexpr, I64: tl.constexpr,
):  # fmt: skip
    """dK, dV for a block of key rows (all queries of the window); the bias gradient of the block,
    summed over the program's windows, with one atomic add."""
    pid, h, kb = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    offs_q = tl.arange(0, NP)
    offs_k = kb * BLOCK + tl.arange(0, BLOCK)
    offs_d = tl.arange(0, D)
    q_ok, k_ok = offs_q < N, offs_k < N
    DT = QKV.dtype.element_ty
    plain, masked = _bias_tables(BIAS, h, offs_q, offs_k, q_ok, k_ok, s_bias_h, s_bias_q, s_bias_k, DT)
    rq, rk = _regions(offs_q, WD, WH, WW, SD, SH, SW), _regions(offs_k, WD, WH, WW, SD, SH, SW)
    lq, lk = _local(offs_q, WH, WW), _local(offs_k, WH, WW)
    add = _additive(plain, masked, 0, ND, NH, NW, rq, rk, k_ok, SD, SH, SW, False)
    dbias = tl.zeros((NP, BLOCK), dtype=tl.float32)
    for i in tl.range(WINDOWS, num_stages=STAGES):
        b = pid * WINDOWS + i
        w_ok = b < BW
        cq = _coords(b, offs_q, lq, ND, NH, NW, DD, DH, DW, WD, WH, WW, SD, SH, SW, GRID)
        ck = _coords(b, offs_k, lk, ND, NH, NW, DD, DH, DW, WD, WH, WW, SD, SH, SW, GRID)
        qv = q_ok & w_ok
        qm, km = qv[:, None], (k_ok & w_ok)[:, None]
        rows_q = _offsets(cq, sq0, sq1, sq2, sq3, I64)[:, None] + h * D + offs_d[None, :]
        rows_k = _offsets(ck, sq0, sq1, sq2, sq3, I64)[:, None] + h * D + offs_d[None, :]
        q = tl.load(QKV + rows_q, mask=qm, other=0.0)
        k = tl.load(QKV + C + rows_k, mask=km, other=0.0)
        v = tl.load(QKV + 2 * C + rows_k, mask=km, other=0.0)
        do = tl.load(
            DO + _offsets(cq, sdo0, sdo1, sdo2, sdo3, I64)[:, None] + h * D + offs_d[None, :],
            mask=qm,
            other=0.0,
        )
        lse = tl.load(LSE + (b * H + h) * N + offs_q, mask=qv, other=0.0)
        delta = tl.load(DELTA + (b * H + h) * N + offs_q, mask=qv, other=0.0)
        if HAS_MASK:
            add = _additive(plain, masked, b, ND, NH, NW, rq, rk, k_ok, SD, SH, SW, True)
        p = tl.exp(tl.dot(q, tl.trans(k), input_precision=PREC) * scale + add - lse[:, None])
        p = tl.where(qm, p, 0.0)  # padded query rows, windows past the end
        dv = tl.dot(tl.trans(p.to(DT)), do, input_precision=PREC)
        dp = tl.dot(do, tl.trans(v), input_precision=PREC)
        ds = p * (dp - delta[:, None])
        dk = tl.dot(tl.trans(ds.to(DT)), q, input_precision=PREC) * scale
        dbias += ds
        rows_dk = DQKV + _offsets(ck, sdq0, sdq1, sdq2, sdq3, I64)[:, None] + h * D + offs_d[None, :]
        tl.store(rows_dk + C, dk.to(DT), mask=km)
        tl.store(rows_dk + 2 * C, dv.to(DT), mask=km)
    tl.atomic_add(
        DBIAS + h * N * N + offs_q[:, None] * N + offs_k[None, :],
        dbias,
        mask=q_ok[:, None] & k_ok[None, :],
        sem="relaxed",
    )


@triton.jit
def _fused_qblock(
    QKV, O, LSE, DO, DQKV, PLAIN, MASKED, DST, k, v, dk, dv, b, h, w_ok, qb, scale,
    sq0, sq1, sq2, sq3, so0, so1, so2, so3, sdo0, sdo1, sdo2, sdo3, sdq0, sdq1, sdq2, sdq3,
    ND, NH, NW, DD, DH, DW,
    C: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr, NP: tl.constexpr,
    WD: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    BQ: tl.constexpr, HAS_MASK: tl.constexpr, GRID: tl.constexpr, PREC: tl.constexpr, I64: tl.constexpr,
):  # fmt: skip
    """One query block of the fused backward: stores dQ, adds dS to the bias gradient, returns the
    dK (unscaled) and dV accumulators with the block's contributions."""
    DT = QKV.dtype.element_ty
    offs_q = qb * BQ + tl.arange(0, BQ)
    offs_k = tl.arange(0, NP)
    offs_d = tl.arange(0, D)
    q_ok, k_ok = offs_q < N, offs_k < N
    lq = _local(offs_q, WH, WW)
    cq = _coords(b, offs_q, lq, ND, NH, NW, DD, DH, DW, WD, WH, WW, SD, SH, SW, GRID)
    qv = q_ok & w_ok
    qm = qv[:, None]
    q = tl.load(
        QKV + _offsets(cq, sq0, sq1, sq2, sq3, I64)[:, None] + h * D + offs_d[None, :], mask=qm, other=0.0
    )
    do = tl.load(
        DO + _offsets(cq, sdo0, sdo1, sdo2, sdo3, I64)[:, None] + h * D + offs_d[None, :], mask=qm, other=0.0
    )
    o = tl.load(
        O + _offsets(cq, so0, so1, so2, so3, I64)[:, None] + h * D + offs_d[None, :], mask=qm, other=0.0
    )
    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), 1)
    lse = tl.load(LSE + (b * H + h) * N + offs_q, mask=qv, other=0.0)
    tab = h * NP * NP + offs_q[:, None] * NP + offs_k[None, :]
    plain = tl.load(PLAIN + tab)
    add = tl.where(k_ok[None, :], plain.to(tl.float32), float("-inf"))
    if HAS_MASK:
        wi = b % (ND * NH * NW)
        last_d = ((wi // (NH * NW)) == ND - 1) & (SD > 0)
        last_h = (((wi // NW) % NH) == NH - 1) & (SH > 0)
        last_w = ((wi % NW) == NW - 1) & (SW > 0)
        if last_d | last_h | last_w:
            rq_d, rq_h, rq_w = _regions(offs_q, WD, WH, WW, SD, SH, SW)
            rk_d, rk_h, rk_w = _regions(offs_k, WD, WH, WW, SD, SH, SW)
            other = (
                (last_d & (rq_d[:, None] != rk_d[None, :]))
                | (last_h & (rq_h[:, None] != rk_h[None, :]))
                | (last_w & (rq_w[:, None] != rk_w[None, :]))
            )
            masked = tl.load(MASKED + tab)
            add = tl.where(k_ok[None, :], tl.where(other, masked, plain).to(tl.float32), float("-inf"))
    p = tl.exp(tl.dot(q, tl.trans(k), input_precision=PREC) * scale + add - lse[:, None])
    p = tl.where(qm, p, 0.0)  # padded query rows, windows past the end
    dv = tl.dot(tl.trans(p.to(DT)), do, dv, input_precision=PREC)
    dp = tl.dot(do, tl.trans(v), input_precision=PREC)
    ds = p * (dp - delta[:, None])
    tl.atomic_add(DST + offs_q[:, None] * N + offs_k[None, :], ds, mask=qm & k_ok[None, :], sem="relaxed")
    dsb = ds.to(DT)
    dq = tl.dot(dsb, k, input_precision=PREC) * scale
    tl.store(
        DQKV + _offsets(cq, sdq0, sdq1, sdq2, sdq3, I64)[:, None] + h * D + offs_d[None, :],
        dq.to(DT),
        mask=qm,
    )
    dk = tl.dot(tl.trans(dsb), q, dk, input_precision=PREC)
    return dk, dv


@triton.jit
def _bwd_fused_kernel(
    QKV, PLAIN, MASKED, O, LSE, DO, DQKV, DBIAS,
    sq0, sq1, sq2, sq3, so0, so1, so2, so3, sdo0, sdo1, sdo2, sdo3, sdq0, sdq1, sdq2, sdq3,
    BW, ND, NH, NW, DD, DH, DW, scale,
    C: tl.constexpr, H: tl.constexpr, D: tl.constexpr, N: tl.constexpr, NP: tl.constexpr,
    WD: tl.constexpr, WH: tl.constexpr, WW: tl.constexpr, SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
    BLOCK: tl.constexpr, WINDOWS: tl.constexpr, HAS_MASK: tl.constexpr, GRID: tl.constexpr,
    PREC: tl.constexpr, STAGES: tl.constexpr, REPL: tl.constexpr, I64: tl.constexpr,
):  # fmt: skip
    """dQ, dK, dV of whole windows (all keys resident, query blocks of BLOCK rows), and the bias
    gradient: one atomic add of dS per window and query block, into copy ``pid % REPL`` of DBIAS
    (summed over the copies on the host)."""
    pid, h = tl.program_id(0), tl.program_id(1)
    offs_k = tl.arange(0, NP)
    offs_d = tl.arange(0, D)
    k_ok = offs_k < N
    DT = QKV.dtype.element_ty
    lk = _local(offs_k, WH, WW)
    dst = DBIAS + (pid % REPL) * H * N * N + h * N * N
    for i in tl.range(WINDOWS, num_stages=STAGES):
        b = pid * WINDOWS + i
        w_ok = b < BW
        ck = _coords(b, offs_k, lk, ND, NH, NW, DD, DH, DW, WD, WH, WW, SD, SH, SW, GRID)
        km = (k_ok & w_ok)[:, None]
        rows_k = _offsets(ck, sq0, sq1, sq2, sq3, I64)[:, None] + h * D + offs_d[None, :]
        k = tl.load(QKV + C + rows_k, mask=km, other=0.0)
        v = tl.load(QKV + 2 * C + rows_k, mask=km, other=0.0)
        dk = tl.zeros((NP, D), dtype=tl.float32)
        dv = tl.zeros((NP, D), dtype=tl.float32)
        for qb in tl.static_range(NP // BLOCK):
            dk, dv = _fused_qblock(
                QKV, O, LSE, DO, DQKV, PLAIN, MASKED, dst, k, v, dk, dv, b, h, w_ok, qb, scale,
                sq0, sq1, sq2, sq3, so0, so1, so2, so3, sdo0, sdo1, sdo2, sdo3, sdq0, sdq1, sdq2, sdq3,
                ND, NH, NW, DD, DH, DW, C, H, D, N, NP, WD, WH, WW, SD, SH, SW, BLOCK, HAS_MASK, GRID, PREC, I64,
            )  # fmt: skip
        rows_dk = DQKV + _offsets(ck, sdq0, sdq1, sdq2, sdq3, I64)[:, None] + h * D + offs_d[None, :]
        tl.store(rows_dk + C, (dk * scale).to(DT), mask=km)
        tl.store(rows_dk + 2 * C, dv.to(DT), mask=km)


# ------------------------------------------------------------------------------------------ host
# geometry ("geom", ints): window (3), shift (3), window grid (3), real clip size (3; grid layout)


def _strides4(t: torch.Tensor) -> list[int]:
    """(batch, d, h, w) strides of a [B, D, H, W, ·] tensor, (window, token, 0, 0) of [BW, N, ·]."""
    return [*t.stride()[:4]] if t.dim() == 5 else [t.stride(0), t.stride(1), 0, 0]


def _meta(qkv: torch.Tensor, heads: int, geom: list[int], kernel: str) -> tuple[dict, list[int], dict, tuple]:
    """(constexpr arguments, runtime grid sizes, launch options, launch grid) of ``kernel``."""
    c = qkv.shape[-1] // 3
    window, shift, grid_dims, size = geom[0:3], geom[3:6], geom[6:9], geom[9:12]
    n = math.prod(window)
    bw = (qkv.shape[0] * math.prod(grid_dims)) if qkv.dim() == 5 else qkv.shape[0]
    shifted = any(shift)
    cfg = _config(kernel, shifted, n)
    meta = {
        "C": c,
        "H": heads,
        "D": c // heads,
        "N": n,
        "NP": max(16, triton.next_power_of_2(n)),
        **dict(zip(("WD", "WH", "WW", "SD", "SH", "SW"), (*window, *shift), strict=True)),
        "BLOCK": cfg["BLOCK"],
        "WINDOWS": cfg["WINDOWS"],
        "HAS_MASK": shifted,
        "GRID": qkv.dim() == 5,
        "PREC": "ieee" if qkv.dtype == torch.float32 else "tf32",  # FP32: IEEE products (use_ieee_fp32)
        "STAGES": cfg["stages"],
        "I64": qkv.numel() >= 2**31,  # 64-bit addresses only where int32 would overflow (_offsets)
    }
    launch_grid = (triton.cdiv(bw, cfg["WINDOWS"]), heads, triton.cdiv(n, cfg["BLOCK"]))
    return meta, [bw, *grid_dims, *size], {"num_warps": cfg["warps"]}, launch_grid


def _config(kernel: str, shifted: bool, n: int) -> dict | None:
    """Launch configuration of ``kernel``: the window size's own entry if there is one."""
    key = (kernel, shifted, max(16, triton.next_power_of_2(n)))
    return CONFIG.get(key, CONFIG.get(key[:2]))


def _out_shape(qkv: torch.Tensor) -> tuple[int, ...]:
    return (*qkv.shape[:-1], qkv.shape[-1] // 3)


def _bw(qkv: torch.Tensor, geom: list[int]) -> int:
    return qkv.shape[0] * math.prod(geom[6:9]) if qkv.dim() == 5 else qkv.shape[0]


# the op names are part of Inductor's / AOTAutograd's cache keys, the kernels behind them are not:
# a changed kernel needs a new name, or warm caches replay the old one
@torch.library.triton_op("wangp_obssplat::rvrt_window_attn_v4", mutates_args=())
def _window_attn_fwd(
    qkv: torch.Tensor, bias: torch.Tensor, qkv_bias: torch.Tensor | None, geom: list[int], heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    meta, dims, launch, grid = _meta(qkv, heads, geom, "fwd")
    out = torch.empty(_out_shape(qkv), device=qkv.device, dtype=qkv.dtype)
    lse = torch.empty(dims[0], heads, meta["N"], device=qkv.device, dtype=torch.float32)
    torch.library.wrap_triton(_fwd_kernel)[grid](
        qkv, qkv_bias if qkv_bias is not None else qkv, bias, out, lse,
        *_strides4(qkv), *_strides4(out), *bias.stride(),
        *dims, meta["D"] ** -0.5, **meta, HAS_PAD=qkv_bias is not None, **launch,
    )  # fmt: skip
    return out, lse


@torch.library.triton_op("wangp_obssplat::rvrt_window_attn_v4_backward", mutates_args=())
def _window_attn_bwd(
    grad_out: torch.Tensor,
    qkv: torch.Tensor,
    bias: torch.Tensor,
    geom: list[int],
    out: torch.Tensor,
    lse: torch.Tensor,
    heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = math.prod(geom[0:3])
    dqkv = torch.empty(qkv.shape, device=qkv.device, dtype=qkv.dtype)
    strides = (*_strides4(qkv), *_strides4(out), *_strides4(grad_out), *_strides4(dqkv))
    fused = _config("fused", any(geom[3:6]), n)
    if fused is not None and max(16, triton.next_power_of_2(n)) >= fused["BLOCK"]:
        meta, dims, launch, _ = _meta(qkv, heads, geom, "fused")
        np_ = meta["NP"]
        plain = torch.zeros(heads, np_, np_, device=qkv.device, dtype=qkv.dtype)
        masked = torch.zeros_like(plain)
        plain[:, :n, :n] = bias  # rounded to the inputs' dtype, as _bias_tables
        masked[:, :n, :n] = bias.float() + MASK_VALUE.value
        grid = (triton.cdiv(dims[0], fused["WINDOWS"]), heads)
        repl = fused.get("REPL", 1)
        parts = torch.zeros(repl, heads, n, n, device=qkv.device, dtype=torch.float32)
        torch.library.wrap_triton(_bwd_fused_kernel)[grid](
            qkv, plain, masked, out, lse, grad_out, dqkv, parts,
            *strides, *dims, meta["D"] ** -0.5, **meta, REPL=repl, **launch,
        )  # fmt: skip
        dbias = parts[0] if repl == 1 else parts.sum(0)
        return dqkv, dbias.to(bias.dtype)
    dbias = torch.zeros(heads, n, n, device=qkv.device, dtype=torch.float32)
    delta = torch.empty_like(lse)
    meta, dims, launch, grid = _meta(qkv, heads, geom, "dq")
    scale = meta["D"] ** -0.5
    torch.library.wrap_triton(_bwd_dq_kernel)[grid](
        qkv, bias, out, lse, grad_out, dqkv, delta,
        *strides, *bias.stride(), *dims, scale, **meta, **launch,
    )  # fmt: skip
    meta, dims, launch, grid = _meta(qkv, heads, geom, "dkv")
    torch.library.wrap_triton(_bwd_dkv_kernel)[grid](
        qkv, bias, lse, grad_out, dqkv, delta, dbias,
        *_strides4(qkv), *_strides4(grad_out), *_strides4(dqkv), *bias.stride(),
        *dims, scale, **meta, **launch,
    )  # fmt: skip
    return dqkv, dbias.to(bias.dtype)


def _setup_context(ctx, inputs, output):
    qkv, bias, qkv_bias, geom, heads = inputs
    if qkv_bias is not None:
        raise NotImplementedError("window attention backward with padding tokens (use the SDPA path)")
    out, lse = output
    ctx.geom, ctx.heads = geom, heads
    ctx.save_for_backward(qkv, bias, out, lse)
    ctx.mark_non_differentiable(lse)


def _backward(ctx, grad_out, _grad_lse):
    qkv, bias, out, lse = ctx.saved_tensors
    dqkv, dbias = _window_attn_bwd(grad_out.contiguous(), qkv, bias, ctx.geom, out, lse, ctx.heads)
    return dqkv, dbias, None, None, None


_window_attn_fwd.register_autograd(_backward, setup_context=_setup_context)


def _check(c3: int, heads: int, n: int) -> None:
    if c3 % 3 or (c3 // 3) % heads or not supported(n, c3 // 3 // heads):
        raise ValueError(f"window attention: N = {n}, C = {c3 // 3}, {heads} heads not supported")


def window_attention(qkv: torch.Tensor, bias: torch.Tensor, heads: int, regions=None) -> torch.Tensor:
    """Partitioned windows: ``qkv [BW, N, 3C]`` (q, k, v each ``[heads, C / heads]`` along the last
    dim, as RVRT's ``qkv`` linear writes them), ``bias [heads, N, N]`` (any strides; FP32),
    ``regions`` the ``layers.ShiftRegions`` of shifted windows (window b is window ``b % nW`` of the
    grid) or None → ``[BW, N, C]`` in qkv's dtype. CUDA only."""
    _, n, c3 = qkv.shape
    _check(c3, heads, n)
    if regions is not None:
        if math.prod(regions.window) != n:
            raise ValueError(f"shift regions of window {regions.window} do not match N = {n}")
        geom = [*regions.window, *regions.shift, *regions.grid, 0, 0, 0]
    else:
        geom = [1, 1, n, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()
    return _window_attn_fwd(qkv, bias, None, geom, heads)[0]


def window_attention_grid(
    qkv: torch.Tensor,
    bias: torch.Tensor,
    heads: int,
    window: tuple[int, int, int],
    shift: tuple[int, int, int],
    qkv_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpartitioned clip: ``qkv [B, D, H, W, 3C]`` (the qkv linear of the normed clip) →
    ``[B, D, H, W, C]``: ``STL``'s pad → roll(−shift) → window partition → attention → reverse →
    roll(shift) → crop, without the copies. ``window`` and ``shift`` as ``window_size_for`` returns
    them. Sizes that are not multiples of the window need ``qkv_bias`` (the padding tokens' q, k, v)
    and support no backward."""
    d, h, w, c3 = qkv.shape[1:]
    n = math.prod(window)
    _check(c3, heads, n)
    padded = [math.ceil(s / win) * win for s, win in zip((d, h, w), window, strict=True)]
    needs_pad = padded != [d, h, w]
    if needs_pad and qkv_bias is None:
        raise ValueError(f"clip {(d, h, w)} is not a multiple of the window {window}: pass qkv_bias")
    grid_dims = [p // win for p, win in zip(padded, window, strict=True)]
    geom = [*window, *shift, *grid_dims, d, h, w]
    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()
    pad_bias = qkv_bias.detach() if needs_pad else None
    return _window_attn_fwd(qkv, bias, pad_bias, geom, heads)[0]
