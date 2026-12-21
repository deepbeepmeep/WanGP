# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Warp-local softmax for projected RVRT windows on Ada and sm_120.

Backend of rvrt_project_attention and rvrt_window_stack. One four-warp CTA
handles one head, including the projection from the unpartitioned grid. Both
matrix products in attention use the same distribution as QKV: each warp owns
complete query rows, including all keys in both frames of a temporal window.
"""

from __future__ import annotations

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DotOperandLayout,
    NVMMADistributedLayout,
    SliceLayout,
)
from triton.experimental.gluon.language.nvidia.ampere import mma_v2


@gluon.jit
def _rows(
    win,
    token,
    T: gl.constexpr,
    H: gl.constexpr,
    W: gl.constexpr,
    WD: gl.constexpr,
    SH: gl.constexpr,
    SW: gl.constexpr,
    SMALL: gl.constexpr,
):
    nw: gl.constexpr = triton.cdiv(W, 8)
    nh: gl.constexpr = triton.cdiv(H, 8)
    nd: gl.constexpr = triton.cdiv(T, WD)
    wx = win % nw
    wy = win // nw % nh
    # Shifts are less than a window, so each coordinate can wrap only once.
    x = wx * 8 + SW + token % 8
    y = wy * 8 + SH + token // 8 % 8
    if SW:
        x = gl.where(x >= nw * 8, x - nw * 8, x)
    if SH:
        y = gl.where(y >= nh * 8, y - nh * 8, y)
    valid = (x < W) & (y < H)
    group = win // (nw * nh)
    if T % WD:
        t = group % nd * WD + token // 64
        frame = group // nd * T + t
        valid = valid & (t < T)
    else:
        frame = group * WD + token // 64
    if not SMALL:
        frame = frame.to(gl.int64)
    row = (frame * H + y) * W + x
    cls = ((wy == nh - 1) & (SH > 0)).to(gl.int32) * (1 + (SW > 0)) + ((wx == nw - 1) & (SW > 0)).to(gl.int32)
    return row, valid, cls


@gluon.jit
def projected_attention(
    X,
    WEIGHT,
    BIAS,
    ADD,
    OUT,
    T: gl.constexpr,
    H: gl.constexpr,
    W: gl.constexpr,
    WD: gl.constexpr,
    SH: gl.constexpr,
    SW: gl.constexpr,
    SMALL: gl.constexpr,
    ADA: gl.constexpr = False,
):
    win = gl.program_id(0) // 4
    if ADA and not SH:
        # Leave the first rows hot for the forward traversal of the inner tail.
        win = gl.num_programs(0) // 4 - 1 - win
    head = gl.program_id(0) % 4
    N: gl.constexpr = WD * 64
    # Vector loads of 64 input channels per strip, 32 for the head output.
    L: gl.constexpr = BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    LO: gl.constexpr = BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    ML: gl.constexpr = NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    tokens = gl.arange(0, N, layout=gl.constexpr(SliceLayout(1, L)))
    rows, valid, cls = _rows(win, tokens, T, H, W, WD, SH, SW, SMALL)
    ck = head * 96 + gl.arange(0, 64, layout=gl.constexpr(SliceLayout(1, L)))
    cv = head * 96 + 64 + gl.arange(0, 32, layout=gl.constexpr(SliceLayout(1, L)))
    pb = head * 96 + gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, ML)))
    vb = head * 96 + 64 + gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, ML)))
    # A padded token contributes its projection biases, not a masked score.
    pair = gl.full((N, 64), 0.0, gl.float32, layout=gl.constexpr(ML)) + gl.load(BIAS + pb)[None, :].to(
        gl.float32
    )
    v = gl.full((N, 32), 0.0, gl.float32, layout=gl.constexpr(ML)) + gl.load(BIAS + vb)[None, :].to(
        gl.float32
    )
    for i in gl.static_range(2):
        c = i * 64 + gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, L)))
        # All four heads read a row together. Favor keeping the projected
        # outputs rather than retired input rows in Ada's L2.
        a = gl.load(
            X + rows[:, None] * 128 + c[None, :],
            valid[:, None],
            0.0,
            eviction_policy=gl.constexpr("evict_first" if ADA else ""),
        )
        wqk = gl.load(WEIGHT + ck[:, None] * 128 + c[None, :])
        wv = gl.load(WEIGHT + cv[:, None] * 128 + c[None, :])
        aa = gl.convert_layout(a, LA)
        pair = mma_v2(aa, gl.convert_layout(gl.permute(wqk, (1, 0)), LB), pair, input_precision="ieee")
        v = mma_v2(aa, gl.convert_layout(gl.permute(wv, (1, 0)), LB), v, input_precision="ieee")
    q, k = gl.split(gl.reshape(pair.to(gl.bfloat16), (N, 32, 2)))
    v = v.to(gl.bfloat16)
    kk = gl.convert_layout(gl.permute(k, (1, 0)), LB)
    # Reuse both frames' K/V while retiring one frame of queries at a time on Ada.
    M: gl.constexpr = 64 if ADA else N
    if M < N:
        queries = gl.split(gl.permute(gl.reshape(q, (2, 64, 32)), (1, 2, 0)))
    for j in gl.static_range(N // M):
        query = queries[j] if M < N else q
        idx = j * M + gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, LO)))
        keys = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, LO)))
        additive = gl.load(ADD + ((cls * 4 + head) * N + idx[:, None]) * N + keys[None, :])
        s = gl.full((M, N), 0.0, gl.float32, layout=gl.constexpr(ML))
        dot = mma_v2(gl.convert_layout(query, LA), kk, s, input_precision="ieee")
        score = dot * (32**-0.5) + gl.convert_layout(additive, ML).to(gl.float32)
        prob = gl.exp(score - gl.max(score, 1)[:, None])
        denom = gl.sum(prob, 1)
        # Only the value-product operand rounds to BF16. Normalize in FP32.
        vv = gl.convert_layout(v, LB)
        out = gl.full((M, 32), 0.0, gl.float32, layout=gl.constexpr(ML))
        out = (
            mma_v2(gl.convert_layout(prob.to(gl.bfloat16), LA), vv, out, input_precision="ieee")
            / denom[:, None]
        )
        dst, mask, _ = _rows(win, idx, T, H, W, WD, SH, SW, SMALL)
        ch = head * 32 + gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, LO)))
        gl.store(
            OUT + dst[:, None] * 128 + ch[None, :], gl.convert_layout(out.to(gl.bfloat16), LO), mask[:, None]
        )
