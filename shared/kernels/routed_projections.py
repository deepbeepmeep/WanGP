# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Corrected expert projections with two independently scaled banks and a single final cast."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .bf16_bits import bits_view, convert, reads_bits


@triton.jit
def add_banks(a, b):
    # Keep both FP32 products rounded separately. libdevice.mul_rn flushes subnormals on CUDA.
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def ordered_rows(Live, expert, row, N: tl.constexpr):
    # Gate and up share their dead neurons. Logical row order is restored at the store, including the zero rows.
    half = N // 2
    code = tl.load(Live + expert * half + row % half).to(tl.int32)
    return (code & 32767) + (row // half) * half, tl.max(code, 0) < 0


@triton.jit
def source_rows(Index, Offsets, expert, slot, logical, N: tl.constexpr):
    if Offsets is not None:
        # A pruned file stores consecutive live gates followed by their corresponding up rows.
        # The last partially occupied tile still needs the shared zero row for its empty lanes.
        start = tl.load(Offsets + expert)
        width = (tl.load(Offsets + expert + 1) - start) // 2
        rank = slot % (N // 2)
        return tl.where(rank < width, start + (slot // (N // 2)) * width + rank, 0)
    else:
        return tl.load(Index + logical) if Index is not None else logical


@triton.jit
def _quarter(data, scale, Levels, SHIFT: tl.constexpr):
    a = tl.load(Levels + ((data >> SHIFT) & 15)) * scale
    return tl.maximum(-127., tl.minimum(127., libdevice.rint(a))).to(tl.int32) & 255


@triton.jit
def _int8_partial(x, scale, W, S, Factor, Levels, src, logical, byte, K: tl.constexpr):
    data = tl.load(W + src[:, None] * (K // 4) + byte[None, :], byte[None, :] < K // 4, 0).to(tl.int32)
    raw = tl.load(S + src[:, None] * (K // 16) + byte[None, :] // 4, byte[None, :] < K // 4, 0).to(tl.int32)
    s = (raw << 7).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.
    pack = (_quarter(data, s, Levels, 0) | (_quarter(data, s, Levels, 4) << 8)
            | (_quarter(data, s, Levels, 8) << 16) | (_quarter(data, s, Levels, 12) << 24))
    products = tl.inline_asm_elementwise("dp4a.s32.s32 $0, $1, $2, 0;", constraints="=r,r,r", args=[pack, x[None, :]],
                                         dtype=tl.int32, is_pure=True, pack=1)
    return tl.sum(products, 1).to(tl.float32) * (tl.load(Factor + logical) * scale)


@triton.jit
def _dp4a(X, Scale, Ids, W, S, F, Extra, Gains, Factors, Levels, Index, Live, Offsets, Y,
          N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr, Q: tl.constexpr, SKIP: tl.constexpr):
    token = tl.program_id(1)
    expert = tl.load(Ids + token).to(tl.int32)
    slot = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row = slot
    if Live is not None:
        row, skip = ordered_rows(Live, expert, row, N)
        if SKIP and skip:
            tl.store(Y + token * N + row, 0.)
            return
    byte = tl.arange(0, Q)
    x = tl.load(X + token * (K // 4) + byte, byte < K // 4, 0)
    scale = tl.load(Scale + token)
    logical = expert * N + row
    src = source_rows(Index, Offsets, expert, slot, logical, N)
    a = _int8_partial(x, scale, W, S, F, Levels, src, logical, byte, K)
    b = _int8_partial(x, scale, Extra, Gains, Factors, Levels, src, logical, byte, K)
    tl.store(Y + token * N + row, convert(add_banks(a, b), Y))


@triton.jit(do_not_specialize=["R"])
def _route(Ids, Order, R, BLOCK: tl.constexpr):
    # Give each expert whole 16-row tiles. Rounding up its own count needs at most 15 padding slots.
    # No CPU read of the counts, sorting, or dependence on the order in which the experts run.
    expert = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    ids = tl.load(Ids + i, i < R, -1).to(tl.int32)
    first = tl.sum(((ids < expert) & (i < R)).to(tl.int32), 0)
    slot = tl.cumsum((ids == expert).to(tl.int32), 0) - 1
    offset = ((first + 15 * expert) // 16) * 16
    tl.store(Order + offset + slot, i, ids == expert)


@triton.jit
def _unpack(W, S, Levels, src, byte, K: tl.constexpr, BK: tl.constexpr):
    bits = tl.load(W + src[:, None] * (K // 2) + byte[None, :])
    raw = tl.load(S + src[:, None] * (K // 16) + byte[None, :] // 8).to(tl.int32)
    scale = (raw << 7).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.
    lo = tl.load(Levels + (bits & 15).to(tl.int32)) * scale
    hi = tl.load(Levels + (bits >> 4).to(tl.int32)) * scale
    val = tl.reshape(tl.join(lo, hi), (src.shape[0], BK))
    return tl.maximum(-127., tl.minimum(127., libdevice.rint(val))).to(tl.int8)


@triton.jit
def _grouped(X, Scale, Ids, Order, W, S, F, Extra, Gains, Factors, Levels, Index, Live, Offsets, Y,
             N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SKIP: tl.constexpr):
    tile = tl.program_id(1) * 16
    first = tl.load(Order + tile)
    if first < 0:
        return
    expert = tl.load(Ids + first).to(tl.int32)
    rows = tl.load(Order + tile + tl.arange(0, 16))
    slot = tl.program_id(0) * BN + tl.arange(0, BN)
    col = slot
    if Live is not None:
        col, skip = ordered_rows(Live, expert, col, N)
        if SKIP and skip:
            tl.store(Y + rows[:, None] * N + col[None, :], 0., rows[:, None] >= 0)
            return
    logical = expert * N + col
    src = source_rows(Index, Offsets, expert, slot, logical, N)
    a = tl.zeros((16, BN), tl.int32)
    b = tl.zeros((16, BN), tl.int32)
    for k in range(0, K, BK):
        byte = k // 2 + tl.arange(0, BK // 2)
        x = tl.load(X + rows[:, None] * K + k + tl.arange(0, BK)[None, :], rows[:, None] >= 0, 0)
        w = _unpack(W, S, Levels, src, byte, K, BK)
        extra = _unpack(Extra, Gains, Levels, src, byte, K, BK)
        a = tl.dot(x, tl.trans(w), a, out_dtype=tl.int32)
        b = tl.dot(x, tl.trans(extra), b, out_dtype=tl.int32)
    scale = tl.load(Scale + rows, rows >= 0, 0.)
    fa = tl.load(F + logical)[None, :] * scale[:, None]
    fb = tl.load(Factors + logical)[None, :] * scale[:, None]
    # The two scaled products round independently to FP32 before their sum rounds to the output dtype.
    result = add_banks(a.to(tl.float32) * fa, b.to(tl.float32) * fb)
    tl.store(Y + rows[:, None] * N + col[None, :], result, rows[:, None] >= 0)


def int8_project(ids, x, scale, packed, scales, factor, extra, gains, factors, levels, index, out, live=None, offsets=None, skip=True):
    experts, n = factor.shape
    k = x.shape[1]
    # Per expert, a single decode row is too small to fill a matrix tile. At intermediate counts
    # use one DP4A instruction per four integer pairs. The largest sum fits easily in a signed INT32.
    # SM75 has DP4A but no native BF16 stores. Keep the integer dot product and
    # round just once to BF16 bits, without materializing either expert bank.
    bits = reads_bits(x.device)
    if len(ids) < 448 or bits:
        rows, warps = (16, 2) if k == 256 else (4, 4)
        _dp4a[(n // rows, len(ids))](x.view(torch.int32), scale, ids, packed.view(torch.uint16), scales.view(torch.uint8), factor,
                                    extra.view(torch.uint16), gains.view(torch.uint8), factors, levels, index, live, offsets, bits_view(out, bits), n, k, rows,
                                    triton.next_power_of_2(k // 4), skip, num_warps=warps)
        return out
    tiles = triton.cdiv(len(ids) + 15 * experts, 16)
    order = torch.full((tiles * 16,), -1, device=x.device, dtype=torch.int32)
    _route[(experts,)](ids, order, len(ids), max(1024, triton.next_power_of_2(len(ids))))
    bn, bk = (32, 64) if k == 256 else (16, 128)
    _grouped[(n // bn, tiles)](x, scale, ids, order, packed, scales.view(torch.uint8), factor, extra, gains.view(torch.uint8),
                              factors, levels, index, live, offsets, out, n, k, bn, bk, skip, num_warps=1, num_stages=2)
    return out
