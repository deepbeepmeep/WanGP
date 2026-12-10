# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""H.264 stream reader of codec pruning, written from Rec. ITU-T H.264 (V16, 06/2026).

It reads what the encoder decided, not the picture: per macroblock its type (skipped or not), its motion vectors and its
luma residual (transform coefficients scaled and inverse transformed, clause 8.5). Nothing is predicted, motion
compensated or deblocked, so a frame costs a fraction of a decode and frames are read independently of each other.

Scope: the streams x264 writes for codec pruning. Progressive frames, 4:4:4 with the three planes in one slice, 8 bits,
I and P slices, CAVLC and CABAC, 4x4 and 8x8 transforms, flat scaling lists. Anything else is refused by name.

The functions compile with numba when it is installed (no interpreter lock while they run); without it the same code runs
in Python, far slower."""
import numpy as np

from . import h264_tables as T

try:
    from numba import njit as _njit

    def jit(function):
        return _njit(cache=True, nogil=True)(function)
    COMPILED = True
except ImportError:  # the Python path
    def jit(function):
        return function
    COMPILED = False

K_SKIP, K_INTER, K_NXN, K_I16, K_PCM = 1, 2, 3, 4, 5  # macroblock kinds
M_SLICE, M_KIND, M_CBP, M_T8, M_QP, M_DC, M_TYPE = 0, 1, 2, 3, 4, 5, 6  # columns of the per-macroblock state
P_MBW, P_MBH, P_FRAME_NUM_BITS, P_POC_TYPE, P_POC_BITS, P_POC_ZERO, P_CABAC, P_POC_BOTTOM, P_REFS, P_WEIGHTED, P_QP, P_DEBLOCK, P_REDUNDANT, P_T8, P_PPS = range(15)

ERRORS = {-1: "empty slice", -2: "slice type other than I or P", -3: "slice of another picture parameter set", -4: "corrupt slice header", -5: "more macroblocks than the picture holds",
          -6: "corrupt coefficient token", -7: "corrupt level", -8: "corrupt total_zeros or run_before", -9: "corrupt macroblock type", -10: "corrupt coded block pattern",
          -11: "corrupt sub-macroblock type", -12: "corrupt Exp-Golomb code", -13: "slice data that does not end at its stop bit"}


def _vlc(codes, bits, rows=None):
    """Lookup of prefix codes by the next `bits` bits: (length << 8) | payload, 0 where no codeword starts. Signed like every
    table the compiled code computes with: numba turns int64 with uint64 into float64."""
    lut = np.zeros(1 << bits, np.int32)
    for length, code, payload in codes:
        lut[code << (bits - length):(code + 1) << (bits - length)] = (length << 8) | payload
    return lut


TOKENS = np.stack([_vlc([(length, bits, (ones << 5) | total) for length, bits, ones, total in column], 16) for column in T.COEFF_TOKEN])
ZEROS = np.stack([_vlc([(code[0], code[1], value) for value, code in enumerate(column) if code], 9) for column in T.TOTAL_ZEROS])
RUNS = np.stack([_vlc([(code[0], code[1], value) for value, code in enumerate(column) if code], 11) for column in T.RUN_BEFORE])
CBP = np.array([T.CBP_INTRA, T.CBP_INTER], np.int32)
INIT = np.array(T.CABAC_INIT, np.int32)
RANGE_LPS, TRANS_LPS, TRANS_MPS = np.array(T.RANGE_LPS, np.int32), np.array(T.TRANS_LPS, np.int32), np.array(T.TRANS_MPS, np.int32)
SIG8, LAST8 = np.array(T.SIG_8X8 + [0], np.int32), np.array(T.LAST_8X8 + [0], np.int32)
ZZ4 = np.array([0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15], np.int32)  # 4 * row + column per zig-zag index (Table 8-13)
ZZ8 = np.array(T.ZIGZAG_8X8, np.int32)
RENORM = np.array([6, 5, 4, 4, 3, 3, 3, 3] + [2] * 8 + [1] * 16, np.int32)  # doublings that bring a range back to 256, by range >> 3
LZ8 = np.array([8] + [7 - int(np.log2(v)) for v in range(1, 256)], np.int32)  # leading zeros of a byte
_V4 = [[10, 16, 13], [11, 18, 14], [13, 20, 16], [14, 23, 18], [16, 25, 20], [18, 29, 23]]  # (8-315)
_V8 = [[20, 18, 32, 19, 25, 24], [22, 19, 35, 21, 28, 26], [26, 23, 42, 24, 33, 31], [28, 25, 45, 26, 35, 33], [32, 28, 51, 30, 40, 38], [36, 32, 58, 34, 46, 43]]  # (8-317)


def _norm8(i, j):
    if i % 4 == 0 and j % 4 == 0:
        return 0
    if i % 2 == 1 and j % 2 == 1:
        return 1
    if i % 4 == 2 and j % 4 == 2:
        return 2
    if (i % 4 == 0 and j % 2 == 1) or (i % 2 == 1 and j % 4 == 0):
        return 3
    if (i % 4 == 0 and j % 4 == 2) or (i % 4 == 2 and j % 4 == 0):
        return 4
    return 5


# LevelScale with flat scaling lists (weightScale 16), raster order
SCALE4 = np.array([[16 * _V4[m][0 if i % 2 == 0 and j % 2 == 0 else 1 if i % 2 == 1 and j % 2 == 1 else 2] for i in range(4) for j in range(4)] for m in range(6)], np.int32)
SCALE8 = np.array([[16 * _V8[m][_norm8(i, j)] for i in range(8) for j in range(8)] for m in range(6)], np.int32)
# ctxIdxOffset + ctxIdxBlockCatOffset per ctxBlockCat (Tables 9-34 and 9-40); categories 3 and 4 (4:2:0 / 4:2:2 chroma) unused
CBF_CTX = np.array([85, 89, 93, 0, 0, 1012, 460, 464, 468, 1016, 472, 476, 480, 1020], np.int32)
SIG_CTX = np.array([105, 120, 134, 0, 0, 402, 484, 499, 513, 660, 528, 543, 557, 718], np.int32)
LAST_CTX = np.array([166, 181, 195, 0, 0, 417, 572, 587, 601, 690, 616, 631, 645, 748], np.int32)
ABS_CTX = np.array([227, 237, 247, 0, 0, 426, 952, 962, 972, 708, 982, 992, 1002, 766], np.int32)
ZSCAN = np.array([[(x & 1) | ((y & 1) << 1) | ((x & 2) << 1) | ((y & 2) << 2) for x in range(4)] for y in range(4)], np.int32)  # decoding order of the 4x4 blocks, [y][x]
BLOCK_X = np.array([0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3], np.int32)  # position of luma4x4BlkIdx
BLOCK_Y = np.array([0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3], np.int32)


# ---------------------------------------------------------------------------------------------------------------- bits
@jit
def _peek(buf, pos, n):
    i = pos >> 3
    v = (np.int64(buf[i]) << 24) | (np.int64(buf[i + 1]) << 16) | (np.int64(buf[i + 2]) << 8) | np.int64(buf[i + 3])
    return (v >> (32 - (pos & 7) - n)) & ((1 << n) - 1)


@jit
def _u(buf, st, n):
    v = _peek(buf, st[0], n)
    st[0] += n
    return v


@jit
def _ue(buf, st):
    pos = st[0]
    v = _peek(buf, pos, 25)
    if v >= 4096:  # at most 12 leading zeros
        zeros = 0
        while (v >> (24 - zeros)) & 1 == 0:
            zeros += 1
        st[0] = pos + 2 * zeros + 1
        return (v >> (24 - 2 * zeros)) - 1
    zeros = 0
    while _peek(buf, pos, 1) == 0 and zeros < 32:
        zeros += 1
        pos += 1
    if zeros >= 32:
        st[0] = pos
        return -1
    pos += 1
    value = 0
    for _ in range(zeros):
        value = (value << 1) | _peek(buf, pos, 1)
        pos += 1
    st[0] = pos
    return (1 << zeros) - 1 + value


@jit
def _se(buf, st):
    k = _ue(buf, st)
    return (k + 1) >> 1 if k & 1 else -(k >> 1)


# ---------------------------------------------------------------------------------------------- residual to luma samples
@jit
def _add4(d, plane, x, y):
    """Inverse 4x4 transform of scaled coefficients d (raster) (8.5.12.2); returns the sum of |residual| with the residual
    limited to what an 8-bit sample around 128 holds (-128..127), and writes the residual, not limited, into `plane` when it has one."""
    total = 0
    if d[1] == 0 and d[2] == 0 and d[3] == 0 and d[4] == 0 and d[5] == 0 and d[6] == 0 and d[7] == 0 and d[8] == 0 and d[9] == 0 and d[10] == 0 and d[11] == 0 and d[12] == 0 and d[13] == 0 and d[14] == 0 and d[15] == 0:
        r = (d[0] + 32) >> 6
        if plane.shape[0]:
            for i in range(4):
                for j in range(4):
                    plane[y + i, x + j] = r
        r = -128 if r < -128 else 127 if r > 127 else r
        return 16 * (r if r >= 0 else -r)
    for i in range(0, 16, 4):
        e0, e1 = d[i] + d[i + 2], d[i] - d[i + 2]
        e2, e3 = (d[i + 1] >> 1) - d[i + 3], d[i + 1] + (d[i + 3] >> 1)
        d[i], d[i + 1], d[i + 2], d[i + 3] = e0 + e3, e1 + e2, e1 - e2, e0 - e3
    for j in range(4):
        g0, g1 = d[j] + d[8 + j], d[j] - d[8 + j]
        g2, g3 = (d[4 + j] >> 1) - d[12 + j], d[4 + j] + (d[12 + j] >> 1)
        d[j], d[4 + j], d[8 + j], d[12 + j] = g0 + g3, g1 + g2, g1 - g2, g0 - g3
    for i in range(16):
        r = (d[i] + 32) >> 6
        if plane.shape[0]:
            plane[y + (i >> 2), x + (i & 3)] = r
        r = -128 if r < -128 else 127 if r > 127 else r
        total += r if r >= 0 else -r
    return total


@jit
def _row8(d, o, s):
    """One-dimensional inverse 8x8 transform (8.5.13.2) of the eight values at o, o + s, ..."""
    a0, a4 = d[o] + d[o + 4 * s], d[o] - d[o + 4 * s]
    a2, a6 = (d[o + 2 * s] >> 1) - d[o + 6 * s], d[o + 2 * s] + (d[o + 6 * s] >> 1)
    a1 = -d[o + 3 * s] + d[o + 5 * s] - d[o + 7 * s] - (d[o + 7 * s] >> 1)
    a3 = d[o + s] + d[o + 7 * s] - d[o + 3 * s] - (d[o + 3 * s] >> 1)
    a5 = -d[o + s] + d[o + 7 * s] + d[o + 5 * s] + (d[o + 5 * s] >> 1)
    a7 = d[o + 3 * s] + d[o + 5 * s] + d[o + s] + (d[o + s] >> 1)
    b0, b2, b4, b6 = a0 + a6, a4 + a2, a4 - a2, a0 - a6
    b1, b7 = a1 + (a7 >> 2), -(a1 >> 2) + a7
    b3, b5 = a3 + (a5 >> 2), (a3 >> 2) - a5
    d[o], d[o + s], d[o + 2 * s], d[o + 3 * s] = b0 + b7, b2 + b5, b4 + b3, b6 + b1
    d[o + 4 * s], d[o + 5 * s], d[o + 6 * s], d[o + 7 * s] = b6 - b1, b4 - b3, b2 - b5, b0 - b7


@jit
def _add8(d, plane, x, y):
    total = 0
    for i in range(8):
        _row8(d, 8 * i, 1)
    for j in range(8):
        _row8(d, j, 8)
    for i in range(64):
        r = (d[i] + 32) >> 6
        if plane.shape[0]:
            plane[y + (i >> 3), x + (i & 7)] = r
        r = -128 if r < -128 else 127 if r > 127 else r
        total += r if r >= 0 else -r
    return total


@jit
def _luma_dc(coef, qp, dc, c):
    """Intra_16x16 DC levels (zig-zag) to the DC coefficient of every 4x4 block, dc[4 * row + column] (8.5.10)."""
    for k in range(16):
        c[ZZ4[k]] = coef[k]
    for i in range(0, 16, 4):  # rows of c times the matrix
        s0, s1, s2, s3 = c[i], c[i + 1], c[i + 2], c[i + 3]
        c[i], c[i + 1], c[i + 2], c[i + 3] = s0 + s1 + s2 + s3, s0 + s1 - s2 - s3, s0 - s1 - s2 + s3, s0 - s1 + s2 - s3
    scale, shift = int(SCALE4[qp % 6, 0]), qp // 6
    for j in range(4):
        s0, s1, s2, s3 = c[j], c[4 + j], c[8 + j], c[12 + j]
        f0, f1, f2, f3 = s0 + s1 + s2 + s3, s0 + s1 - s2 - s3, s0 - s1 - s2 + s3, s0 - s1 + s2 - s3
        if shift >= 6:
            dc[j], dc[4 + j], dc[8 + j], dc[12 + j] = (f0 * scale) << (shift - 6), (f1 * scale) << (shift - 6), (f2 * scale) << (shift - 6), (f3 * scale) << (shift - 6)
        else:
            half = 1 << (5 - shift)
            dc[j], dc[4 + j], dc[8 + j], dc[12 + j] = (f0 * scale + half) >> (6 - shift), (f1 * scale + half) >> (6 - shift), (f2 * scale + half) >> (6 - shift), (f3 * scale + half) >> (6 - shift)


@jit
def _block4(coef, first, count, qp, dc, d, plane, x, y):
    """A 4x4 luma block: `count` levels in zig-zag order from index `first` (1 with the DC given apart, Intra_16x16)."""
    for i in range(16):
        d[i] = 0
    d[0] = dc
    m, shift = qp % 6, qp // 6
    for k in range(count):
        if coef[k] != 0:
            at = int(ZZ4[k + first])
            if shift >= 4:
                d[at] = (int(coef[k]) * int(SCALE4[m, at])) << (shift - 4)
            else:
                d[at] = (int(coef[k]) * int(SCALE4[m, at]) + (1 << (3 - shift))) >> (4 - shift)
    return _add4(d, plane, x, y)


@jit
def _block8(c8, qp, d, plane, x, y):
    """An 8x8 luma block from its 64 levels in zig-zag order (8.5.13)."""
    m, shift = qp % 6, qp // 6
    for k in range(64):
        at = int(ZZ8[k])
        if c8[k] == 0:
            d[at] = 0
        elif shift >= 6:
            d[at] = (int(c8[k]) * int(SCALE8[m, at])) << (shift - 6)
        else:
            d[at] = (int(c8[k]) * int(SCALE8[m, at]) + (1 << (5 - shift))) >> (6 - shift)
    return _add8(d, plane, x, y)


# --------------------------------------------------------------------------------------------------------------- CAVLC
@jit
def _cavlc_block(buf, st, tokens, nc, count, coef, level):
    """residual_block_cavlc (7.3.5.3.2, 9.2): levels into coef[0:count] in scan order; returns TotalCoeff or an error."""
    pos = st[0]
    entry = int(tokens[0 if nc < 2 else 1 if nc < 4 else 2 if nc < 8 else 3, _peek(buf, pos, 16)])
    if entry == 0:
        return -6
    pos += entry >> 8
    total, ones = entry & 31, (entry >> 5) & 3
    if total == 0:
        st[0] = pos
        return 0
    suffix_length = 1 if total > 10 and ones < 3 else 0
    for i in range(total):
        if i < ones:
            level[i] = 1 - 2 * _peek(buf, pos, 1)
            pos += 1
            continue
        window = _peek(buf, pos, 16)
        prefix = int(LZ8[window >> 8]) if window >> 8 else 8 + int(LZ8[window & 255])
        if prefix == 16:
            window = _peek(buf, pos + 16, 16)
            if window == 0:
                return -7
            prefix += int(LZ8[window >> 8]) if window >> 8 else 8 + int(LZ8[window & 255])
        pos += prefix + 1
        size = 4 if prefix == 14 and suffix_length == 0 else prefix - 3 if prefix >= 15 else suffix_length
        code = (prefix if prefix < 15 else 15) << suffix_length
        if size > 0:
            code += _peek(buf, pos, size)
            pos += size
        if prefix >= 15 and suffix_length == 0:
            code += 15
        if prefix >= 16:
            code += (1 << (prefix - 3)) - 4096
        if i == ones and ones < 3:
            code += 2
        level[i] = (code + 2) >> 1 if code & 1 == 0 else (-code - 1) >> 1
        if suffix_length == 0:
            suffix_length = 1
        if (level[i] if level[i] >= 0 else -level[i]) > (3 << (suffix_length - 1)) and suffix_length < 6:
            suffix_length += 1
    zeros_left = 0
    if total < count:
        entry = int(ZEROS[total - 1, _peek(buf, pos, 9)])
        if entry == 0:
            return -8
        pos += entry >> 8
        zeros_left = entry & 255
    for i in range(count):
        coef[i] = 0
    at = total + zeros_left - 1  # scan index of the first level read: the highest one
    if at >= count:
        return -8
    for i in range(total):
        coef[at] = level[i]
        if i == total - 1:
            break
        run = 0
        if zeros_left > 0:
            entry = int(RUNS[(zeros_left if zeros_left < 7 else 7) - 1, _peek(buf, pos, 11)])
            if entry == 0:
                return -8
            pos += entry >> 8
            run = entry & 255
            zeros_left -= run
            if zeros_left < 0:
                return -8
        at -= run + 1
    st[0] = pos
    return total


@jit
def _residual_cavlc(buf, st, tokens, nz, x0, y0, avail_a, avail_b, i16, t8, cbp, qp, plane, coef, c8, d, dc, level):
    """residual( ) of a macroblock (7.3.5.3) for the three planes; returns the luma sum of |residual| or an error."""
    total = 0
    for p in range(3):
        has_dc = False
        if i16:
            n = _cavlc_block(buf, st, tokens, _nc(nz, p, x0, y0, avail_a, avail_b), 16, coef, level)
            if n < 0:
                return n
            if p == 0 and n > 0:
                _luma_dc(coef, qp, dc, level)
                has_dc = True
        for b8 in range(4):
            coded, found = (cbp >> b8) & 1, False
            if coded and t8:
                for k in range(64):
                    c8[k] = 0
            for b4 in range(4):
                x, y = x0 + int(BLOCK_X[4 * b8 + b4]), y0 + int(BLOCK_Y[4 * b8 + b4])
                value = dc[4 * (y - y0) + (x - x0)] if has_dc else 0
                if not coded:
                    nz[p, y, x] = 0
                    if value != 0:
                        total += _block4(coef, 1, 0, qp, value, d, plane, 4 * x, 4 * y)
                    continue
                n = _cavlc_block(buf, st, tokens, _nc(nz, p, x, y, avail_a, avail_b), 15 if i16 else 16, coef, level)
                if n < 0:
                    return n
                nz[p, y, x] = n
                if p != 0:
                    continue
                if t8:
                    if n > 0:
                        found = True
                        for k in range(16):
                            c8[4 * k + b4] = coef[k]
                elif n > 0 or value != 0:
                    total += _block4(coef, 1 if i16 else 0, (15 if i16 else 16) if n > 0 else 0, qp, value, d, plane, 4 * x, 4 * y)
            if coded and t8 and p == 0 and found:
                total += _block8(c8, qp, d, plane, 4 * (x0 + 2 * (b8 & 1)), 4 * (y0 + (b8 & 2)))
    return total


@jit
def _nc(nz, p, x, y, avail_a, avail_b):
    """nC of the 4x4 block at (x, y) of plane p (9.2.1): neighbours inside the macroblock are always available."""
    left, top = (x & 3) != 0 or avail_a, (y & 3) != 0 or avail_b
    if left and top:
        return (int(nz[p, y, x - 1]) + int(nz[p, y - 1, x]) + 1) >> 1
    if left:
        return int(nz[p, y, x - 1])
    if top:
        return int(nz[p, y - 1, x])
    return 0


# --------------------------------------------------------------------------------------------------------------- CABAC
@jit
def _init_contexts(ctx, qp, table):
    qp = 0 if qp < 0 else 51 if qp > 51 else qp
    for i in range(1024):
        state = ((int(INIT[table, i, 0]) * qp) >> 4) + int(INIT[table, i, 1])
        state = 1 if state < 1 else 126 if state > 126 else state
        ctx[i] = (63 - state) if state <= 63 else (state - 64) | 64  # pStateIdx, valMPS in bit 6


@jit
def _decision(buf, st, ctx, index):
    state = int(ctx[index])
    p, mps = state & 63, state >> 6
    lps = int(RANGE_LPS[p, (st[1] >> 6) & 3])
    rng, offset = st[1] - lps, st[2]
    if offset >= rng:
        value, offset, rng = 1 - mps, offset - rng, lps
        if p == 0:
            mps = 1 - mps
        p = int(TRANS_LPS[p])
    else:
        value, p = mps, int(TRANS_MPS[p])
    ctx[index] = p | (mps << 6)
    if rng < 256:  # renormalisation (9.3.3.2.2): the number of doublings follows from the range
        shift = int(RENORM[rng >> 3])
        st[1], st[2] = rng << shift, (offset << shift) | _peek(buf, st[0], shift)
        st[0] += shift
    else:
        st[1], st[2] = rng, offset
    return value


@jit
def _bypass(buf, st):
    pos = st[0]
    offset = (st[2] << 1) | ((np.int64(buf[pos >> 3]) >> (7 - (pos & 7))) & 1)
    st[0] = pos + 1
    if offset >= st[1]:
        st[2] = offset - st[1]
        return 1
    st[2] = offset
    return 0


@jit
def _terminate(buf, st):
    st[1] -= 2
    if st[2] >= st[1]:
        return 1
    pos = st[0]
    while st[1] < 256:
        st[1] <<= 1
        st[2] = (st[2] << 1) | ((np.int64(buf[pos >> 3]) >> (7 - (pos & 7))) & 1)
        pos += 1
    st[0] = pos
    return 0


@jit
def _cabac_block(buf, st, ctx, cat, inc, count, coef, where):
    """residual_block_cabac (7.3.5.3.3): levels into coef[0:count] in scan order; returns coded_block_flag."""
    if not _decision(buf, st, ctx, int(CBF_CTX[cat]) + inc):
        return 0
    wide = count == 64
    sig, last, level_ctx = int(SIG_CTX[cat]), int(LAST_CTX[cat]), int(ABS_CTX[cat])
    found, ended = 0, False
    for i in range(count - 1):
        if _decision(buf, st, ctx, sig + (int(SIG8[i]) if wide else i)):
            where[found] = i
            found += 1
            if _decision(buf, st, ctx, last + (int(LAST8[i]) if wide else i)):
                ended = True
                break
    if not ended:
        where[found] = count - 1
        found += 1
    for i in range(count):
        coef[i] = 0
    ones, larger = 0, 0
    for k in range(found - 1, -1, -1):
        value = 0
        if _decision(buf, st, ctx, level_ctx + (0 if larger else (1 + ones if ones < 3 else 4))):
            value, high = 1, level_ctx + 5 + (larger if larger < 4 else 4)
            while value < 14 and _decision(buf, st, ctx, high):
                value += 1
            if value == 14:
                k0 = 0
                while _bypass(buf, st):
                    value += 1 << k0
                    k0 += 1
                    if k0 > 24:
                        break
                while k0 > 0:
                    k0 -= 1
                    value += _bypass(buf, st) << k0
        coef[where[k]] = -(value + 1) if _bypass(buf, st) else value + 1
        if value == 0:
            ones += 1
        else:
            larger += 1
    return 1


@jit
def _cbf_inc(nz, mbi, p, x, y, mb, mbw, avail_a, avail_b, intra, wide):
    """ctxIdxInc of coded_block_flag of the 4x4 block at (x, y), or of the 8x8 block whose first 4x4 block it is (9.3.3.1.1.9).
    nz holds the flag of the transform block every 4x4 block belongs to, 0 where the macroblock coded none."""
    if (x & 3) != 0:
        a = int(nz[p, y, x - 1])
    elif not avail_a:
        a = 1 if intra else 0
    elif mbi[mb - 1, M_KIND] == K_PCM:
        a = 1
    elif wide and mbi[mb - 1, M_T8] == 0:
        a = 0
    else:
        a = int(nz[p, y, x - 1])
    if (y & 3) != 0:
        b = int(nz[p, y - 1, x])
    elif not avail_b:
        b = 1 if intra else 0
    elif mbi[mb - mbw, M_KIND] == K_PCM:
        b = 1
    elif wide and mbi[mb - mbw, M_T8] == 0:
        b = 0
    else:
        b = int(nz[p, y - 1, x])
    return a + 2 * b


@jit
def _residual_cabac(buf, st, ctx, nz, mbi, mb, mbw, x0, y0, avail_a, avail_b, intra, i16, t8, cbp, qp, plane, coef, c8, d, dc, level, where):
    total, flags = 0, 0
    for p in range(3):
        has_dc = False
        if i16:
            a = 1 if not avail_a or mbi[mb - 1, M_KIND] == K_PCM else ((mbi[mb - 1, M_DC] >> p) & 1 if mbi[mb - 1, M_KIND] == K_I16 else 0)
            b = 1 if not avail_b or mbi[mb - mbw, M_KIND] == K_PCM else ((mbi[mb - mbw, M_DC] >> p) & 1 if mbi[mb - mbw, M_KIND] == K_I16 else 0)
            if _cabac_block(buf, st, ctx, 4 * p + (2 if p else 0), a + 2 * b, 16, coef, where):
                flags |= 1 << p
                if p == 0:
                    _luma_dc(coef, qp, dc, level)
                    has_dc = True
        for b8 in range(4):
            coded = (cbp >> b8) & 1
            if coded and t8:
                x, y = x0 + 2 * (b8 & 1), y0 + (b8 & 2)
                flag = _cabac_block(buf, st, ctx, 4 * p + 5, _cbf_inc(nz, mbi, p, x, y, mb, mbw, avail_a, avail_b, intra, True), 64, c8, where)
                nz[p, y, x] = nz[p, y, x + 1] = nz[p, y + 1, x] = nz[p, y + 1, x + 1] = flag
                if flag and p == 0:
                    total += _block8(c8, qp, d, plane, 4 * x, 4 * y)
                continue
            for b4 in range(4):
                x, y = x0 + int(BLOCK_X[4 * b8 + b4]), y0 + int(BLOCK_Y[4 * b8 + b4])
                value = dc[4 * (y - y0) + (x - x0)] if has_dc else 0
                flag = 0
                if coded:
                    flag = _cabac_block(buf, st, ctx, 4 * p + (2 if p else 0) + (1 if i16 else 2), _cbf_inc(nz, mbi, p, x, y, mb, mbw, avail_a, avail_b, intra, False), 15 if i16 else 16, coef, where)
                nz[p, y, x] = flag
                if p == 0 and (flag or value != 0):
                    total += _block4(coef, 1 if i16 else 0, (15 if i16 else 16) if flag else 0, qp, value, d, plane, 4 * x, 4 * y)
    mbi[mb, M_DC] = flags
    return total


# ------------------------------------------------------------------------------------------------------ motion vectors
@jit
def _predict(mv, ref, x0, y0, px, py, pw, shape, part, ref_idx, avail_a, avail_b, avail_c, avail_d, out):
    """Motion vector prediction of the partition at (px, py), pw wide (4x4 block units inside the macroblock at
    (x0, y0)) (8.4.1.3). shape: 1 for the 16x8 partitions, 2 for the 8x16 ones, 0 otherwise."""
    x, y = x0 + px, y0 + py
    a_ok, b_ok = px > 0 or avail_a, py > 0 or avail_b
    ref_a = ref_b = ref_c = -1
    ax = ay = bx = by = cx = cy = 0
    if a_ok:
        ref_a, ax, ay = int(ref[y, x - 1]), int(mv[y, x - 1, 0]), int(mv[y, x - 1, 1])
    if b_ok:
        ref_b, bx, by = int(ref[y - 1, x]), int(mv[y - 1, x, 0]), int(mv[y - 1, x, 1])
    if py == 0:
        c_ok = avail_b if px + pw < 4 else avail_c
    else:
        c_ok = px + pw < 4 and ZSCAN[py - 1, px + pw] < ZSCAN[py, px]  # inside the macroblock: only what is already decoded
    if c_ok:
        ref_c, cx, cy = int(ref[y - 1, x + pw]), int(mv[y - 1, x + pw, 0]), int(mv[y - 1, x + pw, 1])
    else:  # the partition above left takes its place
        c_ok = True if px > 0 and py > 0 else avail_b if px > 0 else avail_a if py > 0 else avail_d
        if c_ok:
            ref_c, cx, cy = int(ref[y - 1, x - 1]), int(mv[y - 1, x - 1, 0]), int(mv[y - 1, x - 1, 1])
    if shape == 1 and part == 0 and ref_b == ref_idx:
        out[0], out[1] = bx, by
    elif shape == 1 and part == 1 and ref_a == ref_idx:
        out[0], out[1] = ax, ay
    elif shape == 2 and part == 0 and ref_a == ref_idx:
        out[0], out[1] = ax, ay
    elif shape == 2 and part == 1 and ref_c == ref_idx:
        out[0], out[1] = cx, cy
    else:
        if not b_ok and not c_ok and a_ok:
            ref_b = ref_c = ref_a
            bx, by, cx, cy = ax, ay, ax, ay
        same = (ref_a == ref_idx) + (ref_b == ref_idx) + (ref_c == ref_idx)
        if same == 1:
            if ref_a == ref_idx:
                out[0], out[1] = ax, ay
            elif ref_b == ref_idx:
                out[0], out[1] = bx, by
            else:
                out[0], out[1] = cx, cy
        else:
            out[0] = max(min(ax, bx), min(max(ax, bx), cx))
            out[1] = max(min(ay, by), min(max(ay, by), cy))


@jit
def _fill(mv, ref, x, y, w, h, mx, my, ref_idx):
    for j in range(y, y + h):
        for i in range(x, x + w):
            mv[j, i, 0], mv[j, i, 1], ref[j, i] = mx, my, ref_idx


@jit
def _skip(mb, mbw, slice_no, qp, mbi, nz, mv, ref, mvd, resid, mv2, out):
    """A P_Skip macroblock: no residual, the predicted motion vector (8.4.1.1). Everything else is what `Work.frame` set
    for the whole frame before its slices: a skipped macroblock without motion costs two stores."""
    mbx, mby = mb % mbw, mb // mbw
    x0, y0 = 4 * mbx, 4 * mby
    avail_a = mbx > 0 and mbi[mb - 1, M_SLICE] == slice_no
    avail_b = mby > 0 and mbi[mb - mbw, M_SLICE] == slice_no
    out[0] = out[1] = 0
    if avail_a and avail_b and not (ref[y0, x0 - 1] == 0 and mv[y0, x0 - 1, 0] == 0 and mv[y0, x0 - 1, 1] == 0) and not (ref[y0 - 1, x0] == 0 and mv[y0 - 1, x0, 0] == 0 and mv[y0 - 1, x0, 1] == 0):
        avail_c = mbx < mbw - 1 and mbi[mb - mbw + 1, M_SLICE] == slice_no
        avail_d = mbi[mb - mbw - 1, M_SLICE] == slice_no
        _predict(mv, ref, x0, y0, 0, 0, 4, 0, 0, 0, avail_a, avail_b, avail_c, avail_d, out)
        if out[0] != 0 or out[1] != 0:
            _fill(mv, ref, x0, y0, 4, 4, out[0], out[1], 0)
    mbi[mb, M_SLICE], mbi[mb, M_QP] = slice_no, qp


@jit
def _mvd_cabac(buf, st, ctx, offset, total):
    """mvd_l0 component: UEG3 with a signed value, uCoff 9 (9.3.2.3); total = sum of the neighbours' |mvd|."""
    if not _decision(buf, st, ctx, offset + (0 if total < 3 else 1 if total <= 32 else 2)):
        return 0
    value = 1
    while value < 9 and _decision(buf, st, ctx, offset + (value + 2 if value < 4 else 6)):
        value += 1
    if value == 9:
        k = 3
        while _bypass(buf, st):
            value += 1 << k
            k += 1
            if k > 24:
                break
        while k > 0:
            k -= 1
            value += _bypass(buf, st) << k
    return -value if _bypass(buf, st) else value


@jit
def _motion(buf, st, ctx, cabac, kind, refs, mbi, mb, mbw, slice_no, x0, y0, avail_a, avail_b, mv, ref, mvd, out, geo):
    """mb_pred / sub_mb_pred of an inter macroblock (7.3.5.1, 7.3.5.2). kind: 0 16x16, 1 16x8, 2 8x16, 3 P_8x8, 4 P_8x8ref0.
    Returns the largest squared motion vector length, the smallest partition flag in bit 30, or an error. The length is
    in whole pixels with each component cut toward zero: the measure of CodecOPSD's reader (found by comparing masks;
    quarter-pixel lengths give other masks as soon as an encoder preset searches below the pixel)."""
    mbx, mby = mb % mbw, mb // mbw
    avail_c = mby > 0 and mbx < mbw - 1 and mbi[mb - mbw + 1, M_SLICE] == slice_no
    avail_d = mbx > 0 and mby > 0 and mbi[mb - mbw - 1, M_SLICE] == slice_no
    px, py, pw, ph, sub = geo[0:16], geo[16:32], geo[32:48], geo[48:64], geo[64:68]
    px[0] = py[0] = px[1] = py[1] = 0
    parts, shape, small = 0, 0, 0
    if kind == 0:
        pw[0], ph[0], parts = 4, 4, 1
    elif kind == 1:
        pw[0], ph[0], pw[1], ph[1], py[1], parts, shape = 4, 2, 4, 2, 2, 2, 1
    elif kind == 2:
        pw[0], ph[0], pw[1], ph[1], px[1], parts, shape = 2, 4, 2, 4, 2, 2, 2
    else:
        for k in range(4):
            if cabac:
                sub[k] = 0 if _decision(buf, st, ctx, 21) else 1 if not _decision(buf, st, ctx, 22) else 2 if _decision(buf, st, ctx, 23) else 3
            else:
                sub[k] = _ue(buf, st)
                if sub[k] > 3 or sub[k] < 0:
                    return -11
            bx, by = 2 * (k & 1), k & 2
            if sub[k] == 0:
                px[parts], py[parts], pw[parts], ph[parts] = bx, by, 2, 2
                parts += 1
            else:
                small = 1
                for n in range(2 if sub[k] < 3 else 4):
                    wide, high = (2, 1) if sub[k] == 1 else (1, 2) if sub[k] == 2 else (1, 1)
                    px[parts] = bx + (n & 1 if sub[k] != 1 else 0)
                    py[parts] = by + (n if sub[k] == 1 else n >> 1 if sub[k] == 3 else 0)
                    pw[parts], ph[parts] = wide, high
                    parts += 1
    # reference indices: one per macroblock partition (four for P_8x8)
    groups = parts if kind < 3 else 4
    for g in range(groups):
        gx, gy, gw, gh = (int(px[g]), int(py[g]), int(pw[g]), int(ph[g])) if kind < 3 else (2 * (g & 1), g & 2, 2, 2)
        value = 0
        if refs > 1 and kind != 4:
            if cabac:
                x, y = x0 + gx, y0 + gy
                a = (gx > 0 or avail_a) and ref[y, x - 1] > 0
                b = (gy > 0 or avail_b) and ref[y - 1, x] > 0
                if _decision(buf, st, ctx, 54 + (1 if a else 0) + (2 if b else 0)):
                    value = 1
                    while value < 32 and _decision(buf, st, ctx, 58 if value == 1 else 59):
                        value += 1
            elif refs == 2:
                value = 1 - _u(buf, st, 1)
            else:
                value = _ue(buf, st)
        _fill(mv, ref, x0 + gx, y0 + gy, gw, gh, 0, 0, value)
    longest = 0
    for n in range(parts):
        x, y = x0 + int(px[n]), y0 + int(py[n])
        if cabac:
            left, top = px[n] > 0 or avail_a, py[n] > 0 or avail_b
            dx = _mvd_cabac(buf, st, ctx, 40, (int(mvd[y, x - 1, 0]) if left else 0) + (int(mvd[y - 1, x, 0]) if top else 0))
            dy = _mvd_cabac(buf, st, ctx, 47, (int(mvd[y, x - 1, 1]) if left else 0) + (int(mvd[y - 1, x, 1]) if top else 0))
        else:
            dx = _se(buf, st)
            dy = _se(buf, st)
        ref_idx = int(ref[y, x])
        _predict(mv, ref, x0, y0, int(px[n]), int(py[n]), int(pw[n]), shape, n, ref_idx, avail_a, avail_b, avail_c, avail_d, out)
        mx, my = out[0] + dx, out[1] + dy
        _fill(mv, ref, x, y, int(pw[n]), int(ph[n]), mx, my, ref_idx)
        ax, ay = (dx if dx >= 0 else -dx), (dy if dy >= 0 else -dy)
        ax, ay = (ax if ax < 64 else 64), (ay if ay < 64 else 64)
        for j in range(y, y + int(ph[n])):
            for i in range(x, x + int(pw[n])):
                mvd[j, i, 0], mvd[j, i, 1] = ax, ay
        wx, wy = (mx >> 2 if mx >= 0 else -((-mx) >> 2)), (my >> 2 if my >= 0 else -((-my) >> 2))  # whole pixels, toward zero
        if wx * wx + wy * wy > longest:
            longest = wx * wx + wy * wy
    return longest | (small << 30)


# --------------------------------------------------------------------------------------------------------- macroblocks
@jit
def _intra_type_cabac(buf, st, ctx, first, in_p):
    """mb_type of an intra macroblock after its first bin (Table 9-36); context numbering of I slices or of the suffix in P slices."""
    if _terminate(buf, st):
        return 25
    base = 17 if in_p else 3
    luma = _decision(buf, st, ctx, base + (1 if in_p else 3))
    chroma = _decision(buf, st, ctx, base + (2 if in_p else 4))
    if chroma:
        chroma += _decision(buf, st, ctx, base + (2 if in_p else 5))
        mode = 2 * _decision(buf, st, ctx, base + (3 if in_p else 6))
        mode += _decision(buf, st, ctx, base + (3 if in_p else 7))
    else:
        mode = 2 * _decision(buf, st, ctx, base + (3 if in_p else 6))
        mode += _decision(buf, st, ctx, base + (3 if in_p else 7))
    return 1 + mode + 4 * chroma + 12 * luma


@jit
def _macroblock(buf, st, ctx, tokens, cabac, is_p, t8_mode, refs, slice_no, mb, mbw, qp, mbi, nz, mv, ref, mvd, resid, mv2, plane, ipred, coef, c8, d, dc, out, level, where):
    """macroblock_layer (7.3.5) of a macroblock that is not skipped; returns its QP or an error."""
    mbx, mby = mb % mbw, mb // mbw
    x0, y0 = 4 * mbx, 4 * mby
    avail_a = mbx > 0 and mbi[mb - 1, M_SLICE] == slice_no
    avail_b = mby > 0 and mbi[mb - mbw, M_SLICE] == slice_no
    mbi[mb, M_SLICE], mbi[mb, M_T8], mbi[mb, M_DC] = slice_no, 0, 0
    inter, mb_type = -1, 0
    if cabac:
        if is_p:
            if _decision(buf, st, ctx, 14):
                mb_type = _intra_type_cabac(buf, st, ctx, 1, True) if _decision(buf, st, ctx, 17) else 0
            elif _decision(buf, st, ctx, 15):
                inter = 1 if _decision(buf, st, ctx, 17) else 2
            else:
                inter = 3 if _decision(buf, st, ctx, 16) else 0
        else:
            inc = (1 if avail_a and mbi[mb - 1, M_KIND] != K_NXN else 0) + (1 if avail_b and mbi[mb - mbw, M_KIND] != K_NXN else 0)
            mb_type = _intra_type_cabac(buf, st, ctx, 1, False) if _decision(buf, st, ctx, 3 + inc) else 0
    else:
        mb_type = _ue(buf, st)
        if is_p:
            if mb_type < 5:
                inter = mb_type
            mb_type -= 5
        if mb_type > 25 or (inter < 0 and mb_type < 0):
            return -9
    mbi[mb, M_TYPE] = mb_type if inter < 0 else 100 + inter
    i16, t8, cbp, small, has_cbp = False, 0, 0, 0, True
    if inter >= 0:
        mbi[mb, M_KIND] = K_INTER
        longest = _motion(buf, st, ctx, cabac, inter, refs, mbi, mb, mbw, slice_no, x0, y0, avail_a, avail_b, mv, ref, mvd, out, where)
        if longest < 0:
            return longest
        mv2[mb], small = longest & 0x3FFFFFFF, longest >> 30
    else:
        mv2[mb] = 0
        if is_p:
            _fill(mv, ref, x0, y0, 4, 4, 0, 0, -1)
        if mb_type == 25:  # I_PCM: samples as they are; counted as their distance to 128
            mbi[mb, M_KIND], mbi[mb, M_CBP], mbi[mb, M_QP] = K_PCM, 15, 0
            pos = (st[0] + 7) & ~7
            total = 0
            for k in range(256):
                sample = np.int64(buf[(pos >> 3) + k]) - 128
                total += sample if sample >= 0 else -sample
                if plane.shape[0]:
                    plane[16 * mby + (k >> 4), 16 * mbx + (k & 15)] = sample
            st[0] = pos + 8 * 768
            for j in range(y0, y0 + 4):
                for i in range(x0, x0 + 4):
                    nz[0, j, i] = nz[1, j, i] = nz[2, j, i] = 1 if cabac else 16
            if cabac:
                st[1], st[2] = 510, _u(buf, st, 9)
            st[4] = 0
            resid[mb] = total
            return qp
        if mb_type == 0:
            mbi[mb, M_KIND] = K_NXN
            if t8_mode:
                if cabac:
                    t8 = _decision(buf, st, ctx, 399 + (1 if avail_a and mbi[mb - 1, M_T8] else 0) + (1 if avail_b and mbi[mb - mbw, M_T8] else 0))
                else:
                    t8 = _u(buf, st, 1)
            for k in range(4 if t8 else 16):
                if cabac:
                    mode = -1
                    if not _decision(buf, st, ctx, 68):
                        mode = _decision(buf, st, ctx, 69)
                        mode |= _decision(buf, st, ctx, 69) << 1
                        mode |= _decision(buf, st, ctx, 69) << 2
                else:
                    mode = -1 if _u(buf, st, 1) else _u(buf, st, 3)
                if ipred.shape[0]:
                    ipred[mb, k] = mode
        else:
            mbi[mb, M_KIND], i16, has_cbp = K_I16, True, False
            cbp = 15 if mb_type >= 13 else 0
            if ipred.shape[0]:
                ipred[mb, 0] = (mb_type - 1) & 3
    if has_cbp:
        if cabac:
            cbp_a = mbi[mb - 1, M_CBP] if avail_a and mbi[mb - 1, M_KIND] != K_PCM else 15  # an unavailable or I_PCM neighbour counts as coded
            cbp_b = mbi[mb - mbw, M_CBP] if avail_b and mbi[mb - mbw, M_KIND] != K_PCM else 15
            for b8 in range(4):
                a = ((cbp >> (b8 - 1)) & 1 if b8 & 1 else (cbp_a >> (b8 + 1)) & 1) == 0
                b = ((cbp >> (b8 - 2)) & 1 if b8 & 2 else (cbp_b >> (b8 + 2)) & 1) == 0
                cbp |= _decision(buf, st, ctx, 73 + (1 if a else 0) + (2 if b else 0)) << b8
        else:
            code = _ue(buf, st)
            if code < 0 or code > 15:
                return -10
            cbp = int(CBP[1 if inter >= 0 else 0, code])
        if cbp > 0 and t8_mode and inter >= 0 and not small:
            if cabac:
                t8 = _decision(buf, st, ctx, 399 + (1 if avail_a and mbi[mb - 1, M_T8] else 0) + (1 if avail_b and mbi[mb - mbw, M_T8] else 0))
            else:
                t8 = _u(buf, st, 1)
    mbi[mb, M_CBP], mbi[mb, M_T8] = cbp, t8
    total = 0
    if cbp > 0 or i16:
        if cabac:
            delta = 0
            if _decision(buf, st, ctx, 60 + st[4]):
                delta = 1
                while delta < 104 and _decision(buf, st, ctx, 62 if delta == 1 else 63):
                    delta += 1
            st[4] = 1 if delta else 0
            delta = (delta + 1) >> 1 if delta & 1 else -(delta >> 1)
        else:
            delta = _se(buf, st)
        qp = (qp + delta + 52) % 52
        if cabac:
            total = _residual_cabac(buf, st, ctx, nz, mbi, mb, mbw, x0, y0, avail_a, avail_b, inter < 0, i16, t8, cbp, qp, plane, coef, c8, d, dc, level, where)
        else:
            total = _residual_cavlc(buf, st, tokens, nz, x0, y0, avail_a, avail_b, i16, t8, cbp, qp, plane, coef, c8, d, dc, level)
            if total < 0:
                return total
    else:
        st[4] = 0
    mbi[mb, M_QP], resid[mb] = qp, total
    return qp


@jit
def decode_slice(data, start, end, params, slice_no, mbi, nz, mv, ref, mvd, resid, mv2, plane, ipred, rbsp, ctx, tokens):
    """One slice NAL unit data[start:end] (header byte included) into the arrays of its picture; returns the number of
    macroblocks read or an error. `rbsp` and `ctx` are work buffers, `tokens` is TOKENS (too large to be compiled in)."""
    st, coef, c8, d, dc, out = np.zeros(8, np.int64), np.zeros(16, np.int64), np.zeros(64, np.int64), np.zeros(64, np.int64), np.zeros(16, np.int64), np.zeros(2, np.int64)
    level, where = np.zeros(16, np.int64), np.zeros(68, np.int64)
    nal_ref_idc, nal_type = (np.int64(data[start]) >> 5) & 3, np.int64(data[start]) & 31
    size, zeros = 0, 0
    for i in range(start + 1, end):  # emulation prevention bytes out (7.4.1)
        byte = data[i]
        if zeros >= 2 and byte == 3:
            zeros = 0
            continue
        rbsp[size] = byte
        size += 1
        zeros = zeros + 1 if byte == 0 else 0
    for i in range(8):
        rbsp[size + i] = 0
    last = size - 1
    while last >= 0 and rbsp[last] == 0:
        last -= 1
    if last < 0:
        return -1
    stop = 8 * last + 7
    while (np.int64(rbsp[last]) >> (8 * last + 7 - stop)) & 1 == 0:
        stop -= 1  # the rbsp_stop_one_bit: more_rbsp_data( ) holds before it
    mbw = int(params[P_MBW])
    count = mbw * int(params[P_MBH])
    mb = _ue(rbsp, st)
    slice_type = _ue(rbsp, st) % 5
    if slice_type != 0 and slice_type != 2:
        return -2
    is_p = slice_type == 0
    if _ue(rbsp, st) != params[P_PPS]:
        return -3
    _u(rbsp, st, int(params[P_FRAME_NUM_BITS]))
    if nal_type == 5:
        _ue(rbsp, st)
    if params[P_POC_TYPE] == 0:
        _u(rbsp, st, int(params[P_POC_BITS]))
        if params[P_POC_BOTTOM]:
            _se(rbsp, st)
    elif params[P_POC_TYPE] == 1 and not params[P_POC_ZERO]:
        _se(rbsp, st)
        if params[P_POC_BOTTOM]:
            _se(rbsp, st)
    if params[P_REDUNDANT]:
        _ue(rbsp, st)
    refs = int(params[P_REFS])
    if is_p:
        if _u(rbsp, st, 1):
            refs = _ue(rbsp, st) + 1
        if _u(rbsp, st, 1):  # ref_pic_list_modification
            while True:
                code = _ue(rbsp, st)
                if code == 3:
                    break
                if code < 0 or code > 3:
                    return -4
                _ue(rbsp, st)
        if params[P_WEIGHTED]:
            _ue(rbsp, st)
            _ue(rbsp, st)
            for i in range(refs):
                if _u(rbsp, st, 1):
                    _se(rbsp, st)
                    _se(rbsp, st)
                if _u(rbsp, st, 1):
                    for k in range(4):
                        _se(rbsp, st)
    if nal_ref_idc != 0:
        if nal_type == 5:
            _u(rbsp, st, 2)
        elif _u(rbsp, st, 1):
            while True:
                code = _ue(rbsp, st)
                if code == 0:
                    break
                if code < 0 or code > 6:
                    return -4
                if code == 1 or code == 3:
                    _ue(rbsp, st)
                if code == 2:
                    _ue(rbsp, st)
                if code == 3 or code == 6:
                    _ue(rbsp, st)
                if code == 4:
                    _ue(rbsp, st)
    cabac = params[P_CABAC] != 0
    table = _ue(rbsp, st) + 1 if cabac and is_p else 0
    if table > 3:
        return -4
    qp = int(params[P_QP]) + _se(rbsp, st)
    if params[P_DEBLOCK]:
        if _ue(rbsp, st) != 1:
            _se(rbsp, st)
            _se(rbsp, st)
    t8_mode = params[P_T8] != 0
    first = mb
    if mb < 0 or mb >= count or st[0] > stop:
        return -4
    if cabac:
        st[0] = (st[0] + 7) & ~7
        _init_contexts(ctx, qp, table)
        st[1], st[2] = 510, _u(rbsp, st, 9)
        while True:
            if mb >= count:
                return -5
            skipped = 0
            if is_p:
                mbx, mby = mb % mbw, mb // mbw
                a = mbx > 0 and mbi[mb - 1, M_SLICE] == slice_no and mbi[mb - 1, M_KIND] != K_SKIP
                b = mby > 0 and mbi[mb - mbw, M_SLICE] == slice_no and mbi[mb - mbw, M_KIND] != K_SKIP
                skipped = _decision(rbsp, st, ctx, 11 + (1 if a else 0) + (1 if b else 0))
            if skipped:
                _skip(mb, mbw, slice_no, qp, mbi, nz, mv, ref, mvd, resid, mv2, out)
                st[4] = 0
            else:
                qp = _macroblock(rbsp, st, ctx, tokens, True, is_p, t8_mode, refs, slice_no, mb, mbw, qp, mbi, nz, mv, ref, mvd, resid, mv2, plane, ipred, coef, c8, d, dc, out, level, where)
                if qp < 0:
                    return qp
            mb += 1
            if _terminate(rbsp, st):
                break
        if st[0] > stop + 2 or st[0] < stop - 8:  # the encoder's flush ends in the byte of the stop bit
            return -13
    else:
        while True:
            if is_p:
                run = _ue(rbsp, st)
                if run < 0 or mb + run > count:
                    return -5
                for i in range(run):
                    _skip(mb, mbw, slice_no, qp, mbi, nz, mv, ref, mvd, resid, mv2, out)
                    mb += 1
                if run > 0 and st[0] >= stop:
                    break
            if mb >= count:
                return -5
            qp = _macroblock(rbsp, st, ctx, tokens, False, is_p, t8_mode, refs, slice_no, mb, mbw, qp, mbi, nz, mv, ref, mvd, resid, mv2, plane, ipred, coef, c8, d, dc, out, level, where)
            if qp < 0:
                return qp
            mb += 1
            if st[0] >= stop:
                break
        if st[0] != stop:
            return -13
    return mb - first


# ------------------------------------------------------------------------------------------------- parameter sets (Python)
class _Bits:
    def __init__(self, nal):
        payload, out, zeros = nal[1:], bytearray(), 0
        for byte in payload:
            if zeros >= 2 and byte == 3:
                zeros = 0
                continue
            out.append(byte)
            zeros = zeros + 1 if byte == 0 else 0
        self.bits, self.pos = "".join(f"{byte:08b}" for byte in out), 0
        self.stop = self.bits.rindex("1")

    def u(self, n):
        value = int(self.bits[self.pos:self.pos + n] or "0", 2)
        self.pos += n
        return value

    def ue(self):
        zeros = self.bits.index("1", self.pos) - self.pos
        self.pos += zeros + 1
        return (1 << zeros) - 1 + self.u(zeros)

    def se(self):
        k = self.ue()
        return (k + 1) >> 1 if k & 1 else -(k >> 1)

    def more(self):
        return self.pos < self.stop


def _refuse(condition, what):
    if condition:
        raise ValueError(f"codec pruning: H.264 stream outside the reader's scope ({what})")


def parse_sps(nal):
    b, sps = _Bits(nal), {}
    sps["profile"] = b.u(8)
    b.u(8)
    sps["level"], sps["id"] = b.u(8), b.ue()
    _refuse(sps["profile"] not in (244, 44), f"profile_idc {sps['profile']}: 4:4:4 expected")
    _refuse(b.ue() != 3, "chroma_format_idc other than 3 (4:4:4)")
    _refuse(b.u(1), "separate colour planes")
    _refuse(b.ue() or b.ue(), "more than 8 bits per sample")
    _refuse(b.u(1), "transform bypass")
    _refuse(b.u(1), "scaling lists")
    sps["frame_num_bits"], sps["poc_type"], sps["poc_bits"], sps["poc_zero"] = b.ue() + 4, b.ue(), 0, 0
    if sps["poc_type"] == 0:
        sps["poc_bits"] = b.ue() + 4
    elif sps["poc_type"] == 1:
        sps["poc_zero"] = b.u(1)
        b.se(), b.se()
        for _ in range(b.ue()):
            b.se()
    sps["refs"] = b.ue()
    b.u(1)
    sps["mbw"], sps["mbh"] = b.ue() + 1, b.ue() + 1
    _refuse(not b.u(1), "interlaced")
    return sps


def parse_pps(nal):
    b, pps = _Bits(nal), {}
    pps["id"], pps["sps"], pps["cabac"], pps["poc_bottom"] = b.ue(), b.ue(), b.u(1), b.u(1)
    _refuse(b.ue(), "slice groups")
    pps["refs"] = b.ue() + 1
    b.ue()
    pps["weighted"] = b.u(1)
    b.u(2)
    pps["qp"] = 26 + b.se()
    b.se(), b.se()
    pps["deblock"] = b.u(1)
    b.u(1)
    pps["redundant"], pps["t8"] = b.u(1), 0
    if b.more():
        pps["t8"] = b.u(1)
        _refuse(b.u(1), "scaling lists")
    return pps


def parameters(sps, pps):
    """The parameter array decode_slice reads."""
    _refuse(pps["sps"] != sps["id"], "picture parameter set of another sequence")
    return np.array([sps["mbw"], sps["mbh"], sps["frame_num_bits"], sps["poc_type"], sps["poc_bits"], sps["poc_zero"], pps["cabac"], pps["poc_bottom"], pps["refs"], pps["weighted"],
                     pps["qp"], pps["deblock"], pps["redundant"], pps["t8"], pps["id"]], np.int32)


def split_nals(stream):
    """(start, end) of every NAL unit of an Annex B byte stream, start codes left out."""
    data = np.frombuffer(stream, np.uint8) if not isinstance(stream, np.ndarray) else stream
    marks = np.flatnonzero((data[:-2] == 0) & (data[1:-1] == 0) & (data[2:] == 1))
    starts = marks + 3
    ends = np.append(marks[1:], len(data))
    for k in range(len(ends)):  # zero bytes before a start code belong to it (zero_byte, trailing_zero_8bits)
        while ends[k] > starts[k] and data[ends[k] - 1] == 0:
            ends[k] -= 1
    return data, starts, ends


class Work:
    """Buffers one frame needs; one per thread."""

    def __init__(self, mbw, mbh, plane=False, details=False):
        count, self.mbw, self.mbh = mbw * mbh, mbw, mbh
        self.mbi = np.zeros((count, 8), np.int32)
        self.blank = np.array([0, K_SKIP, 0, 0, 0, 0, -1, 0], np.int32)
        self.nz = np.zeros((3, 4 * mbh, 4 * mbw), np.int8)
        self.mv, self.ref, self.mvd = np.zeros((4 * mbh, 4 * mbw, 2), np.int16), np.zeros((4 * mbh, 4 * mbw), np.int8), np.zeros((4 * mbh, 4 * mbw, 2), np.int8)
        self.resid, self.mv2 = np.zeros(count, np.int32), np.zeros(count, np.int32)
        self.plane = np.zeros((16 * mbh, 16 * mbw) if plane else (0, 0), np.int16)
        self.ipred = np.zeros((count, 16) if details else (0, 16), np.int8)
        self.rbsp, self.ctx = np.zeros(1 << 16, np.uint8), np.zeros(1024, np.int16)

    def frame(self, data, slices, params):
        """Read the slices [(start, end)] of one frame; returns the number of macroblocks read."""
        self.mbi[:] = self.blank  # a frame of skipped macroblocks without motion, no macroblock read yet
        self.nz.fill(0), self.mv.fill(0), self.ref.fill(0), self.mvd.fill(0), self.resid.fill(0), self.mv2.fill(0)
        if self.plane.shape[0]:
            self.plane.fill(0)
        done = 0
        for number, (start, end) in enumerate(slices, 1):
            if end - start + 16 > len(self.rbsp):
                self.rbsp = np.zeros(2 * (end - start) + 16, np.uint8)
            code = decode_slice(data, start, end, params, number, self.mbi, self.nz, self.mv, self.ref, self.mvd, self.resid, self.mv2, self.plane, self.ipred, self.rbsp, self.ctx, TOKENS)
            if code < 0:
                raise ValueError(f"codec pruning: H.264 stream not read ({ERRORS.get(int(code), code)})")
            done += code
        if done != self.mbw * self.mbh:
            raise ValueError(f"codec pruning: H.264 frame of {done} macroblocks, {self.mbw * self.mbh} expected")
        return done


def read(stream, plane=False, details=False):
    """Read a whole stream. Returns a dict of arrays per frame and macroblock [T, rows, columns]: `kind` (K_* values),
    `residual` (sum of |luma residual|), `mv2` (largest squared motion vector length in whole pixels, components cut
    toward zero; 0 for skipped and intra macroblocks), `qp`; with `details` also `type`, `cbp`, `t8`, `ipred` [T, rows, columns, 16], `mv` [T, 4 rows, 4 columns, 2]
    and `ref`; with `plane` the luma residual `plane` [T, height, width]."""
    data, starts, ends = split_nals(stream)
    sps = pps = params = work = None
    frames, slices, out = [], [], {}
    for start, end in zip(starts.tolist(), ends.tolist()):
        kind = int(data[start]) & 31
        if kind == 7:
            sps = parse_sps(bytes(data[start:end]))
        elif kind == 8:
            pps = parse_pps(bytes(data[start:end]))
            params = parameters(sps, pps)
        elif kind in (1, 5):
            if data[start + 1] & 0x80 and slices:  # first_mb_in_slice 0: a new picture
                frames.append(slices)
                slices = []
            slices.append((start, end))
        else:
            _refuse(kind in (2, 3, 4, 20, 21), f"NAL unit type {kind}")
    if slices:
        frames.append(slices)
    _refuse(params is None, "no parameter sets")
    work = Work(sps["mbw"], sps["mbh"], plane, details)
    shape = (len(frames), sps["mbh"], sps["mbw"])
    out = {"kind": np.empty(shape, np.uint8), "residual": np.empty(shape, np.int32), "mv2": np.empty(shape, np.int32), "qp": np.empty(shape, np.int8)}
    if details:
        out.update(type=np.empty(shape, np.int16), cbp=np.empty(shape, np.uint8), t8=np.empty(shape, np.uint8), ipred=np.empty(shape + (16,), np.int8),
                   mv=np.empty((len(frames), 4 * sps["mbh"], 4 * sps["mbw"], 2), np.int16), ref=np.empty((len(frames), 4 * sps["mbh"], 4 * sps["mbw"]), np.int8))
    if plane:
        out["plane"] = np.empty((len(frames), 16 * sps["mbh"], 16 * sps["mbw"]), np.int16)
    for t, slices in enumerate(frames):
        work.frame(data, slices, params)
        grid = shape[1:]
        out["kind"][t], out["qp"][t] = work.mbi[:, M_KIND].reshape(grid), work.mbi[:, M_QP].reshape(grid)
        out["residual"][t], out["mv2"][t] = work.resid.reshape(grid), work.mv2.reshape(grid)
        if details:
            out["type"][t], out["cbp"][t], out["t8"][t] = work.mbi[:, M_TYPE].reshape(grid), work.mbi[:, M_CBP].reshape(grid), work.mbi[:, M_T8].reshape(grid)
            out["ipred"][t], out["mv"][t], out["ref"][t] = work.ipred.reshape(grid + (16,)), work.mv, work.ref
        if plane:
            out["plane"][t] = work.plane
    out["sps"], out["pps"] = sps, pps
    return out
