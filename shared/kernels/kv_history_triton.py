# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Join rolling K/V banks directly into attention order. The 16-bit join reads one source per program.

The main bank can wrap after a fixed prefix. A second bank can precede the window or
sit between two live ranges. Rotate in logical order, after rounding cached lanes.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .triton_tuner import LaunchTuner
from .bf16_bits import bits_view, to_float, convert
from .kv_format_triton import raw, READER_ID, load_tile
from shared.llm_engines.lmgp.layers.kv_formats import record_format
from .kv_join_triton import BLOCK, SAGEGP, SAGE1, THREAD, WARP, _reduce, _round, _store_fp8, _store_key
from .token_mean import MIN_BYTES as MEAN_MIN_BYTES, _round_to_odd_fp32

_TUNER = LaunchTuner("wan2gp_kv_history", 7, "Attention", graph_timing=True)
_RUNTIME = ["P", "T", "H", "A", "B", "O0", "O1", "O2", "S", "INSERT", "DT", "ST", "XT", "XH", "LO", "HI", "STEP"]


@triton.jit
def _bank(DATA, SCALE, MINIMUM, base, valid, D: tl.constexpr, R: tl.constexpr, TYPE: tl.constexpr, LOAD: tl.constexpr):
    x = load_tile(LOAD, DATA, SCALE, MINIMUM, base[:, None], valid[:, None], D, R)
    if SCALE is None:
        return x
    return _round(x, TYPE)


# Triton 3.2 on Turing has no tl.gather. SolarWM swaps the first two 48-lane
# ranges and leaves the last 32 untouched. Permute register groups, never spill
# the whole history to a separate tensor.
@triton.jit
def _halves(x, R: tl.constexpr, W: tl.constexpr):
    return tl.split(tl.permute(tl.reshape(x, (R, 2, W)), 0, 2, 1))


@triton.jit
def _concat(a, b, R: tl.constexpr, W: tl.constexpr):
    return tl.reshape(tl.permute(tl.join(a, b), 0, 2, 1), (R, W))


@triton.jit
def _swap48(x, R: tl.constexpr):
    a, b = _halves(x, R, 64)
    ab, cd = _halves(a, R, 32)
    ef, gh = _halves(b, R, 32)
    a0, a1 = _halves(ab, R, 16)
    a2, a3 = _halves(cd, R, 16)
    a4, a5 = _halves(ef, R, 16)
    first = _concat(_concat(a3, a4, R, 32), _concat(a5, a0, R, 32), R, 64)
    second = _concat(_concat(a1, a2, R, 32), gh, R, 64)
    return _concat(first, second, R, 128)


if hasattr(tl, "gather"):
    @triton.jit
    def _partial_partner(x, R: tl.constexpr):
        c = tl.arange(0, 128)
        partner = tl.where(c < 48, c + 48, c - 48)
        return tl.gather(x, tl.broadcast_to(partner[None, :], (R, 128)), 1)
else:
    _partial_partner = _swap48


@triton.jit
def _rotate(x, ROPE, row, LO, HI, D: tl.constexpr, R: tl.constexpr, PAIRS: tl.constexpr, INTERLEAVED: tl.constexpr):
    valid = (row >= LO) & (row < HI)
    c = tl.arange(0, D)
    if INTERLEAVED:
        a, b = tl.split(tl.reshape(x, (R, D // 2, 2)))
        angle = to_float(tl.load(ROPE + (row[:, None] - LO) * D + c[None, :], valid[:, None], 0.))
        co, si = tl.split(tl.reshape(angle, (R, D // 2, 2)))
        left = libdevice.add_rn(libdevice.mul_rn(a, co), libdevice.mul_rn(-b, si))
        right = libdevice.add_rn(libdevice.mul_rn(b, co), libdevice.mul_rn(a, si))
        return tl.where(valid[:, None], tl.reshape(tl.join(left, right), (R, D)), x)
    elif PAIRS == D // 2:
        a, b = tl.split(tl.permute(tl.reshape(x, (R, 2, D // 2)), 0, 2, 1))
        angle = to_float(tl.load(ROPE + (row[:, None] - LO) * D + c[None, :], valid[:, None], 0.))
        co, si = tl.split(tl.reshape(angle, (R, D // 2, 2)))
        left = libdevice.add_rn(libdevice.mul_rn(a, co), libdevice.mul_rn(-b, si))
        right = libdevice.add_rn(libdevice.mul_rn(b, co), libdevice.mul_rn(a, si))
        rotated = tl.reshape(tl.permute(tl.join(left, right), 0, 2, 1), (R, D))
        return tl.where(valid[:, None], rotated, x)
    else:
        # Only the first 2 * PAIRS lanes rotate. Preserve the camera lanes, even on a partial tile.
        first = c < PAIRS
        tl.static_assert(D == 128 and PAIRS == 48)
        other = _partial_partner(x, R)
        angle = ROPE + (row[:, None] - LO) * (2 * PAIRS) + tl.where(first, c, c - PAIRS)[None, :] * 2
        mask = valid[:, None] & (c[None, :] < 2 * PAIRS)
        co = to_float(tl.load(angle, mask, 0.))
        si = to_float(tl.load(angle + 1, mask, 0.))
        a, b = x * co, other * si  # Unfused FP32 ops like torch, retaining subnormals in the split-half path.
        return tl.where(mask, tl.where(first[None, :], a - b, a + b), x)


@triton.jit
def _physical(r, P, A, B, O0, O1, O2, ORIGIN):
    if ORIGIN is None:
        return r + tl.where(r < A, O0, tl.where(r < B, O1, O2))
    elif A is None:
        pos = r + tl.load(ORIGIN).to(tl.int32)
        return tl.where(pos >= P, pos - P, pos)
    else:
        # In a dynamic full-bank read A is the fixed prefix length.
        pos = r + tl.load(ORIGIN).to(tl.int32) - A
        return tl.where(r < A, r, tl.where(pos >= P, pos - P + A, pos))


@triton.jit(do_not_specialize=_RUNTIME, do_not_specialize_on_alignment=_RUNTIME + ["SCALE", "EXTRA_SCALE", "MINIMUM", "SIDE_MINIMUM"])
def _join(DATA, SCALE, X, EXTRA, EXTRA_SCALE, ROPE, OUT, P, T, H, A, B, O0, O1, O2, S, INSERT, DT, ST, XT, XH, LO, HI, COUNTER, STEP, ORIGIN,
          D: tl.constexpr, R: tl.constexpr, PAIRS: tl.constexpr, INTERLEAVED: tl.constexpr,
          MINIMUM, SIDE_MINIMUM, LOAD: tl.constexpr, SIDE_LOAD: tl.constexpr):
    h = tl.program_id(0)
    i, source_head = tl.program_id(1), h if COUNTER is None else h + tl.load(COUNTER).to(tl.int32) * STEP
    c = tl.arange(0, D)
    if i < tl.cdiv(P, R):
        r = i * R + tl.arange(0, R)
        physical = _physical(r, P, A, B, O0, O1, O2, ORIGIN)
        valid = r < P
        x = _bank(DATA, SCALE, MINIMUM, physical * DT + source_head, valid, D, R, X.dtype.element_ty, LOAD)
        row = r + tl.where(INSERT == 0, S, 0)
    else:
        j = i - tl.cdiv(P, R)
        if j < tl.cdiv(T, R):
            r = j * R + tl.arange(0, R)
            valid = r < T
            x = to_float(tl.load(X + r[:, None] * XT + h * XH + c[None, :], valid[:, None], 0))
            row = r + P + tl.where(r >= INSERT - P, S, 0)
        else:
            r = (j - tl.cdiv(T, R)) * R + tl.arange(0, R)
            valid = r < S
            x = _bank(EXTRA, EXTRA_SCALE, SIDE_MINIMUM, r * ST + source_head, valid, D, R, X.dtype.element_ty, SIDE_LOAD)
            row = r + INSERT
    if ROPE is not None:
        x = _rotate(x, ROPE, row, LO, HI, D, R, PAIRS, INTERLEAVED)
    tl.store(OUT + (row[:, None] * H + h) * D + c[None, :], convert(x, OUT), valid[:, None])


# Early returns keep the fast tile's registers local on modern Triton. The
# 3.2 lowering of a dynamic branch returning a tensor aborts the compiler.
_EARLY_RETURN = tl.constexpr(hasattr(tl, "gather"))


# Read the logical 64-row Sage tile, which may straddle any join. Keep the common case
# (tile entirely in the ring) uniform, including across a wrap. Selecting pointers per
# lane for every tile loses the vector loads. All offsets are in rows, independent of D.
@triton.jit
def _ordered(DATA, SCALE, X, EXTRA, EXTRA_SCALE, row, h, head, P, T, A, B, O0, O1, O2, S, INSERT, ORIGIN,
             DT, ST, XT, XH, D: tl.constexpr, R: tl.constexpr, MINIMUM, SIDE_MINIMUM, LOAD: tl.constexpr, SIDE_LOAD: tl.constexpr):
    start = tl.where(INSERT == 0, S, 0)
    r = row - start
    physical = _physical(r, P, A, B, O0, O1, O2, ORIGIN)
    tile = (tl.program_id(0) * R // 64) * 64
    full = (tile >= start) & (tile + 64 <= start + P)
    if _EARLY_RETURN:
        if full:
            return _bank(DATA, SCALE, MINIMUM, physical * DT + head, tl.full((R,), True, tl.int1), D, R, X.dtype.element_ty, LOAD)
        if ORIGIN is not None:
            # The fixed reference and the live suffix also occupy whole tiles.
            # Only tiles crossing a boundary need all three masked readers.
            if (tile >= INSERT) & (tile + 64 <= INSERT + S):
                return _bank(EXTRA, EXTRA_SCALE, SIDE_MINIMUM, (row - INSERT) * ST + head,
                             tl.full((R,), True, tl.int1), D, R, X.dtype.element_ty, SIDE_LOAD)
            if (tile >= P + S) & (tile >= INSERT + S) & (tile + 64 <= P + S + T):
                live = row - P - S
                return to_float(tl.load(X + live[:, None] * XT + h * XH + tl.arange(0, D)[None, :]))
    if not _EARLY_RETURN and full:
        result = _bank(DATA, SCALE, MINIMUM, physical * DT + head, tl.full((R,), True, tl.int1), D, R, X.dtype.element_ty, LOAD)
    else:
        main = (r >= 0) & (r < P)
        side = (row >= INSERT) & (row < INSERT + S)
        live = row - P - tl.where(row >= INSERT + S, S, 0)
        x = _bank(DATA, SCALE, MINIMUM, physical * DT + head, main, D, R, X.dtype.element_ty, LOAD)
        y = _bank(EXTRA, EXTRA_SCALE, SIDE_MINIMUM, (row - INSERT) * ST + head, side, D, R, X.dtype.element_ty, SIDE_LOAD)
        z = to_float(tl.load(X + live[:, None] * XT + h * XH + tl.arange(0, D)[None, :],
                    (~main & ~side & (live >= 0) & (live < T))[:, None], 0.))
        result = tl.where(main[:, None], x, tl.where(side[:, None], y, z))
    return result


@triton.jit(do_not_specialize=_RUNTIME, do_not_specialize_on_alignment=_RUNTIME + ["SCALE", "EXTRA_SCALE", "MINIMUM", "SIDE_MINIMUM"])
def _pack(DATA, SCALE, X, EXTRA, EXTRA_SCALE, ROPE, BIAS, STAT, OUT, FACTOR,
          P, T, H, A, B, O0, O1, O2, S, INSERT, DT, ST, XT, XH, LO, HI, COUNTER, STEP, ORIGIN,
          D: tl.constexpr, R: tl.constexpr, PAIRS: tl.constexpr, INTERLEAVED: tl.constexpr,
          KEY: tl.constexpr, LAYOUT: tl.constexpr, MINIMUM, SIDE_MINIMUM, LOAD: tl.constexpr, SIDE_LOAD: tl.constexpr,
          SKIP_PREFIX: tl.constexpr):
    i, h = tl.program_id(0), tl.program_id(1)
    head = h if COUNTER is None else h + tl.load(COUNTER).to(tl.int32) * STEP
    n = P + T + S
    row = i * R + tl.arange(0, R)
    if STAT is not None and (KEY and LAYOUT == 2):
        # Per-thread K scales cover two rows out of every eight in a 64-row tile.
        r = tl.arange(0, R)
        src = i // 4 * 64 + i % 4 * 2 + r // 2 * 8 + r % 2
    elif STAT is not None and not KEY:
        src = row // 16 * 16 + row % 4 // 2 * 8 + row % 16 // 4 * 2 + row % 2
    else:
        src = row
    x = _ordered(DATA, SCALE, X, EXTRA, EXTRA_SCALE, src, h, head, P, T, A, B, O0, O1, O2, S, INSERT, ORIGIN,
                 DT, ST, XT, XH, D, R, MINIMUM, SIDE_MINIMUM, LOAD, SIDE_LOAD)
    if ROPE is not None:
        if SKIP_PREFIX and _EARLY_RETURN:
            # Per-warp K and its statistics both read contiguous tiles. The
            # fixed prefix already has its rotation. Mask just the mixed tile.
            if (i + 1) * R > LO:
                x = _rotate(x, ROPE, src, LO, HI, D, R, PAIRS, INTERLEAVED)
        else:
            x = _rotate(x, ROPE, src, LO, HI, D, R, PAIRS, INTERLEAVED)
        # Match the 16-bit intermediate before adding the optional identity embedding.
        x = _round(x, X.dtype.element_ty)
        if BIAS is not None:
            bias = to_float(tl.load(BIAS + tl.arange(0, D)))
            x = tl.where(((src >= LO) & (src < HI))[:, None], _round(x + bias[None, :], X.dtype.element_ty), x)
    if STAT is None:
        if KEY:
            # Keep the low bits when BF16 terms of very different magnitude cancel.
            # The coarse sum is exact in FP32 up to 32768 per tile. Add its small
            # remainder in FP64 once per channel, not once per input element.
            hi = libdevice.rint(x * 512.) * (1. / 512.)
            partial = tl.sum(hi, 0).to(tl.float64) + tl.sum(x - hi, 0).to(tl.float64)
        else:
            partial = tl.max(tl.abs(x), 0)
        tl.store(OUT + (h * tl.cdiv(n, R) + i) * D + tl.arange(0, D), partial)
    elif KEY:
        _store_key(x, STAT, OUT, FACTOR, src, i, h, 0, n, H, D, LAYOUT, X.dtype.element_ty)
    else:
        _store_fp8(x, STAT, OUT, FACTOR, row, h, 0, n, H, D, LAYOUT == 0, X.dtype.element_ty)


@triton.jit(do_not_specialize=["N", "COUNT"], do_not_specialize_on_alignment=["N", "COUNT"])
def _center(PART, OUT, N, COUNT, D: tl.constexpr, TYPE: tl.constexpr):
    h = tl.program_id(1)
    c = tl.program_id(0) * 16 + tl.arange(0, 16)
    total = tl.full((32, 16), 0., tl.float64)
    for start in range(0, COUNT, 32):
        i = start + tl.arange(0, 32)
        total += tl.load(PART + (h * COUNT + i[:, None]) * D + c[None, :], i[:, None] < COUNT, 0.)
    mean = tl.sum(total, 0) / N.to(tl.float64)
    value = mean.to(tl.float32) if TYPE == tl.float32 else _round(_round_to_odd_fp32(mean), TYPE)
    tl.store(OUT + h * D + c, value)


def _packed(sources, bias, args, shape, variant, formats, shared_mean, key, layout, skip_prefix):
    _, _, x, _, _, rope = sources
    n, h, d, pairs, interleaved = shape
    # The tile selection is independent of T and the split head count.
    rows = 32 if rope is not None else 64
    count = triton.cdiv(n, rows)
    partial = torch.empty((h, count, d), device=x.device, dtype=torch.float64 if key else torch.float32)
    stat = torch.empty((1, h, d), device=x.device, dtype=torch.float32)
    kind = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16
    if x.dtype == torch.int16:
        kind = tl.int16 if shared_mean else tl.float32
    variant += f"|{'split_sum' if key else 'amax'}|{int(bias is not None)}"

    def run(label, which, blocks, configs, stats, out, scales):
        def launch(limit, cfg):
            r, warps = cfg
            size = triton.cdiv(blocks, r) if not key and stats is not None else blocks
            if limit:
                size = min(size, 4096 // r)
            _pack[(size, h)](*sources, bias, stats, out, scales, *args, d, r, pairs, interleaved, key, which, *formats, skip_prefix,
                             num_warps=warps, enable_fp_fusion=False)

        tuning_key = variant + f"|{which}"
        if label == "stats" and key and interleaved and d == 128:
            # With 32 rows, two warps keep more of the rotary reduction
            # within each thread. Keep the same tile and split-sum order.
            configs = (*configs, (rows, 2))
            tuning_key += "|two_warp_stats"
        cfg = _TUNER.config(label, tuning_key, x.device, configs, lambda: lambda config: launch(True, config), True)
        launch(False, cfg)

    run("stats", -1, count, ((rows, 4), (rows, 8)), None, partial, None)
    if key:
        _center[(d // 16, h)](partial, stat, n, count, d, kind, num_warps=1)
    else:
        _reduce[(d // 32, h)](partial, stat, n, count, d, False, kind, num_warps=1)
    del partial
    if key:
        tiles = triton.cdiv(n, 64) * (4 if layout == THREAD else 1)
        out = torch.empty((1, h, n, d) if layout == SAGEGP else (1, n, h, d), device=x.device, dtype=torch.int8)
        scale = torch.empty((tiles, h) if layout == SAGE1 else (1, h, tiles), device=x.device, dtype=torch.float32)
        choices = ((16, 2), (16, 4)) if layout == THREAD else ((64, 4), (64, 8))
        run("key", layout, tiles, choices, stat, out, scale)
        return out, scale, stat
    pad = triton.cdiv(n, 64) * 64
    out = torch.empty((1, h, d, pad) if layout == SAGEGP else (1, d, h, pad), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty_like(stat)
    run("value", layout, pad, ((32, 4), (16, 2), (64, 4), (32, 2)), stat, out, scale)
    return out, scale, None


def _reader(record, x, heads):
    if len(record) not in (2, 3):
        return None
    data, scale = record[:2]
    minimum = record[2] if len(record) == 3 else None
    d = x.size(-1)
    if (data.ndim != 3 or data.size(1) < heads.stop or data.device != x.device
            or not data.is_contiguous() or data.numel() >= 2**31):
        return None
    if scale is None:
        return raw if minimum is None and data.dtype == x.dtype and data.size(2) == d else None
    try:
        fmt = record_format(data, d, minimum)
    except ValueError:
        return None
    if (fmt.supports(data, scale, d, minimum) and scale.is_contiguous()
            and (minimum is None or minimum.is_contiguous())):
        return fmt.load_tile


def _runs(reads, capacity):
    # Coalesce adjacent frames. The fixed prefix and two sides of a ring take at most three runs.
    offsets, stops = [], []
    length = 0
    for part in reads:
        if part.step not in (None, 1) or not 0 <= part.start <= part.stop <= capacity:
            return None
        if part.start == part.stop:
            continue
        delta = part.start - length
        if offsets and offsets[-1] == delta:
            stops.pop()
        else:
            offsets.append(delta)
        length += part.stop - part.start
        stops.append(length)
    if not length or len(offsets) > 3:
        return None
    return length, *(stops + [length])[:2], *(offsets + [0, 0])[:3]


def join(x, heads, record, reads, rope, rotate, interleaved, extra, insert, at=None, out=None, *, pack=None, bias=None, bits=False, shared_mean=False, v_bits_limit=0, origin=None, fixed=0):
    """One head group. A graph loop advances both banks, and reuses the turn-local current projection and output."""
    if x.ndim != 4 or x.size(0) != 1 or x.stride(-1) != 1 or x.size(3) not in (64, 128):
        return None
    _, t, h, d = x.shape
    if (not h or not t or h > 65535 or heads.stop - heads.start != h or heads.start < 0
            or sum((n - 1) * s for n, s in zip(x.shape, x.stride())) >= 2**31):
        return None
    load = _reader(record, x, heads)
    if load is None:
        return None
    data, scale = record[:2]
    plan = _runs(reads, data.size(0))
    if plan is None:
        return None
    p, a, b, o0, o1, o2 = plan
    if origin is not None and (origin.device != x.device or origin.numel() != 1 or origin.dtype not in (torch.int32, torch.int64)
                               or p != data.size(0) or len(reads) != 1 or o0 != 0 or not 0 <= fixed < p):
        return None
    if origin is not None:
        a = fixed or None
    # A dummy borrowed address for the zero-length extra range. No metadata upload or device-side table.
    side_load = load if extra is None else _reader(extra, x, heads)
    if extra is not None and (side_load is None or not (insert == 0 or p <= insert <= p + t)):
        return None
    side, side_scale = extra[:2] if extra is not None else (data, scale)
    s = side.size(0) if extra is not None else 0
    n = p + t + s
    if (n + 64) * h * d >= 2**31 or n > (65535 - 3) * 16:
        return None
    lo = hi = pairs = 0
    if rope is not None:
        lo, hi, step = rotate.indices(n)
        if (step != 1 or rope.ndim != 5 or rope.device != x.device or not rope.is_contiguous()
                or rope.dtype not in (torch.float32, x.dtype) or rope.shape != (1, hi - lo, 1, rope.size(3), 2)
                or rope.size(3) not in (d // 2, 48) or 2 * rope.size(3) > d
                or (interleaved and 2 * rope.size(3) != d)):
            return None
        pairs = rope.size(3)
    counter, step = None, 0
    if at is not None:
        counter, step, turns = at
        if (counter.device != x.device or counter.numel() != 1 or counter.dtype != torch.int64 or step < 0 or turns < 1
                or heads.stop + step * (turns - 1) > min(data.size(1), side.size(1))):
            return None
    start = heads.start

    def plane(rec):
        return rec[2][:, start:] if len(rec) == 3 and rec[2] is not None else None

    formats = (plane(record), plane(extra if extra is not None else record), READER_ID[load], READER_ID[side_load])
    src = bits_view(x, bits)
    sources = (bits_view(data[:, start:], bits), None if scale is None else scale[:, start:], src,
               bits_view(side[:, start:], bits), None if side_scale is None else side_scale[:, start:],
               None if rope is None else bits_view(rope, bits))
    variant = (f"{src.dtype}|{load.__name__}|{side_load.__name__}|{d}|{getattr(rope, 'dtype', None)}|{pairs}|"
               f"{int(interleaved)}|{int(counter is not None)}|{int(formats[0] is not None)}|{int(formats[1] is not None)}")
    if origin is not None:
        variant += "|ring_fixed" if fixed else "|ring"
    args = (p, t, h, a, b, o0, o1, o2, s, insert, data.size(1), side.size(1), x.stride(1), x.stride(2), lo, hi, counter, step, origin)
    half_value = pack is not None and not pack[0] and pack[1] in (SAGE1, BLOCK)
    if pack is not None and not half_value:
        # Small joins use PyTorch's own mean. Keep its reduction order at BF16 ties.
        if pack[0] and n * h * d * x.element_size() < MEAN_MIN_BYTES:
            return None
        skip_prefix = (pack[0] and pack[1] == WARP and origin is not None and interleaved and lo >= 64
                       and d == 128 and src.dtype == data.dtype == torch.bfloat16)
        if skip_prefix:
            variant += "|rotated_prefix"
        return _packed(sources, None if bias is None else bits_view(bias, bits), args, (n, h, d, pairs, interleaved),
                       variant, formats, shared_mean, *pack, skip_prefix)
    owned = out is None
    if owned:
        fp16 = half_value and not (bits and pack[1] == SAGE1 and n <= v_bits_limit)
        out = x.new_empty((1, n, h, d), dtype=torch.float16 if fp16 else x.dtype)
        if fp16:
            variant += "|fp16_v"
    elif (out.shape != (1, n, h, d) or out.device != x.device or out.dtype != x.dtype or not out.is_contiguous()):
        return None

    def launch(limit, config):
        rows, warps = config
        blocks = triton.cdiv(p, rows) + triton.cdiv(t, rows) + triton.cdiv(s, rows)
        if limit is not None:
            blocks = min(blocks, triton.cdiv(limit, rows))
        _join[(h, blocks)](
            *sources, bits_view(out, bits), *args, d, rows, pairs, interleaved, *formats, num_warps=warps, enable_fp_fusion=False)

    # Never tune on a caller's output. Loop bodies may supply their own storage outside an MMGP graph pool.
    config = _TUNER.config("join", variant, x.device, ((32, 4), (16, 2), (64, 4), (32, 2), (16, 4)),
                           lambda: lambda config: launch(4096, config), owned)
    launch(None, config)
    if not owned:
        torch.autograd.graph.increment_version(out)
    return (out, None, None) if half_value else out


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
