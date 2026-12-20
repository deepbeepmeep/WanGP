# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Read a quantized prefix and the live rows as one sequence, directly in the attention kernel's layout.

The prefix may be a slice of the heads or broadcast from one batch item. A tile can straddle the join.
SageGP uses HND keys, SageAttention 2 uses NHD, SageAttention 1 uses flattened rows and block-major scales.
The per-channel FP8 permutation follows SageAttention 2 (https://github.com/thu-ml/SageAttention, Apache-2.0).
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .bf16_bits import bf16_bits_to_fp32, fp32_to_bf16_bits
from shared.llm_engines.lmgp.layers.kv_formats import record_format
from .sage2_sm120 import scaled_e4m3
from .triton_tuner import LaunchTuner
from .kv_format_triton import READER_ID, load_tile

_TUNER = LaunchTuner("wan2gp_kv_join", 4, "Attention", graph_timing=True)
_ARGS = ["P", "N", "H", "D0", "D1", "S0", "S1", "X0", "X1", "X2"]
SAGEGP, WARP, THREAD, BLOCK, SAGE1 = range(5)


@triton.jit
def _round(x, TYPE: tl.constexpr):
    if TYPE == tl.int16:
        return bf16_bits_to_fp32(fp32_to_bf16_bits(x))
    return x.to(TYPE).to(tl.float32)


@triton.jit
def _read(DATA, SCALES, X, row, h, b, P, N, D0, D1, S0, S1, X0, X1, X2,
          D: tl.constexpr, R: tl.constexpr, LOAD: tl.constexpr):
    valid = (row < P)[:, None]
    c = tl.arange(0, D)
    cache = load_tile(LOAD, DATA + b * D0 + row[:, None] * D1, SCALES + b * S0 + row[:, None] * S1, None, h, valid, D, R)
    cache = _round(cache, X.dtype.element_ty)
    tail = tl.load(X + b * X0 + (row[:, None] - P) * X1 + h * X2 + c[None, :], ((row >= P) & (row < N))[:, None], 0)
    live = bf16_bits_to_fp32(tail) if X.dtype.element_ty == tl.int16 else tail.to(tl.float32)
    return tl.where(valid, cache, live)


@triton.jit
def _key_rows(DATA, SCALES, X, ROPE, BIAS, row, h, b, P, N, D0, D1, S0, S1, X0, X1, X2,
              D: tl.constexpr, R: tl.constexpr, LOAD: tl.constexpr):
    x = _read(DATA, SCALES, X, row, h, b, P, N, D0, D1, S0, S1, X0, X1, X2, D, R, LOAD)
    if ROPE is not None:
        a, z = tl.split(tl.permute(tl.reshape(x, (R, 2, D // 2)), 0, 2, 1))
        phase = tl.load(ROPE + row[:, None] * D + tl.arange(0, D)[None, :], (row < P)[:, None], 0.)
        co, si = tl.split(tl.reshape(phase, (R, D // 2, 2)))
        left = libdevice.add_rn(libdevice.mul_rn(a, co), libdevice.mul_rn(-z, si))
        right = libdevice.add_rn(libdevice.mul_rn(z, co), libdevice.mul_rn(a, si))
        rotated = tl.reshape(tl.permute(tl.join(left, right), 0, 2, 1), (R, D))
        rotated = _round(rotated, X.dtype.element_ty)
        if BIAS is not None:
            bias = tl.load(BIAS + tl.arange(0, D))
            y = bf16_bits_to_fp32(bias) if X.dtype.element_ty == tl.int16 else bias.to(tl.float32)
            rotated = _round(rotated + y[None, :], X.dtype.element_ty)
        x = tl.where((row < P)[:, None], rotated, x)
    return x


@triton.jit(do_not_specialize=_ARGS, do_not_specialize_on_alignment=["SCALES"])
def _stats(DATA, SCALES, X, ROPE, BIAS, OUT, P, N, H, D0, D1, S0, S1, X0, X1, X2,
           D: tl.constexpr, R: tl.constexpr, LOAD: tl.constexpr, KEY: tl.constexpr):
    i, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = i * R + tl.arange(0, R)
    if KEY:
        x = _key_rows(DATA, SCALES, X, ROPE, BIAS, row, h, b, P, N, D0, D1, S0, S1, X0, X1, X2, D, R, LOAD)
        part = tl.sum(x, 0)
    else:
        x = _read(DATA, SCALES, X, row, h, b, P, N, D0, D1, S0, S1, X0, X1, X2, D, R, LOAD)
        part = tl.max(tl.abs(x), 0)
    tl.store(OUT + ((b * H + h) * tl.cdiv(N, R) + i) * D + tl.arange(0, D), part)


@triton.jit(do_not_specialize=["N", "COUNT"])
def _reduce(PART, OUT, N, COUNT, D: tl.constexpr, KEY: tl.constexpr, TYPE: tl.constexpr):
    h = tl.program_id(1)
    c = tl.program_id(0) * 32 + tl.arange(0, 32)
    acc = tl.full((32, 32), 0., tl.float32)
    for start in range(0, COUNT, 32):
        i = start + tl.arange(0, 32)
        part = tl.load(PART + (h * COUNT + i[:, None]) * D + c[None, :], i[:, None] < COUNT, 0.)
        if KEY:
            acc += part
        else:
            acc = tl.maximum(acc, part)
    if KEY:
        y = tl.div_rn(tl.sum(acc, 0), N.to(tl.float32))
        if TYPE != tl.int16:
            y = _round(y, TYPE)
    else:
        y = tl.max(acc, 0)
    tl.store(OUT + h * D + c, y)


@triton.jit
def _store_key(x, MEAN, OUT, SCALE, row, i, h, b, N, H, D: tl.constexpr, LAYOUT: tl.constexpr, TYPE: tl.constexpr):
    c = tl.arange(0, D)
    x -= tl.load(MEAN + (b * H + h) * D + c)[None, :]
    if LAYOUT >= 2 and TYPE != tl.int16:
        x = _round(x, TYPE)
    if LAYOUT != 4 or TYPE != tl.int16:
        x = tl.where((row < N)[:, None], x, 0.)
    peak = tl.max(tl.abs(x))
    if LAYOUT == 0:
        scale = tl.maximum(peak / 127., 1.e-30)
        codes = libdevice.rint(x / scale)
    elif LAYOUT == 1:
        peak = tl.maximum(peak, 1.e-7)
        scale = peak / 127.
        codes = libdevice.rint(x * (127. / peak))
    else:
        # The per-thread Sage2 quantizer contracts its reciprocal multiply and
        # epsilon addition. Match it even when rotation disables FP contraction.
        scale = tl.fma(peak, 1. / 127., 1.e-7) if LAYOUT == 2 else peak / 127.
        y = x / tl.where(scale > 0., scale, 1.)
        codes = y + tl.where(y >= 0., 0.5, -0.5)
    pos = (b * H + h) * N + row if LAYOUT == 0 else (b * N + row) * H + h
    tl.store(OUT + pos[:, None] * D + c[None, :], codes.to(tl.int8), (row < N)[:, None])
    blocks = tl.cdiv(N, 64) * (4 if LAYOUT == 2 else 1)
    offset = (b * blocks + i) * H + h if LAYOUT == 4 else (b * H + h) * blocks + i
    tl.store(SCALE + offset, scale)


@triton.jit
def _store_fp8(x, PEAK, OUT, SCALE, row, h, b, N, H, D: tl.constexpr, HND: tl.constexpr, TYPE: tl.constexpr):
    c = tl.arange(0, D)
    amax = tl.load(PEAK + (b * H + h) * D + c)
    if tl.program_id(0) == 0:
        tl.store(SCALE + (b * H + h) * D + c, amax / 2.25)
    fp8 = scaled_e4m3(x, amax, TYPE == tl.bfloat16)
    pad = tl.cdiv(N, 64) * 64
    index = (b * H + h) * D + c if HND else (b * D + c) * H + h
    tl.store(OUT + index[:, None] * pad + row[None, :], tl.trans(fp8), row[None, :] < pad)


@triton.jit(do_not_specialize=_ARGS, do_not_specialize_on_alignment=["SCALES"])
def _keys(DATA, SCALES, X, ROPE, BIAS, MEAN, OUT, SCALE, P, N, H, D0, D1, S0, S1, X0, X1, X2,
          D: tl.constexpr, LOAD: tl.constexpr, LAYOUT: tl.constexpr):
    i, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    if LAYOUT == 2:  # Sage2 SM89. Each of four scales covers one pair of every eight rows.
        r = tl.arange(0, 16)
        row = i // 4 * 64 + i % 4 * 2 + r // 2 * 8 + r % 2
        x = _key_rows(DATA, SCALES, X, ROPE, BIAS, row, h, b, P, N, D0, D1, S0, S1, X0, X1, X2, D, 16, LOAD)
    else:
        row = i * 64 + tl.arange(0, 64)
        x = _key_rows(DATA, SCALES, X, ROPE, BIAS, row, h, b, P, N, D0, D1, S0, S1, X0, X1, X2, D, 64, LOAD)
    _store_key(x, MEAN, OUT, SCALE, row, i, h, b, N, H, D, LAYOUT, X.dtype.element_ty)


@triton.jit(do_not_specialize=_ARGS, do_not_specialize_on_alignment=["SCALES"])
def _values(DATA, SCALES, X, PEAK, OUT, SCALE, P, N, H, D0, D1, S0, S1, X0, X1, X2,
            D: tl.constexpr, R: tl.constexpr, LOAD: tl.constexpr, FP8: tl.constexpr, HND: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    h, b = tl.program_id(1), tl.program_id(2)
    c = tl.arange(0, D)
    if FP8:
        src = row // 16 * 16 + row % 4 // 2 * 8 + row % 16 // 4 * 2 + row % 2
        x = _read(DATA, SCALES, X, src, h, b, P, N, D0, D1, S0, S1, X0, X1, X2, D, R, LOAD)
        _store_fp8(x, PEAK, OUT, SCALE, row, h, b, N, H, D, HND, X.dtype.element_ty)
    else:
        x = _read(DATA, SCALES, X, row, h, b, P, N, D0, D1, S0, S1, X0, X1, X2, D, R, LOAD)
        value = fp32_to_bf16_bits(x) if OUT.dtype.element_ty == tl.int16 else x
        tl.store(OUT + ((b * N + row[:, None]) * H + h) * D + c[None, :], value, row[:, None] < N)


def supported(data, scales, x):
    if x.ndim != 4 or data.ndim != 4 or scales.ndim != 4 or data.device != x.device:
        return False
    try:
        fmt = record_format(data, x.size(-1))
    except ValueError:
        return False
    b, t, h, d = x.shape
    p = data.size(1)
    return (d in (64, 128) and 0 < b and 0 < h and b * h <= 65535 and p > 0 and data.size(0) in (1, b)
            and data.size(2) == h and fmt.supports(data, scales, d)
            and all(a.stride(-1) == 1 and a.stride(2) == a.size(-1) for a in (data, scales))
            and b * (p + t + 64) * h * d < 2**31
            and all(all(s >= 0 for s in a.stride()) and sum((n - 1) * s for n, s in zip(a.shape, a.stride())) < 2**31 for a in (data, scales, x)))


def _inputs(data, scales, x, bits):
    b, t, h, d = x.shape
    p = data.size(1)
    src = x.view(torch.int16) if bits else x
    return (data, scales, src), (p, p + t, h, data.stride(0) if data.size(0) > 1 else 0, data.stride(1),
                                scales.stride(0) if scales.size(0) > 1 else 0, scales.stride(1), *src.stride()[:3])


def _stats_for(inputs, args, b, d, key, rope, bias, load):
    _, n, h = args[:3]
    rows = 32 if rope is not None else 64
    count = triton.cdiv(n, rows)
    partial = torch.empty((b, h, count, d), device=inputs[0].device, dtype=torch.float32)
    result = torch.empty((b, h, d), device=inputs[0].device, dtype=torch.float32)
    def launch(blocks, config):
        _stats[(blocks, h, b)](*inputs, rope, bias, partial, *args, d, rows, load, key,
                               num_warps=config[0], enable_fp_fusion=False)

    # Tune into a bounded slice of the new scratch buffer, then fill it completely. The source is always borrowed.
    variant = f"{inputs[2].dtype}|{d}|{load}|{int(key)}|{int(rope is not None)}|{int(bias is not None)}"
    config = _TUNER.config("stats", variant, partial.device, ((4,), (8,)),
                           lambda: lambda config: launch(min(count, 4096 // rows), config), True)
    launch(count, config)
    dtype = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.int16: tl.int16}[inputs[2].dtype]
    _reduce[(d // 32, b * h)](partial, result, n, count, d, key, dtype, num_warps=1)
    return result


def pack_k(data, scales, x, layout, rope=None, bias=None, *, bits=False, shared_mean=False):
    """Packed keys and the shared smoothing mean. The INT8 scale covers the join even on a partial block."""
    b, _, h, d = x.shape
    inputs, args = _inputs(data, scales, x, bits)
    n = args[1]
    load = READER_ID[record_format(data, d).load_tile]
    if bits and bias is not None:
        bias = bias.view(torch.int16)
    mean = _stats_for(inputs, args, b, d, True, rope, bias, load)
    if bits and shared_mean:
        # Sage1's ordinary Turing path subtracts an FP32 mean. Two LSE passes use the BF16-rounded prefix mean.
        mean = mean.to(x.dtype).float()
    shape = (b, h, n, d) if layout == SAGEGP else (b, n, h, d)
    out = torch.empty(shape, dtype=torch.int8, device=x.device)
    blocks = triton.cdiv(n, 64) * (4 if layout == THREAD else 1)
    scale = torch.empty((b * blocks, h) if layout == SAGE1 else (b, h, blocks), dtype=torch.float32, device=x.device)

    def launch(count, config):
        _keys[(count, h, b)](*inputs, rope, bias, mean, out, scale, *args, d, load, layout,
                             num_warps=config[0], enable_fp_fusion=False)

    choices = ((2,), (4,)) if layout == THREAD else ((4,), (8,))
    variant = f"{inputs[2].dtype}|{d}|{load}|{layout}|{int(rope is not None)}|{int(bias is not None)}"
    config = _TUNER.config("pack_k", variant, x.device, choices,
                           lambda: lambda config: launch(min(blocks, 256 if layout == THREAD else 64), config), True)
    launch(blocks, config)
    return out, scale, mean


def pack_v(data, scales, x, *, fp8=False, hnd=False, bits=False, dtype=None):
    """Direct Q4/Q8 to E4M3, or merge to a 16-bit layout including the Sage1 and Sage2 FP16 conversion."""
    b, _, h, d = x.shape
    inputs, args = _inputs(data, scales, x, bits)
    n = args[1]
    load = READER_ID[record_format(data, d).load_tile]
    if fp8:
        peak = _stats_for(inputs, args, b, d, False, None, None, load)
        scale = torch.empty_like(peak)
        pad = triton.cdiv(n, 64) * 64
        shape = (b, h, d, pad) if hnd else (b, d, h, pad)
        out = torch.empty(shape, dtype=torch.float8_e4m3fn, device=x.device)
    else:
        peak = scale = None
        pad = n
        out = torch.empty((b, n, h, d), dtype=dtype or x.dtype, device=x.device)
    dest = out.view(torch.int16) if bits and out.dtype == torch.bfloat16 else out

    def launch(count, target, target_scale, config):
        rows, warps = config
        _values[(triton.cdiv(count, rows), h, b)](*inputs, peak, target, target_scale, *args, d, rows, load, fp8, hnd, num_warps=warps)

    def scratch():
        # Bound the grid, preserving the real permutation and strides. Only the new output buffers are written.
        return lambda config: launch(min(pad, 4096), dest, scale, config)

    variant = f"{inputs[2].dtype}|{dest.dtype}|{d}|{load}|{int(hnd)}"
    config = _TUNER.config("pack_v", variant, x.device, ((32, 4), (16, 2), (64, 4), (32, 2)), scratch, True)
    launch(pad, dest, scale, config)
    return out, scale, None


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
