# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Kernels of the attention kit's cached prefixes (shared.attention_kit): q8 / q4_0 keys / values (the LM engines' formats with
FP16 scales per token, head and 32 channels) dequantized through strides into a 16-bit buffer (a head group of a prefix into the joined keys
or values, a prefix of one batch item broadcast to all), and two attentions of the same queries over separate key sets merged in place by
their base-2 log-sum-exp. The dequantization rounds the FP32 product once, as the PyTorch path; the merge computes in FP32 (precise
division) and rounds once. BITS: BF16 tensors passed as int16 views and converted by the bit helpers of bf16_bits.py, for GPUs whose
Triton has no BF16 conversion instructions (compute capability 7.5); same roundings (to nearest even, as PyTorch's casts)."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .bf16_bits import bf16_bits_to_fp32, fp32_to_bf16_bits, bits_view, to_float, convert
from shared.llm_engines.lmgp.layers.kv_formats import FORMATS, record_format
from .dispatch import device_supported
from .triton_tuner import LaunchTuner
from .kv_format_triton import READER_ID, load_tile

_TUNER = LaunchTuner("wan2gp_kv_prefix", 4, "Attention", graph_timing=True)
_TUNE_TOKENS = 4096
_RUNTIME = ["TOKENS", "DB", "DT", "DH", "SB", "ST", "SH", "OB", "OT", "OH"]


@triton.jit(do_not_specialize=_RUNTIME, do_not_specialize_on_alignment=_RUNTIME + ["SCALES", "MINIMUM"])
def _dequantize_kernel(DATA, SCALES, OUT, TOKENS, DB, DT, DH, SB, ST, SH, OB, OT, OH, D: tl.constexpr, BLOCK_T: tl.constexpr,
                      MINIMUM, LOAD: tl.constexpr):
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)[:, None]
    head, batch = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    c = tl.arange(0, D)[None, :]
    valid = tokens < TOKENS
    group = batch * SB + tokens * ST + head * SH
    lo = MINIMUM + group if MINIMUM is not None else None
    value = load_tile(LOAD, DATA + batch * DB + tokens * DT + head * DH, SCALES + group, lo, 0, valid, D, BLOCK_T)
    tl.store(OUT + batch * OB + tokens * OT + head * OH + c, convert(value, OUT), valid)


@triton.jit(do_not_specialize=["TOKENS", "OB", "OT", "OH", "PB", "PT", "PH", "LB", "LH"])
def _merge_lse_kernel(O, P, LO, LP, TOKENS, OB, OT, OH, PB, PT, PH, LB, LH, D: tl.constexpr, BLOCK_T: tl.constexpr, BITS: tl.constexpr):
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head, batch = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    valid = tokens < TOKENS
    lo = tl.load(LO + batch * LB + head * LH + tokens, valid, 0.0)
    lp = tl.load(LP + batch * LB + head * LH + tokens, valid, 0.0)
    top = tl.maximum(lo, lp)
    wo, wp = libdevice.exp2(lo - top), libdevice.exp2(lp - top)
    total = wo + wp
    wo, wp = tl.div_rn(wo, total)[:, None], tl.div_rn(wp, total)[:, None]
    c, rows = tl.arange(0, D)[None, :], tokens[:, None]
    o_ptrs = O + batch * OB + rows * OT + head * OH + c
    o = tl.load(o_ptrs, valid[:, None], 0)
    p = tl.load(P + batch * PB + rows * PT + head * PH + c, valid[:, None], 0)
    if BITS:
        o, p = bf16_bits_to_fp32(o), bf16_bits_to_fp32(p)
    # SM120 can contract a packed multiply-add even with FP fusion disabled.
    # The reference rounds each weighted term before summing.
    merged = libdevice.add_rn(o.to(tl.float32) * wo, p.to(tl.float32) * wp)
    tl.store(o_ptrs, fp32_to_bf16_bits(merged) if BITS else merged.to(O.dtype.element_ty), valid[:, None])


def _bits(x):
    """A BF16 tensor on a GPU below the BF16 floor (Turing): passed to the kernels as its int16 view."""
    return x.dtype == torch.bfloat16 and not device_supported(x.device, torch.bfloat16)


_STORE_ARGS = ["tokens", "xb", "xt", "xh", "db", "dt", "dh", "sb", "st", "sh", "HEADS", "capacity"]


@triton.jit(do_not_specialize=_STORE_ARGS, do_not_specialize_on_alignment=_STORE_ARGS + ["SCALES", "MINIMUM"])
def _quantize_kernel(X, DATA, SCALES, tokens, xb, xt, xh, db, dt, dh, sb, st, sh,
                     HEADS, DIM: tl.constexpr, GROUPS: tl.constexpr, MINIMUM, WIDTH: tl.constexpr, START, capacity):
    if START is not None:
        # A graph replay chooses the destination on device. Skip the entire
        # run when this pass only reads the cache (including all source loads).
        first = tl.load(START).to(tl.int64)
        if (first < 0) | (first > capacity - tokens):
            return
        DATA = DATA + first * dt
        SCALES = SCALES + first * st
        if MINIMUM is not None:
            MINIMUM = MINIMUM + first * st
    batch = tl.program_id(1).to(tl.int64)
    group = tl.program_id(0).to(tl.int64) * GROUPS + tl.arange(0, GROUPS)
    token, head = group // (HEADS * (DIM // 32)), group // (DIM // 32) % HEADS
    sub = group % (DIM // 32)
    channel = sub[:, None] * 32 + tl.arange(0, 32)[None, :]
    values = tl.load(X + batch * xb + (token * xt + head * xh)[:, None] + channel, token[:, None] < tokens, 0)
    values = to_float(values)
    target = DATA + batch * db + (token * dt + head * dh)[:, None]
    if WIDTH != 8:
        if MINIMUM is not None:
            lo = tl.min(values, 1)
            scale = (tl.max(values, 1) - lo) * (1. / 15.)
            tl.store(MINIMUM + batch * sb + token * st + head * sh + sub, lo, token < tokens)
            inverse = tl.where(scale > 0., tl.div_rn(1., scale), 0.)
            quant = libdevice.rint((values - lo[:, None]) * inverse[:, None])
        else:
            # First signed extreme, including when opposite extremes tie.
            first = tl.argmax(tl.abs(values), 1, tie_break_left=True)
            extreme = tl.sum(tl.where(tl.arange(0, 32)[None, :] == first[:, None], values, 0.), 1)
            half: tl.constexpr = 1 << (WIDTH - 1)
            scale = extreme * (-1. / half)
            inverse = tl.where(scale != 0., tl.div_rn(1., scale), 0.)
            quant = libdevice.rint(values * inverse[:, None]) + half
        quant = tl.maximum(0., tl.minimum((1 << WIDTH) - 1, quant)).to(tl.int32)
        low, high = tl.split(tl.permute(tl.reshape(quant, (GROUPS, 2, 16)), (0, 2, 1)))
        packed = sub[:, None] * (4 * WIDTH) + tl.arange(0, 16)[None, :]
        tl.store(target + packed, ((low & 15) | (high << 4)).to(tl.uint8), token[:, None] < tokens)
        if WIDTH == 6:
            # Two high bits per lane in four interleaved byte columns per half.
            top = tl.reshape(quant >> 4, (GROUPS, 2, 4, 4))
            plane = tl.sum(top << (tl.arange(0, 4) * 2)[None, None, :, None], 2)
            offset = sub[:, None] * 24 + 16 + tl.arange(0, 8)[None, :]
            tl.store(target + offset, tl.reshape(plane, (GROUPS, 8)).to(tl.uint8), token[:, None] < tokens)
    else:
        # PyTorch divides by a scalar via its FP32 reciprocal. Direct division flips some exact half-integer quants.
        scale = tl.maximum(tl.max(tl.abs(values), 1) * (1. / 127.), 1.e-8)
        quant = libdevice.rint(tl.div_rn(values, scale[:, None]))
        tl.store(target + channel, tl.maximum(-127., tl.minimum(127., quant)).to(tl.int8), token[:, None] < tokens)
    tl.store(SCALES + batch * sb + token * st + head * sh + sub, scale, token < tokens)


def quantize_q8_into(x, data, scales):
    """Write the cache's groups of 32 channels with round-to-nearest-even from the unrounded FP32 scale."""
    quantize_into(FORMATS["q8"], x, data, scales)


def quantize_q4_into(x, data, scales):
    quantize_into(FORMATS["q4_0"], x, data, scales)


def quantize_into(fmt, x, data, scales, minimum=None, *, start=None):
    batch, tokens, heads, dim = x.shape
    bits = _bits(x)
    _quantize_kernel[(triton.cdiv(tokens * heads * (dim // 32), 32), batch)](
        x.view(torch.int16) if bits else x, data, scales, tokens, *x.stride()[:3], *data.stride()[:3], *scales.stride()[:3],
        heads, dim, 32, minimum, fmt.bits, start, data.size(1), num_warps=4)
    torch.autograd.graph.increment_version((data, scales) if minimum is None else (data, scales, minimum))


def dequantize_q8_into(out, data, scales):
    """out (batch, tokens, heads, head_dim) 16-bit = data (batch or 1, tokens, heads, head_dim) int8 times scales (..., head_dim // 32)
    FP16, through their strides (last dimensions contiguous)."""
    return dequantize_into(FORMATS["q8"], out, data, scales)


def dequantize_q4_into(out, data, scales):
    """As dequantize_q8_into, with q4_0 packed uint8 data (..., head_dim // 2)."""
    return dequantize_into(FORMATS["q4_0"], out, data, scales)


def dequantize_into(fmt, out, data, scales, minimum=None):
    batch, tokens, heads, dim = out.shape
    broadcast = data.shape[0] == 1 and batch > 1
    bits = _bits(out)

    def launch(target, source, source_scales, config):
        block, warps = config
        _dequantize_kernel[(triton.cdiv(target.shape[1], block), heads, batch)](
            source, source_scales, target.view(torch.int16) if bits else target, target.shape[1], 0 if broadcast else source.stride(0), source.stride(1),
            source.stride(2), 0 if broadcast else source_scales.stride(0), source_scales.stride(1), source_scales.stride(2), *target.stride()[:3], dim, block,
            minimum, READER_ID[fmt.load_tile], num_warps=warps, enable_fp_fusion=False)

    def scratch():
        target = torch.empty((batch, _TUNE_TOKENS, heads, dim), dtype=out.dtype, device=out.device)
        return lambda config: launch(target, data[:, :_TUNE_TOKENS], scales[:, :_TUNE_TOKENS], config)

    config = _TUNER.config(f"dequantize_{fmt.name}{'_bits' if bits else ''}", dim, out.device, ((32, 4), (16, 4), (64, 4), (64, 8)), scratch,
                           tokens >= _TUNE_TOKENS)
    launch(out, data, scales, config)
    torch.autograd.graph.increment_version(out)
    return out


@triton.jit(do_not_specialize=["TOKENS", "HEADS", "RT"], do_not_specialize_on_alignment=["TOKENS", "HEADS", "RT"])
def _rotated_prefix_kernel(DATA, SCALES, OUT, ROPE, BIAS, TOKENS, HEADS, RT, D: tl.constexpr, BLOCK: tl.constexpr,
                           LOAD: tl.constexpr, ADD: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)[:, None]
    token = row // HEADS
    valid = token < TOKENS
    c = tl.arange(0, D // 2)[None, :]
    values = to_float(convert(load_tile(LOAD, DATA, SCALES, None, row, valid, D, BLOCK), OUT))
    a, b = tl.split(tl.permute(tl.reshape(values, (BLOCK, 2, D // 2)), 0, 2, 1))
    angle = ROPE + token * RT + c * 2
    co = tl.load(angle, valid, 0.).to(tl.float32)
    si = tl.load(angle + 1, valid, 0.).to(tl.float32)
    # Match rounded_norm_rope_ including its separate products. Add identity after rounding.
    x = convert(libdevice.add_rn(libdevice.mul_rn(a, co), libdevice.mul_rn(-b, si)), OUT)
    y = convert(libdevice.add_rn(libdevice.mul_rn(b, co), libdevice.mul_rn(a, si)), OUT)
    if ADD:
        x = convert(to_float(x) + to_float(tl.load(BIAS + c)), OUT)
        y = convert(to_float(y) + to_float(tl.load(BIAS + c + D // 2)), OUT)
    tl.store(OUT + row * D + c, x, valid)
    tl.store(OUT + row * D + c + D // 2, y, valid)


def rotated_prefix_into(out, data, scales, rope, bias):
    """Contiguous one-item head records with shared split-half phases. One write, all intermediate roundings."""
    _, tokens, heads, dim = out.shape
    fmt = record_format(data, dim)
    bits = _bits(out)
    if bias is not None:
        bias = bits_view(bias, bits)

    def launch(target, config):
        block, warps = config
        _rotated_prefix_kernel[(triton.cdiv(target.size(1) * heads, block),)](
            data, scales, bits_view(target, bits), rope, bias, target.size(1), heads, rope.stride(1), dim, block, READER_ID[fmt.load_tile], bias is not None,
            num_warps=warps, enable_fp_fusion=False)

    def scratch():
        target = torch.empty((1, _TUNE_TOKENS, heads, dim), dtype=out.dtype, device=out.device)
        return lambda config: launch(target, config)

    key = f"{out.dtype}|{dim}|{fmt.name}|{int(bits)}|{int(bias is not None)}"
    config = _TUNER.config("rotated_prefix", key, out.device, ((8, 2), (16, 4), (32, 4), (64, 4)), scratch, tokens >= _TUNE_TOKENS)
    launch(out, config)
    torch.autograd.graph.increment_version(out)
    return out


def merge_lse_(out, lse, other, other_lse):
    """In place: out (batch, tokens, heads, head_dim, through its strides) = the attention over both key sets of the queries whose
    attention over one set is out with lse (batch, heads, tokens) base-2 log-sum-exp, and over the other is other with other_lse."""
    batch, tokens, heads, dim = out.shape
    bits = _bits(out)

    def launch(target, source, target_lse, source_lse, config):
        block, warps = config
        target, source = (target.view(torch.int16), source.view(torch.int16)) if bits else (target, source)
        _merge_lse_kernel[(triton.cdiv(target.shape[1], block), heads, batch)](
            target, source, target_lse, source_lse, target.shape[1], *target.stride()[:3], *source.stride()[:3], target_lse.stride(0),
            target_lse.stride(1), dim, block, bits, num_warps=warps, enable_fp_fusion=False)  # the PyTorch path's roundings

    def scratch():
        target, source = out[:, :_TUNE_TOKENS].clone(), other[:, :_TUNE_TOKENS].contiguous()
        target_lse, source_lse = lse[:, :, :_TUNE_TOKENS].contiguous(), other_lse[:, :, :_TUNE_TOKENS].contiguous()
        return lambda config: launch(target, source, target_lse, source_lse, config)

    config = _TUNER.config(f"merge_lse_rn{'_bits' if bits else ''}", dim, out.device, ((32, 4), (16, 4), (64, 4), (64, 8)), scratch, tokens >= _TUNE_TOKENS)
    launch(out, other, lse, other_lse, config)
    torch.autograd.graph.increment_version(out)
    return out


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
