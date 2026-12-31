# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Blackwell CUDA FP8 linears with block-scaled activations and the checkpoint's original E4M3 bytes.

Quantize X / g with one E8M0 scale per 32 values. For a scalar checkpoint scale s, cuBLASLt computes
(g s) (X / g) @ W.T + bias using device alpha. W has unit E8M0 scales and needs no conversion.
"""
import torch
import triton
import triton.language as tl
from tqdm import tqdm

from . import fp8_activation_triton as activation, fp8_mx_cublas as cublas
from shared.kernels.triton_tuner import LaunchTuner

_TUNER = LaunchTuner("wan2gp_fp8_mx", 2, "FP8", graph_timing=True)
_CANDIDATES = (("fp8",), ("mxfp8",))
_RUNTIME = f"{torch.__version__}|cuda{torch.version.cuda}|triton{triton.__version__}|lt{cublas.version()}"
_ACTIVATION_BYTES = 64 << 20


@triton.jit(do_not_specialize=["rows"])
def _pack_mx(x, scale, q, scales, rows, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (K // BLOCK)
    col = pid % (K // BLOCK) * BLOCK
    offsets = row * K + col + tl.arange(0, BLOCK)
    values = tl.load(x + offsets, mask=row < rows, other=0.).to(tl.float32) * tl.load(scale)
    groups = tl.reshape(values, (BLOCK // 32, 32))
    peak = tl.max(tl.abs(groups), axis=1)
    # Round peak / 448 up to a power of two by rounding up its positive FP32 bit pattern to
    # the next exponent. Keep the reciprocal normal and give all-zero groups a unit scale.
    ratio = peak * (1. / 448.)
    exponent = (ratio.to(tl.int32, bitcast=True) + 0x7fffff) >> 23
    exponent = tl.where(peak == 0., 127, tl.maximum(1, tl.minimum(253, exponent)))
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    normalized = tl.reshape(groups * inv[:, None], (BLOCK,))
    tl.store(q + offsets, tl.maximum(-448., tl.minimum(448., normalized)), mask=row < rows)

    # cuBLASLt packs 128 rows by 4 scale bytes as [32, 4, 4]. Only the scale array needs padding.
    group = col // 32 + tl.arange(0, BLOCK // 32)
    tile = (row // 128) * (K // 128) + group // 4
    offset = tile * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + group % 4
    tl.store(scales + offset, tl.where(row < rows, exponent, 0))


def _pack(x, scale):
    rows, k = x.shape
    padded = triton.cdiv(rows, 128) * 128
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(padded * (k // 32), device=x.device, dtype=torch.uint8)
    block = min(1024, k & -k)
    _pack_mx[(padded * (k // block),)](x, scale, q, scales, rows, k, block, num_warps=4 if block >= 512 else 1)
    return q, scales.view(torch.float8_e8m0fnu)


@triton.jit
def _global_scale(partials, weight_scale, scalars, PARTS: tl.constexpr):
    peak = tl.max(tl.load(partials + tl.arange(0, PARTS)), axis=0)
    # Keep the reciprocal finite even for an all-subnormal BF16 input.
    g = tl.where(peak > 0., tl.maximum(peak * (1. / 448.), 2.0 ** -126), 1.)
    tl.store(scalars, g if weight_scale is None else tl.load(weight_scale) * g)  # g for shared inputs, else alpha
    tl.store(scalars + 1, 0.)  # beta
    tl.store(scalars + 2, tl.div_rn(1., g))


def linear(x, weight_t, scale, bias):
    """Reduce X once, including for sliced projections. Every slice uses the same device scalars."""
    m, k = x.shape
    step = max(128, _ACTIVATION_BYTES // k // 128 * 128)
    main = cublas.plan(x, weight_t, bias, min(m, step))
    tail = cublas.plan(x, weight_t, bias, m % step) if m > step and m % step else main
    if main is None or tail is None:
        return None
    partials = activation.absmax_partials(x)
    scalars = torch.empty(3, dtype=torch.float32, device=x.device)
    _global_scale[(1,)](partials, scale, scalars, activation.PARTIALS)
    del partials
    inv = scalars[2:]
    unit = torch.full((weight_t.numel() // 32,), 127, dtype=torch.uint8, device=x.device).view(torch.float8_e8m0fnu)
    out = x.new_empty((m, weight_t.shape[1]))
    for start in range(0, m, step):
        q, scales = _pack(x[start:start + step], inv)
        run = main if start + step <= m else tail
        run(q, weight_t, scales, unit, scalars, bias, out[start:start + step])
        del q, scales
    return out


def preferred(x, weight_t, scale, bias, standard, *, shared=False):
    """Time the complete calls (activation preparation, scales, GEMM and bias) during eager warmup."""
    m, k = x.shape
    n = weight_t.shape[1]
    rows = min(m, max(1, _ACTIVATION_BYTES // (max(k, n) * x.element_size())))
    if cublas.plan(x, weight_t, bias, rows) is None or (shared and rows != m and cublas.plan(x, weight_t, bias, m) is None):
        return False
    identity = f"{m}x{n}x{k}|{x.dtype}|bias={bias is not None}|{_RUNTIME}"
    tuned = False

    def prepare():
        nonlocal tuned
        tuned = True
        # Bound both the scratch input and output on long clips. Borrow read-only checkpoint tensors.
        sample = x[:rows].clone()

        def launch(config):
            if shared:
                # The row provider sees the first projection of this format. Amortize one preparation
                # over three projections of its width, with fresh weight metadata on each MX call.
                if config[0] == "mxfp8":
                    prepared = prepare_shared(sample)
                    for _ in range(3):
                        shared_linear(prepared, weight_t, scale, bias)
                else:
                    q, xs = standard(sample, weight_t.dtype)
                    for _ in range(3):
                        torch._scaled_mm(q, weight_t, xs, scale, bias=bias, out_dtype=x.dtype)
                return
            if config[0] == "mxfp8":
                return linear(sample, weight_t, scale, bias)
            return standard(sample, weight_t, scale, bias, x.dtype)

        return launch

    winner, = _TUNER.config("shared" if shared else "linear", identity, x.device, _CANDIDATES, prepare, True)
    if tuned:
        label = "MXFP8 (global scale)" if winner == "mxfp8" else "FP8"
        tqdm.write(f"[FP8] Tuned {'shared ' if shared else ''}{m}x{n}x{k} {x.dtype}{' with bias' if bias is not None else ''} on {x.device}: {label}.")
    return winner == "mxfp8"


@triton.jit
def _projection_args(G, S, AB, UNIT, count, BLOCK: tl.constexpr):
    # The scalar belongs to this projection. Never overwrite another head's or projection's scale.
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(UNIT + idx, 127, mask=idx < count)
    if pid == 0:
        tl.store(AB, tl.load(G) * tl.load(S))
        tl.store(AB + 1, 0.)


@triton.jit(do_not_specialize=["start", "rows"])
def _slice_scale_tiles(S, OUT, start, rows, TILES: tl.constexpr):
    # Move one 4-byte scale word per row in each 128-column tile, without unpacking activations.
    i, j = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, 128)
    row = i * 128 + (lane % 4) * 32 + lane // 4
    src = row + start
    offset = ((src // 128) * TILES + j) * 128 + (src % 32) * 4 + src // 32 % 4
    tl.store(OUT + (i * TILES + j) * 128 + lane, tl.load(S + offset, mask=row < rows, other=0))


def prepare_shared(x):
    """One MXFP8 activation and one activation-wide scale shared across projections and head groups."""
    partials = activation.absmax_partials(x)
    scalars = torch.empty(3, dtype=torch.float32, device=x.device)
    _global_scale[(1,)](partials, None, scalars, activation.PARTIALS)
    q, scales = _pack(x, scalars[2:])
    return q, scales, x.dtype, scalars[0]


def slice_shared(prepared, start, stop):
    q, scales, dtype, g = prepared
    rows, k = stop - start, q.shape[1]
    count = triton.cdiv(rows, 128) * 128 * (k // 32)
    if start % 128 == 0:
        scales = scales.narrow(0, start * (k // 32), count)
    elif rows:
        new = scales.new_empty(count)
        _slice_scale_tiles[(triton.cdiv(rows, 128), k // 128)](scales.view(torch.int32), new.view(torch.int32), start, rows, k // 128)
        scales = new
    return q[start:stop], scales, dtype, g


def shared_linear(prepared, weight_t, scale, bias, out=None):
    q, scales, dtype, g = prepared
    m, k = q.shape
    n = weight_t.shape[1]
    run = cublas.plan(q, weight_t, bias, m, dtype)
    if run is None:
        return None
    count = n * (k // 32)
    unit = torch.empty(count, device=q.device, dtype=torch.uint8)
    ab = torch.empty(2, dtype=torch.float32, device=q.device)
    _projection_args[(triton.cdiv(count, 1024),)](g, scale, ab, unit, count, 1024)
    if out is None:
        out = q.new_empty((m, n), dtype=dtype)
    run(q, weight_t, scales, unit, ab, bias, out)
    return out


@triton.jit
def _tensor_rows(Q, SF, Y, count, K: tl.constexpr):
    # Rare fallback when a later row slice has no usable MX plan. Return to the global FP8 grid
    # directly from E4M3 and E8M0. Keep only the FP8 result, never an expanded activation.
    idx = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    row, group = idx // K, idx % K // 32
    tile = (row // 128) * (K // 128) + group // 4
    offset = tile * 512 + (row % 32) * 16 + (row // 32 % 4) * 4 + group % 4
    exp = tl.load(SF + offset, mask=idx < count, other=0).to(tl.int32)
    value = tl.load(Q + idx, mask=idx < count, other=0.).to(tl.float32)
    tl.store(Y + idx, value * (exp << 23).to(tl.float32, bitcast=True), mask=idx < count)


def tensor_rows(prepared):
    q, scales, dtype, g = prepared
    out = torch.empty_like(q)
    if q.numel():
        _tensor_rows[(triton.cdiv(q.numel(), 1024),)](q, scales.view(torch.uint8), out, q.numel(), q.shape[1])
    return out, g, dtype


from shared.kernels.triton_compilation_log import install_triton_compilation_logger
install_triton_compilation_logger()
