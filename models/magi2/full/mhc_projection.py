# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""MAGI-2 Full's weightless RMSNorm and 24-way projection in Preserve Precision mode."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from shared.kernels.triton_tuner import LaunchTuner

ROWS = 1024
WIDTH = 24576
_tuner = LaunchTuner("magi2_full_mhc", 4, "MAGI-2 Full mHC Projection")
_plans = {}


@triton.jit(do_not_specialize=("n",))
def _project_kernel(X, INV, W, PARTS, n, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    part = tl.program_id(1)
    inv = tl.load(INV + rows)
    cols = tl.arange(0, 32)
    acc = tl.full((BLOCK, 32), 0., tl.float32)
    for k in range(0, SPLIT, 32):
        j = part * SPLIT + k + tl.arange(0, 32)
        valid = j < 24576
        if SPLIT % 32:
            valid = valid & (j < (part + 1) * SPLIT)
        x = tl.load(X + rows[:, None] * 24576 + j[None, :], valid[None, :], other=0.)
        # Round *before* the dot, as in FP32 RMSNorm followed by FP32 linear.
        normalized = x.to(tl.float32) * inv[:, None]
        w = tl.load(W + j[:, None] * 24 + cols[None, :], valid[:, None] & (cols[None, :] < 24), other=0.)
        acc = tl.dot(normalized, w, acc, input_precision="ieee")
    tl.store(PARTS + (part * n + rows[:, None]) * 24 + cols[None, :], acc, cols[None, :] < 24)


@triton.jit(do_not_specialize=("n",))
def _merge_kernel(PARTS, OUT, n, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    # Keep the partial sums in their original order, with no tree reduction.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(PARTS + i)
    for part in tl.static_range(1, COUNT):
        value += tl.load(PARTS + part * n * 24 + i)
    tl.store(OUT + i, value)


@triton.jit
def _inverse_rms_kernel(X, INV):
    # Match the FP32 vectorized RMSNorm row reduction. The four warps and four
    # consecutive elements per lane set the arithmetic order, not a tuning choice.
    row = tl.program_id(0)
    acc = tl.full((128,), 0., tl.float32)
    for k in range(0, 24576, 512):
        v = tl.load(X + row * 24576 + k + tl.arange(0, 512)).to(tl.float32)
        ac, bd = tl.split(tl.reshape(v, (128, 2, 2)))
        a, c = tl.split(ac)
        b, d = tl.split(bd)
        acc = tl.fma(a, a, acc)
        acc = tl.fma(b, b, acc)
        acc = tl.fma(c, c, acc)
        acc = tl.fma(d, d, acc)
    tl.store(INV + row, tl.rsqrt(tl.div_rn(tl.sum(acc, 0), 24576.) + 1e-6))


def project(x, weight, out, plan):
    split, block, warps = plan
    # Two independent groups share a launch and scratch storage. Keep the original
    # 1024-row shapes when using the native linear on another GEMM implementation.
    batch = min(len(x), 2 * ROWS if split else ROWS)
    inv = torch.empty((batch, 1), device=x.device, dtype=torch.float32)
    if split:
        wt = weight.t().contiguous()
        count = triton.cdiv(WIDTH, split)
        parts = torch.empty((count, batch, 24), device=x.device, dtype=torch.float32)
    for start in range(0, len(x), batch):
        rows = x[start:start + batch]
        n = len(rows)
        _inverse_rms_kernel[(n,)](rows, inv, num_warps=4)
        if split:
            _project_kernel[(n // block, count)](rows, inv, wt, parts, n, split, block, num_warps=warps)
            _merge_kernel[(n * 24 // 32,)](parts, out[start:], n, count, 32, num_warps=1)
        else:
            out[start:start + n] = F.linear(rows * inv[:n], weight)
    if split:
        torch.autograd.graph.increment_version(out)


def _probe(rows, weight):
    # cuBLAS may split K differently with another device, library or matrix shape.
    # Eight ones survive as a separate partial sum, but each rounds away if added
    # separately to 2**26. Locate the first boundary, then verify the entire operation.
    device = rows.device
    x = torch.zeros((ROWS, WIDTH), device=device, dtype=torch.float32)
    w = torch.ones((24, WIDTH), device=device, dtype=torch.float32)
    w[:, 0] = 2 ** 26
    x[:, 0] = 1
    x.as_strided((ROWS, 8), (WIDTH + 8, 1), storage_offset=8).fill_(1)
    boundaries = (F.linear(x, w)[:, 0] > 2 ** 26).nonzero()
    split = (int(boundaries[0, 0]) + 1) * 8 if len(boundaries) else 0

    generator = torch.Generator(device=device).manual_seed(753)
    w.normal_(generator=generator)
    x.normal_(generator=generator)
    x[0].zero_()
    x[1].mul_(1e-12)
    x[2, ::137].mul_(1e6)
    x.copy_(x.bfloat16())
    expected = F.linear(F.rms_norm(x, (WIDTH,), eps=1e-6), w)
    inputs = x.bfloat16()
    del x
    actual = torch.empty_like(expected)

    def prepare():
        # Compare just the matrix multiply. Allocations, transpose and the two
        # fixed-order reductions would dominate the short timing sample.
        n = 2 * ROWS
        scratch = rows.repeat(2, 1)
        wt = weight.t().contiguous()
        inv = torch.empty((n, 1), device=device, dtype=torch.float32)
        _inverse_rms_kernel[(n,)](scratch, inv, num_warps=4)
        count = triton.cdiv(WIDTH, split)
        parts = torch.empty((count, n, 24), device=device, dtype=torch.float32)

        def launch(config):
            block, warps = config
            _project_kernel[(n // block, count)](scratch, inv, wt, parts, n, split, block, num_warps=warps)

        return launch

    if split >= 256:
        config = _tuner.config("project", split, device, [(64, 2), (128, 4), (32, 1), (64, 4)], prepare, True)
        project(inputs, w, actual, (split, *config))
        if torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
            return (split, *config)
    # cuBLAS is free to use another reduction tree. Still offer the inverse RMS
    # kernel and the native GEMM when that combination also passes verification.
    native = (0, 0, 0)
    project(inputs, w, actual, native)
    if torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
        return native
    return None


def verified_plan(rows, weight):
    """Cache only a verified split and launch shape. Never probe during graph capture."""
    if torch.is_autocast_enabled() or torch.get_float32_matmul_precision() != "highest":
        return None
    key = rows.device, torch.are_deterministic_algorithms_enabled()
    if key not in _plans:
        if torch.cuda.is_current_stream_capturing():
            return None
        _plans[key] = _probe(rows, weight)
    return _plans[key]


from shared.kernels.triton_compilation_log import install_triton_compilation_logger
install_triton_compilation_logger()
