# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""MAGI-2 Full's four-stream gates, Sinkhorn balancing and residual mixing."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from shared.kernels import dispatch
from shared.kernels.triton_tuner import LaunchTuner


@triton.jit
def _softmax4(a, b, c, d):
    peak = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
    a, b = libdevice.exp(a - peak), libdevice.exp(b - peak)
    c, d = libdevice.exp(c - peak), libdevice.exp(d - peak)
    total = (a + c) + (b + d)
    return (tl.div_rn(a, total) + 1e-12, tl.div_rn(b, total) + 1e-12,
            tl.div_rn(c, total) + 1e-12, tl.div_rn(d, total) + 1e-12)


@triton.jit
def _balance4(a, b, c, d, COLUMN: tl.constexpr):
    # The strided column sum and contiguous row sum use different FP32 reduction trees.
    if COLUMN:
        total = ((a + b) + c) + d
    else:
        total = (a + c) + (b + d)
    total += 1e-12
    return tl.div_rn(a, total), tl.div_rn(b, total), tl.div_rn(c, total), tl.div_rn(d, total)


@triton.jit(do_not_specialize=("rows",))
def _gates_kernel(H, BIAS, PRE, POST, MIX, rows, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    for j in tl.static_range(4):
        pre = tl.load(H + row * 24 + j, mask, 0.) + tl.load(BIAS + j)
        post = tl.load(H + row * 24 + 4 + j, mask, 0.) + tl.load(BIAS + 4 + j)
        tl.store(PRE + row * 4 + j, tl.div_rn(1., 1. + libdevice.exp(-pre)), mask)
        tl.store(POST + row * 4 + j, 2. * tl.div_rn(1., 1. + libdevice.exp(-post)), mask)

    # Keep one token's matrix in registers for all 20 column/row pairs.
    initial = ()
    for i in tl.static_range(4):
        values = ()
        for j in tl.static_range(4):
            k = 8 + i * 4 + j
            values += (tl.load(H + row * 24 + k, mask, 0.) + tl.load(BIAS + k),)
        initial += (_softmax4(values[0], values[1], values[2], values[3]),)
    matrix = initial
    for _ in range(20):
        columns = ()
        for j in tl.static_range(4):
            columns += (_balance4(matrix[0][j], matrix[1][j], matrix[2][j], matrix[3][j], True),)
        normalized = ()
        for i in tl.static_range(4):
            normalized += (_balance4(columns[0][i], columns[1][i], columns[2][i], columns[3][i], False),)
        matrix = normalized
    for i in tl.static_range(4):
        for j in tl.static_range(4):
            tl.store(MIX + row * 16 + i * 4 + j, matrix[i][j], mask)


@triton.jit
def _pre_mix_kernel(S, PRE, X, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    base = S + row * 24576 + cols
    a = tl.load(base).to(tl.float32)
    b = tl.load(base + 6144).to(tl.float32)
    c = tl.load(base + 12288).to(tl.float32)
    d = tl.load(base + 18432).to(tl.float32)
    m = PRE + row * 4
    acc = (tl.load(m).to(tl.float32) * a + tl.load(m + 1).to(tl.float32) * b
           + tl.load(m + 2).to(tl.float32) * c + tl.load(m + 3).to(tl.float32) * d)
    # BMM adds positive zero to its FP32 result before rounding to BF16.
    tl.store(X + row * 6144 + cols, acc + 0.)


_tuner = LaunchTuner("magi2_full_mix", 4, "MAGI-2 Full mHC")
_gate_configs = {}


def eligible(s):
    # BF16 is storage only. Triton emulates the conversions on Turing.
    return dispatch.cuda_inference(s, capability_floor=(7, 5)) and s.is_contiguous() and len(s) > 0


def _native(h, bias, dtype):
    pre, post, res = (h + bias).split((4, 4, 16), -1)
    mix = res.view(-1, 4, 4).softmax(-1) + 1e-12
    for _ in range(20):
        mix = mix / (mix.sum(-2, keepdim=True) + 1e-12)
        mix = mix / (mix.sum(-1, keepdim=True) + 1e-12)
    return pre.sigmoid().to(dtype), (2 * post.sigmoid()).to(dtype), mix.to(dtype)


def _gates(h, bias, dtype, config):
    block, warps = config
    pre = torch.empty((len(h), 4), dtype=dtype, device=h.device)
    post = torch.empty_like(pre)
    mix = torch.empty((len(h), 4, 4), dtype=dtype, device=h.device)
    _gates_kernel[(triton.cdiv(len(h), block),)](h, bias, pre, post, mix, len(h), block,
                                                  num_warps=warps, enable_fp_fusion=False)
    return pre, post, mix


def _check_gates(h, bias, dtype):
    def prepare():
        scratch = h[:16384].clone()
        return lambda config: _gates(scratch, bias, dtype, config)

    # Detect differences in the active softmax or reduction implementation before using the fusion.
    generator = torch.Generator(device=h.device).manual_seed(727)
    sample = torch.randn((4096, 24), dtype=h.dtype, device=h.device, generator=generator)
    sample[::3].mul_(20.)
    expected = _native(sample, bias, dtype)
    config = _tuner.config("gates", dtype, h.device, [(64, 2), (32, 1), (128, 4), (256, 8)], prepare, True)
    if all(torch.equal(a, b) for a, b in zip(expected, _gates(sample, bias, dtype, config))):
        return config
    return None


def gates(h, bias, s):
    config = None
    if eligible(s) and h.is_contiguous() and bias.is_contiguous() and h.dtype == bias.dtype == torch.float32:
        key = s.device, s.dtype
        if key not in _gate_configs and not torch.cuda.is_current_stream_capturing():
            _gate_configs[key] = _check_gates(h, bias, s.dtype)
        config = _gate_configs.get(key)
    if dispatch.choose("MAGI-2 Full mHC Gates and Sinkhorn", owned_triton=config is not None):
        return _gates(h, bias, s.dtype, config)
    return _native(h, bias, s.dtype)


def mixed_input(s, pre):
    if not dispatch.choose("MAGI-2 Full mHC Pre-Mix", owned_triton=eligible(s) and pre.is_contiguous()):
        return torch.bmm(pre.unsqueeze(1), s).squeeze(1)

    def launch(streams, branch, config):
        block, warps = config
        _pre_mix_kernel[(len(streams), 6144 // block)](streams, pre, branch, block, num_warps=warps)

    def prepare():
        scratch = s[:1024].clone()
        branch = s.new_empty((len(scratch), 6144))
        return lambda config: launch(scratch, branch, config)

    config = _tuner.config("mix", s.dtype, s.device,
                           [(1024, 4), (512, 2), (1024, 2), (2048, 4), (2048, 8)], prepare, len(s) >= 128)
    x = s.new_empty((len(s), 6144))
    launch(s, x, config)
    return x


@triton.jit
def _moe_residual_kernel(S, ROUTED, SHARED, POST, MIX, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * 6144 + cols
    # Preserve the BF16 addition between the two MLP outputs and the FP32 residual update.
    branch = tl.load(ROUTED + offset).to(tl.float32) + tl.load(SHARED + offset).to(tl.float32)
    branch = branch.to(tl.bfloat16).to(tl.float32)
    base = S + row * 24576 + cols
    a = tl.load(base).to(tl.float32)
    b = tl.load(base + 6144).to(tl.float32)
    c = tl.load(base + 12288).to(tl.float32)
    d = tl.load(base + 18432).to(tl.float32)
    for i in tl.static_range(4):
        m = MIX + row * 16 + 4 * i
        acc = (tl.load(m).to(tl.float32) * a + tl.load(m + 1).to(tl.float32) * b
               + tl.load(m + 2).to(tl.float32) * c + tl.load(m + 3).to(tl.float32) * d)
        acc += tl.load(POST + row * 4 + i).to(tl.float32) * branch
        tl.store(base + 6144 * i, acc)


def moe_residual_(s, routed, shared, post, mix):
    """Consume the two MLP results at the point where their last input rows have been read."""
    fused = (eligible(s) and all(t.is_contiguous() and t.dtype == s.dtype for t in (routed, shared, post, mix)))
    if not dispatch.choose("MAGI-2 Full mHC MoE Residual", owned_triton=fused):
        from ..preview_model import hyper_connect_
        return hyper_connect_(s, routed + shared, post, mix)

    def launch(streams, config):
        block, warps = config
        _moe_residual_kernel[(len(streams), 6144 // block)](streams, routed, shared, post, mix, block, num_warps=warps)

    def prepare():
        scratch = s[:1024].clone()
        return lambda config: launch(scratch, config)

    config = _tuner.config("moe_residual", s.dtype, s.device,
                           [(1024, 4), (512, 2), (1024, 2), (2048, 4), (2048, 8)], prepare, len(s) >= 128)
    launch(s, config)
    torch.autograd.graph.increment_version(s)
    return s


from shared.kernels.triton_compilation_log import install_triton_compilation_logger
install_triton_compilation_logger()
