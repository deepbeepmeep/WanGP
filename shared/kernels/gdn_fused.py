# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# The recurrence is adapted from flash-linear-attention (https://github.com/fla-org/flash-linear-attention), Copyright (c) 2023-2026 Songlin Yang, Yu Zhang,
# Zhiyuan Li, MIT License (see docs/third_party_licenses/MIT.txt), with ideas of Strata (MIT License, https://github.com/Niko1221/Strata).
"""The Gated DeltaNet mixer of a decoding pass or a speculative verification, between its projections: the short convolution with the alpha / beta gates in one launch, the
recurrence, then its output norm and gate. They exchange FP32 values (normalized queries and keys, values, gates) instead of BF16 ones, and a verification keeps them for the
replay of an accepted prefix. One compilation per kernel and model: token counts are not specialized."""
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

ENABLED = "gdn" not in os.environ.get("WGP_FN_DISABLE", "").split(",")
STEP_COLUMNS, STEP_WARPS = 16, 2  # value columns per program of the recurrence, measured on sm_120
STATE_DTYPE = torch.float32  # a BF16 state rounded at each token drifts with the square root of the tokens (2.5 % of the output after 5000)


@triton.jit
def _rounded(x, pointer):  # x rounded to the dtype of pointer's tensor, as stored there
    return x.to(pointer.dtype.element_ty).to(tl.float32)


@triton.jit(do_not_specialize=("T",), do_not_specialize_on_alignment=("T",))
def _conv_gates_kernel(QKV, X, HISTORY, CONV_W, WA, WB, SSM_A, SSM_DT, H, GATE, BETA, SNAPSHOTS, T,
                       C: tl.constexpr, N: tl.constexpr, HV: tl.constexpr, QK_BLOCKS: tl.constexpr, BC: tl.constexpr, BN: tl.constexpr, CHUNKS: tl.constexpr, PDL: tl.constexpr = False):
    program = tl.program_id(0); pdl.start(PDL); pdl.wait(PDL)
    if program < HV:
        columns = tl.arange(0, BN)
        for token in range(T):
            a = tl.zeros((BN,), dtype=tl.float32)
            b = tl.zeros((BN,), dtype=tl.float32)
            for chunk in tl.static_range(CHUNKS):
                offset = chunk * BN + columns
                x = tl.load(X + token * N + offset).to(tl.float32)
                a += tl.load(WA + program * N + offset).to(tl.float32) * x
                b += tl.load(WB + program * N + offset).to(tl.float32) * x
            alpha = tl.sum(a) + tl.load(SSM_DT + program).to(tl.float32)
            softplus = tl.where(alpha > 20., alpha, libdevice.log1p(libdevice.exp(alpha)))
            tl.store(GATE + token * HV + program, libdevice.exp(tl.load(SSM_A + program).to(tl.float32) * softplus))
            tl.store(BETA + token * HV + program, tl.div_rn(1.0, 1.0 + libdevice.exp(-tl.sum(b))))
    else:
        block = program - HV
        channels = block * BC + tl.arange(0, BC)
        first = channels * 4
        w0, w1 = tl.load(CONV_W + first).to(tl.float32), tl.load(CONV_W + first + 1).to(tl.float32)
        w2, w3 = tl.load(CONV_W + first + 2).to(tl.float32), tl.load(CONV_W + first + 3).to(tl.float32)
        h0, h1 = tl.load(HISTORY + first).to(tl.float32), tl.load(HISTORY + first + 1).to(tl.float32)
        h2, h3 = tl.load(HISTORY + first + 2).to(tl.float32), tl.load(HISTORY + first + 3).to(tl.float32)
        for token in range(T):
            x = tl.load(QKV + token * C + channels).to(tl.float32)
            y = w0 * h1 + w1 * h2 + w2 * h3 + w3 * x
            y = tl.div_rn(y, 1.0 + libdevice.exp(-y))
            if block < QK_BLOCKS:
                y = y * tl.div_rn(1.0, tl.sqrt_rn(tl.sum(y * y) + 1e-6))
            tl.store(H + token * C + channels, y)
            h0, h1, h2, h3 = h1, h2, h3, _rounded(x, HISTORY)
            if token + 1 < T:  # what a commit of this prefix restores
                snapshot = (token * C + channels) * 4
                tl.store(SNAPSHOTS + snapshot, h0)
                tl.store(SNAPSHOTS + snapshot + 1, h1)
                tl.store(SNAPSHOTS + snapshot + 2, h2)
                tl.store(SNAPSHOTS + snapshot + 3, h3)
        tl.store(HISTORY + first, h0)
        tl.store(HISTORY + first + 1, h1)
        tl.store(HISTORY + first + 2, h2)
        tl.store(HISTORY + first + 3, h3)


def conv_gates(qkv, x, history, conv_weight, weight_alpha, weight_beta, ssm_a, ssm_dt, h, gate, beta, snapshots):
    """qkv, x: [tokens, columns]. Writes h [tokens, channels] FP32 (queries and keys normalized), gate (exp of the decay) and beta [tokens, value heads] FP32, updates history in place,
    keeps the history after each token but the last in snapshots. In checkpoint head order; ssm_a and ssm_dt too."""
    tokens, channels = qkv.shape
    value_heads, columns = weight_alpha.shape
    head_dim = 128
    query_key_blocks = (channels - value_heads * head_dim) // head_dim
    block_columns = 512
    _conv_gates_kernel[(value_heads + channels // head_dim,)](
        qkv, x, history, conv_weight, weight_alpha, weight_beta, ssm_a, ssm_dt, h, gate, beta, snapshots, tokens,
        channels, columns, value_heads, query_key_blocks, head_dim, block_columns, columns // block_columns, PDL=pdl.enabled(qkv.device), num_warps=4, **pdl.pdl_kwargs(qkv.device))
    torch.autograd.graph.increment_version(history)


@triton.jit(do_not_specialize=("T",), do_not_specialize_on_alignment=("T",))
def _step_kernel(H, GATE, BETA, STATE, PRE, OUT, T,
                 C: tl.constexpr, KEY_DIM: tl.constexpr, HV: tl.constexpr, HK: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, OUTPUTS: tl.constexpr, PDL: tl.constexpr = False):
    block, head = tl.program_id(0), tl.program_id(1); pdl.start(PDL); pdl.wait(PDL)
    repeats = HV // HK
    key_head = head // repeats
    checkpoint_head = (head % repeats) * HK + key_head
    keys = tl.arange(0, DK)
    values = block * BV + tl.arange(0, BV)
    index = head * DK * DV + keys[:, None] * DV + values[None, :]
    if OUTPUTS:
        raw = tl.load(STATE + index)
        if T > 1:  # what the replay of an accepted prefix starts from
            tl.store(PRE + index, raw)
    else:
        raw = tl.load(PRE + index)
    state = raw.to(tl.float32)
    for token in range(T):
        row = token * C
        k = tl.load(H + row + KEY_DIM + key_head * DK + keys)
        v = tl.load(H + row + 2 * KEY_DIM + checkpoint_head * DV + values)
        state *= tl.load(GATE + token * HV + checkpoint_head)
        v = tl.load(BETA + token * HV + checkpoint_head) * (v - tl.sum(state * k[:, None], 0))
        state += k[:, None] * v[None, :]
        if OUTPUTS:
            q = tl.load(H + row + key_head * DK + keys)
            tl.store(OUT + token * HV * DV + checkpoint_head * DV + values, tl.sum(state * q[:, None], 0))
    tl.store(STATE + index, state)


@triton.jit(do_not_specialize=("eps", "Z_ROW"), do_not_specialize_on_alignment=("Z_ROW",))
def _out_norm_kernel(OUT, Z, GAMMA, Y, eps, DK: tl.constexpr, DV: tl.constexpr, PDL: tl.constexpr = False, Z_ROW=0, HV: tl.constexpr = 1):  # Z_ROW: values between two tokens of Z (its rows may be columns of a wider tensor), HV heads a token
    row = tl.program_id(0); pdl.start(PDL); pdl.wait(PDL)
    values = tl.arange(0, DV)
    o = tl.load(OUT + row * DV + values) * DK ** -0.5
    scale = tl.div_rn(1.0, tl.sqrt_rn(tl.sum(o * o) / DV + eps))
    gate = tl.load(Z + (row // HV) * Z_ROW + (row % HV) * DV + values).to(tl.float32)
    tl.store(Y + row * DV + values, tl.div_rn(o * scale * tl.load(GAMMA + values).to(tl.float32), 1.0 + libdevice.exp(-gate)))


@triton.jit(do_not_specialize=("T", "QKV_ROW"), do_not_specialize_on_alignment=("T", "QKV_ROW"))
def _conv_gates_rows_kernel(QKV, X, HISTORY, CONV_W, WA, WB, SSM_A, SSM_DT, H, GATE, BETA, SNAPSHOTS, T, A_BYTES, B_BYTES, QKV_ROW,
                            C: tl.constexpr, N: tl.constexpr, HV: tl.constexpr, QK_BLOCKS: tl.constexpr, BC: tl.constexpr, BN: tl.constexpr, CHUNKS: tl.constexpr, A_TYPE: tl.constexpr, B_TYPE: tl.constexpr, PDL: tl.constexpr = False):
    # As _conv_gates_kernel, the alpha and beta rows in any format of gguf_rows (GGUF blocks read in place), the gates of each token in programs of their own (the first
    # HV * T: a pass of several tokens takes the time of one), then the convolution: per block of channels, a program for the first three tokens and one for each other.
    program = tl.program_id(0); pdl.start(PDL); pdl.wait(PDL)
    if program < HV * T:
        head, token = program % HV, program // HV
        columns = tl.arange(0, BN)
        alpha_row = WA + head.to(tl.int64) * A_BYTES
        beta_row = WB + head.to(tl.int64) * B_BYTES
        a = tl.zeros((BN,), dtype=tl.float32)
        b = tl.zeros((BN,), dtype=tl.float32)
        for chunk in tl.static_range(CHUNKS):
            offset = chunk * BN + columns
            x = tl.load(X + token * N + offset).to(tl.float32)
            a += gguf_rows.values(alpha_row, offset, A_TYPE) * x
            b += gguf_rows.values(beta_row, offset, B_TYPE) * x
        alpha = tl.sum(a) + tl.load(SSM_DT + head).to(tl.float32)
        softplus = tl.where(alpha > 20., alpha, libdevice.log1p(libdevice.exp(alpha)))
        tl.store(GATE + token * HV + head, libdevice.exp(tl.load(SSM_A + head).to(tl.float32) * softplus))
        tl.store(BETA + token * HV + head, tl.div_rn(1.0, 1.0 + libdevice.exp(-tl.sum(b))))
    else:
        index = program - HV * T
        block, part = index % (C // BC), index // (C // BC)
        channels = block * BC + tl.arange(0, BC)
        first = channels * 4
        w0, w1 = tl.load(CONV_W + first).to(tl.float32), tl.load(CONV_W + first + 1).to(tl.float32)
        w2, w3 = tl.load(CONV_W + first + 2).to(tl.float32), tl.load(CONV_W + first + 3).to(tl.float32)
        if part == 0:
            # the first three tokens, whose taps come from the history, then the history after the pass; the other tokens, whose taps are the pass's own inputs, have a
            # program each (below): no other program reads or writes the history, and a pass of several tokens takes the time of three
            h0, h1 = tl.load(HISTORY + first).to(tl.float32), tl.load(HISTORY + first + 1).to(tl.float32)
            h2, h3 = tl.load(HISTORY + first + 2).to(tl.float32), tl.load(HISTORY + first + 3).to(tl.float32)
            for token in range(tl.minimum(T, 3)):
                x = tl.load(QKV + token * QKV_ROW + channels).to(tl.float32)
                y = w0 * h1 + w1 * h2 + w2 * h3 + w3 * x
                y = tl.div_rn(y, 1.0 + libdevice.exp(-y))
                if block < QK_BLOCKS:
                    y = y * tl.div_rn(1.0, tl.sqrt_rn(tl.sum(y * y) + 1e-6))
                tl.store(H + token * C + channels, y)
                h0, h1, h2, h3 = h1, h2, h3, _rounded(x, HISTORY)
                if token + 1 < T:  # what a commit of this prefix restores
                    snapshot = (token * C + channels) * 4
                    tl.store(SNAPSHOTS + snapshot, h0)
                    tl.store(SNAPSHOTS + snapshot + 1, h1)
                    tl.store(SNAPSHOTS + snapshot + 2, h2)
                    tl.store(SNAPSHOTS + snapshot + 3, h3)
            if T > 3:  # the last four inputs
                h0 = _rounded(tl.load(QKV + (T - 4) * QKV_ROW + channels).to(tl.float32), HISTORY)
                h1 = _rounded(tl.load(QKV + (T - 3) * QKV_ROW + channels).to(tl.float32), HISTORY)
                h2 = _rounded(tl.load(QKV + (T - 2) * QKV_ROW + channels).to(tl.float32), HISTORY)
                h3 = _rounded(tl.load(QKV + (T - 1) * QKV_ROW + channels).to(tl.float32), HISTORY)
            tl.store(HISTORY + first, h0)
            tl.store(HISTORY + first + 1, h1)
            tl.store(HISTORY + first + 2, h2)
            tl.store(HISTORY + first + 3, h3)
        else:
            late = part + 2
            t0 = _rounded(tl.load(QKV + (late - 3) * QKV_ROW + channels).to(tl.float32), HISTORY)
            t1 = _rounded(tl.load(QKV + (late - 2) * QKV_ROW + channels).to(tl.float32), HISTORY)
            t2 = _rounded(tl.load(QKV + (late - 1) * QKV_ROW + channels).to(tl.float32), HISTORY)
            u = tl.load(QKV + late * QKV_ROW + channels).to(tl.float32)
            r = w0 * t0 + w1 * t1 + w2 * t2 + w3 * u
            r = tl.div_rn(r, 1.0 + libdevice.exp(-r))
            if block < QK_BLOCKS:
                r = r * tl.div_rn(1.0, tl.sqrt_rn(tl.sum(r * r) + 1e-6))
            tl.store(H + late * C + channels, r)
            if late + 1 < T:
                place = (late * C + channels) * 4
                tl.store(SNAPSHOTS + place, t0)
                tl.store(SNAPSHOTS + place + 1, t1)
                tl.store(SNAPSHOTS + place + 2, t2)
                tl.store(SNAPSHOTS + place + 3, _rounded(u, HISTORY))


from optimum.quanto import QTensor  # noqa: E402

from shared.kernels import gguf_rows_triton as gguf_rows  # noqa: E402


def conv_gates_rows(qkv, x, history, conv_weight, weight_alpha, weight_beta, ssm_a, ssm_dt, h, gate, beta, snapshots):
    """As conv_gates, the alpha and beta weights in any format of gguf_rows."""
    tokens, channels = qkv.shape
    value_heads, columns = weight_alpha.shape
    head_dim = 128
    alpha_rows, alpha_type, alpha_bytes = gguf_rows.row_source(weight_alpha)
    beta_rows, beta_type, beta_bytes = gguf_rows.row_source(weight_beta)
    block_columns = 512
    _conv_gates_rows_kernel[(value_heads * tokens + channels // head_dim * (1 + max(tokens - 3, 0)),)](
        qkv, x, history, conv_weight, alpha_rows, beta_rows, ssm_a, ssm_dt, h, gate, beta, snapshots, tokens, alpha_bytes, beta_bytes, qkv.stride(0),
        channels, columns, value_heads, (channels - value_heads * head_dim) // head_dim, head_dim, block_columns, columns // block_columns, alpha_type, beta_type, PDL=pdl.enabled(qkv.device), num_warps=4,
        **pdl.pdl_kwargs(qkv.device))
    torch.autograd.graph.increment_version(history)


def step_norm(h, gate, beta, z, gamma, state, pre, y, eps, out=None):
    """h, gate, beta from conv_gates. state [1, value heads, key dim, value dim] (grouped heads) in place, keeping the state before a verification in pre; y [tokens, value heads * value dim] in checkpoint order
    (out: another tensor for the normed output, in its dtype, y then keeping the recurrence's)."""
    tokens, channels = h.shape
    _, value_heads, dim_k, dim_v = state.shape
    key_dim = (channels - value_heads * dim_v) // 2
    flag = pdl.enabled(h.device)
    _step_kernel[(dim_v // STEP_COLUMNS, value_heads)](h, gate, beta, state, pre, y, tokens, channels, key_dim, value_heads, key_dim // dim_k, dim_k, dim_v, STEP_COLUMNS, True, PDL=flag, num_warps=STEP_WARPS, **pdl.pdl_kwargs(h.device))
    _out_norm_kernel[(tokens * value_heads,)](y, z, gamma, y if out is None else out, eps, dim_k, dim_v, PDL=flag, Z_ROW=z.stride(0), HV=value_heads, num_warps=2, **pdl.pdl_kwargs(h.device))
    torch.autograd.graph.increment_version(state)


def step_replay(h, gate, beta, state, pre, tokens):
    """The state after the first tokens of the last verification, from the state before it."""
    _, value_heads, dim_k, dim_v = state.shape
    channels = h.shape[-1]
    key_dim = (channels - value_heads * dim_v) // 2
    _step_kernel[(dim_v // STEP_COLUMNS, value_heads)](h, gate, beta, state, pre, None, tokens, channels, key_dim, value_heads, key_dim // dim_k, dim_k, dim_v, STEP_COLUMNS, False, PDL=pdl.enabled(h.device),
                                                       num_warps=STEP_WARPS, **pdl.pdl_kwargs(h.device))
    torch.autograd.graph.increment_version(state)


class FusedReplay:
    """What a speculative verification leaves for the replay of an accepted prefix: the state before it, and the values of its tokens as the kernels exchange them. The values are not copied:
    the convolution writes them here."""

    def __init__(self, state, channels, tokens):
        value_heads = state.shape[1]
        self.tokens = tokens
        self.pre = torch.empty_like(state)
        self.h = state.new_empty((tokens, channels), dtype=torch.float32)
        self.gate = state.new_empty((tokens, value_heads), dtype=torch.float32)
        self.beta = state.new_empty((tokens, value_heads), dtype=torch.float32)

    def fits(self, state, tokens, *_dtypes):
        return self.tokens >= tokens and self.pre.shape == state.shape and self.pre.dtype == state.dtype and self.pre.device == state.device


def _float_output(module, x):
    """A GGUF projection with an FP32 output: the kernel's own product, without its conversion to the compute dtype. A row-scaled FP8 projection (an LM's, on the rows
    kernel): its FP32 output too."""
    weight = module.qweight
    if getattr(module, "_decode_rows", False):
        from shared.kernels import fp8_rows
        out = fp8_rows.linear(weight, x, torch.float32)
        return module(x).float() if out is None else out
    dtype, weight._gguf_default_dtype = weight._gguf_default_dtype, torch.float32
    try:
        return module(x)
    finally:
        weight._gguf_default_dtype = dtype


def _float_outputs(modules, x):
    """GGUF projections of one input with FP32 outputs, their activations quantized once (linear_group)."""
    from shared.qtypes.gguf import linear_group
    if any(getattr(module, "_decode_rows", False) for module in modules):
        return [_float_output(module, x) for module in modules]
    weights = [module.qweight for module in modules]
    dtypes = [weight._gguf_default_dtype for weight in weights]
    for weight in weights:
        weight._gguf_default_dtype = torch.float32
    try:
        return linear_group(modules, x)
    finally:
        for weight, dtype in zip(weights, dtypes):
            weight._gguf_default_dtype = dtype


def _joined_rows(first, second):
    """The raw rows of two GGUF projections stored one after the other (split views of one checkpoint tensor, as llama.cpp's [qkv | gate]): one byte view over
    both, else None. Checked at each call: MMGP may place the weights elsewhere between passes."""
    a, b = first.qweight, second.qweight
    if a._tensor_type != b._tensor_type or a._tensor_shape[1] != b._tensor_shape[1] or first.bias is not None or second.bias is not None:
        return None
    ra, rb = a._data, b._data
    if not (ra.is_contiguous() and rb.is_contiguous() and ra.dtype == rb.dtype == torch.uint8) or ra.data_ptr() + ra.numel() != rb.data_ptr():
        return None
    if ra.untyped_storage().data_ptr() != rb.untyped_storage().data_ptr():  # adjacent copies of separate tensors (an eager placement), not views of one
        return None
    return torch.as_strided(ra, (ra.numel() + rb.numel(),), (1,), ra.storage_offset())


def _fp8_joined(first, second, x):
    """The FP32 outputs of two row-scaled FP8 projections whose codes and scales are split views of one tensor, in one launch ([..., rows of first + rows of second]),
    or None. Checked at each call: MMGP may place the weights elsewhere between passes."""
    from shared.kernels import fp8_rows
    a, b = first.qweight, second.qweight
    da, db, sa, sb = a._data, b._data, a._scale.reshape(-1), b._scale.reshape(-1)
    if not (da.is_contiguous() and db.is_contiguous() and da.data_ptr() + da.numel() == db.data_ptr() and da.untyped_storage().data_ptr() == db.untyped_storage().data_ptr()
            and sa.dtype == sb.dtype and sa.data_ptr() + sa.numel() * sa.element_size() == sb.data_ptr() and sa.untyped_storage().data_ptr() == sb.untyped_storage().data_ptr()):
        return None
    library = fp8_rows._library(x.device)
    rows = x.reshape(-1, x.shape[-1])
    codes = torch.as_strided(da, (da.shape[0] + db.shape[0], da.shape[1]), (da.shape[1], 1), da.storage_offset())
    scales = torch.as_strided(sa, (sa.numel() + sb.numel(),), (1,), sa.storage_offset())
    if library is None or not library.supported(rows, codes, scales):
        return None
    return library.rows(rows, codes, scales, dtype=torch.float32).view(*x.shape[:-1], codes.shape[0])


def _qkv_gate(block, x):
    """The qkv and gate projections of x [1, rows, hidden], FP32: for one row, one launch over the checkpoint's [qkv | gate] rows where they are stored together and
    the fused GGUF path serves it (each output row as its own launch computes it); else two launches of one quantized input (the columns of a joined output of
    several rows would need copies: slower)."""
    from shared.qtypes.gguf import _fused_dtype, linear_fused
    if getattr(block.attn_qkv, "_decode_rows", False):  # row-scaled FP8: one launch over [qkv | gate] for one row where the checkpoint stores them together
        if x.shape[1] == 1:
            out = _fp8_joined(block.attn_qkv, block.attn_gate, x)
            if out is not None:
                qkv_rows = block.attn_qkv.qweight._data.shape[0]
                return out[0, :, :qkv_rows], out[0, :, qkv_rows:]
        return tuple(output[0] for output in _float_outputs((block.attn_qkv, block.attn_gate), x))
    joined = _joined_rows(block.attn_qkv, block.attn_gate) if x.shape[1] == 1 and _fused_dtype(block.attn_qkv, x) is not None and _fused_dtype(block.attn_gate, x) is not None else None
    if joined is None:
        return tuple(output[0] for output in _float_outputs((block.attn_qkv, block.attn_gate), x))
    qkv_rows, columns = block.attn_qkv.qweight._tensor_shape
    gate_rows = block.attn_gate.qweight._tensor_shape[0]
    out = linear_fused(x, joined, block.attn_qkv.qweight._tensor_type.name, [qkv_rows + gate_rows, columns], None, torch.float32, False)[0]
    return out[:, :qkv_rows], out[:, qkv_rows:]  # contiguous: one row


def eligible(block):
    """A block with separate GGUF projections and BF16 gates, heads as its checkpoint stores them, power-of-two head sizes, a sigmoid output gate. Other blocks keep the established kernels."""
    from shared.qtypes.gguf import GGUFWeightTensor
    return (block.attn_qkv is not None and block.attn_gate is not None and block.ssm_alpha is not None and block.conv_kernel_size == 4 and block.head_k_dim == block.head_v_dim == 128
            and all(isinstance(module.weight, GGUFWeightTensor) or getattr(module, "_decode_rows", False) for module in (block.attn_qkv, block.attn_gate, block.ssm_out))
            and block._gguf_v_head_reordered and block._gguf_ssm_param_reordered and not block._gguf_interleave_ssm_ab and not block._log_ssm_a
            and getattr(block.ssm_norm, "sigmoid_gate", False) and all(not isinstance(weight, QTensor) or gguf_rows.ggml_type(weight) in gguf_rows.TYPES for weight in (block.ssm_alpha.weight, block.ssm_beta.weight)))


def mixer(block, x, history, state, verify):
    """The mixer of a decoding pass (one row) or of a speculative verification, on x [1, rows, hidden]: FP32 output [1, rows, hidden]."""
    rows = x.shape[1]
    from shared.qtypes.gguf import branch_safe
    # a model on the LM decoding parts: q k v and the gate in one launch of their projection (its rows in WanGP's order of heads), every pass on the same weights
    joined = getattr(block, "_parts_qkv_gate", None)
    if joined is not None and block._stream_write is None:  # (with the output projection writing the streams: the two go together)
        joined = None
    branch = branches.fork(block._owner, x) if joined is None and rows > 1 and branch_safe((block.attn_qkv, block.attn_gate), x) else None  # one row: qkv and gate are one launch
    if joined is not None:
        parts, width = lm_parts.library(x.device), 2 * block.key_dim + block.value_dim
        out = parts.linear_fp8(x[0], joined[0], joined[1], parts.STORE_BF16, torch.empty(rows, joined[0].shape[0], dtype=torch.bfloat16, device=x.device))
        qkv, z = out[:, :width], out[:, width:]  # read where they are: the kernels below take the rows' spacing
    elif branch is None:
        qkv, z = _qkv_gate(block, x)
    else:  # the gate projection, read by the output norm alone, beside the qkv projection, the convolution and the recurrence
        with branch:
            z = _float_output(block.attn_gate, x)[0]
        qkv = _float_output(block.attn_qkv, x)[0]
    x = x[0]
    replay = block.speculative_replay if verify else None
    if replay is not None:
        h, gate, beta, pre = replay.h[:rows], replay.gate[:rows], replay.beta[:rows], replay.pre  # a window may be shorter than the buffers
    else:
        h = torch.empty(qkv.shape, dtype=torch.float32, device=qkv.device)
        gate = torch.empty((rows, block.num_v_heads), dtype=torch.float32, device=qkv.device)
        beta = torch.empty((rows, block.num_v_heads), dtype=torch.float32, device=qkv.device)
        pre = state
    dense = not any(isinstance(weight, QTensor) for weight in (block.ssm_alpha.weight, block.ssm_beta.weight))
    (conv_gates if dense else conv_gates_rows)(qkv, x, history, block.ssm_conv1d.weight, block.ssm_alpha.weight, block.ssm_beta.weight, block.ssm_a, block.ssm_dt, h, gate, beta, block.speculative_conv_state_buffer if verify else history)
    qkv = None
    if branch is not None:
        branch.join(z)
    y = torch.empty(z.shape, dtype=torch.float32, device=z.device)
    write = getattr(block, "_stream_write", None)  # the output projection adds its result to the residual streams itself (a model on the LM decoding parts): it reads BF16 rows
    rounded = torch.empty(z.shape, dtype=torch.bfloat16, device=z.device) if write is not None and "copies" in lm_parts.PARTS else None
    step_norm(h, gate, beta, z, block.ssm_norm.weight, state, pre, y, block.ssm_norm.eps, rounded)
    h = gate = beta = z = None
    if write is not None:
        from shared.llm_engines.lmgp.models.qwen4_exp import write_streams
        return write_streams(write, y.to(torch.bfloat16) if rounded is None else rounded)
    return _float_output(block.ssm_out, y[None])


from shared.kernels.triton_compilation_log import install_triton_compilation_logger
install_triton_compilation_logger()
from shared.kernels import pdl  # noqa: E402  (after the kernels: their source lines stay where Triton's cache keys saw them)
from shared.llm_engines.lmgp.layers import branches  # noqa: E402
from shared.kernels import lm_parts  # noqa: E402

