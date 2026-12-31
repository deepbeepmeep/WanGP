"""H3 denoiser fusions: modulation (native RMSNorm and BF16 rounding boundaries kept) and Q/K RMSNorm + RoPE."""
import triton
import triton.language as tl


def norm_modulate(x, norm, shift, scale, segments, dtype=None, *, rounded=False):
    """norm(x) (cast to dtype when given), then per segment (start, stop, row) x * (1 + scale[row]) + shift[row] with the roundings of
    the eager path in the output's dtype, one launch per run of consecutive segments (row_loop_triton.modulate_runs)."""
    from shared.kernels import row_loop_triton
    output = norm(x)
    if dtype is not None:
        output = output.to(dtype)
    return row_loop_triton.modulate_runs(output, shift, scale, segments, False, rounded=rounded)


# Line numbers of the kernels below are part of Triton's cache keys.
import torch
from triton.language.extra import libdevice
from shared.kernels.triton_tuner import LaunchTuner
from . import indexed_rope_triton as indexed_rope

_TUNER = LaunchTuner("wan2gp_h3_denoiser_kernels", 3, "H3")
_ROPE_CONFIGS = ((8, 1), (16, 2), (16, 4), (32, 4), (64, 8))
_TUNE_ROWS = 1 << 17  # cap tuning scratch
_ROPE_RUNTIME = ['ROWS', 'HEADS', 'SEQ', 'XB', 'XS', 'XH', 'RB', 'RS', 'RH', 'WH']


@triton.jit(do_not_specialize=_ROPE_RUNTIME, do_not_specialize_on_alignment=_ROPE_RUNTIME)
def _rms_rope(X, W, ROPE, ROWS, HEADS, SEQ, XB, XS, XH, RB, RS, RH, WH, EPS, RP: tl.constexpr, RC: tl.constexpr, D: tl.constexpr,
              PAIRS: tl.constexpr, BLOCK: tl.constexpr, INTERLEAVED: tl.constexpr, ROPE_FIRST: tl.constexpr, PER_HEAD: tl.constexpr,
              DP: tl.constexpr, ROUND_NORM: tl.constexpr = True, IDS=None):
    # D and PAIRS stay constexprs: head-dim classes shared by models (64, 128, ...); at runtime they cost 30 to 80 % (partner loads
    # no longer vectorized, specs/TRITON_SHAPE_RANGE_AUDIT_20261116.md)
    """Rows (batch, token, head) of Q or K, loaded whole (DP: D rounded up to a power of two): weighted RMSNorm in FP32 rounded to the
    activation dtype (the norm output), then the rotation of the first 2 * PAIRS channels in FP32 with one final rounding (cos / sin
    pairs of ROPE): channel p with p + PAIRS (split halves) or, INTERLEAVED, 2p with 2p + 1 (a complex table viewed as real); the other
    channels keep the norm output. ROPE_FIRST: the rotation first, then the norm of the rotated row, in FP32 with one final rounding.
    The weight is one row (D,), or with PER_HEAD a row per head (heads, D) at stride WH; RH: the head stride of a table with one
    rotation per head, 0 for one shared by the heads; PAIRS 0: the norm alone. 128-channel heads normalized first sum the
    squares as Comfy Kitchen does (lane sums of c, c + 32, c + 64, c + 96, then the lanes): its results bit for bit. ROUND_NORM False: no norm rounding."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = rows < ROWS
    head = rows % HEADS
    token = rows // HEADS
    seq = token % SEQ
    batch = token // SEQ
    c = tl.arange(0, DP)
    valid = ok[:, None] & (c < D)[None, :]
    base = batch * XB + seq * XS + head * XH
    ptr = X + base[:, None] + c[None, :]
    x = tl.load(ptr, valid, 0).to(tl.float32)
    rotated = c < 2 * PAIRS
    if INTERLEAVED:
        leading = c % 2 == 0
        partner = tl.where(rotated, c ^ 1, c)
        pair = c // 2
    else:
        leading = c < PAIRS
        partner = tl.where(leading, c + PAIRS, tl.where(rotated, c - PAIRS, c))
        pair = tl.where(leading, c, c - PAIRS)
    other = tl.load(X + base[:, None] + partner[None, :], valid, 0).to(tl.float32)
    if PER_HEAD:
        weight = tl.load(W + head[:, None] * WH + c[None, :], valid, 0).to(tl.float32)
        partner_weight = tl.load(W + head[:, None] * WH + partner[None, :], valid, 0).to(tl.float32)
    else:
        weight = tl.load(W + c, c < D, 0).to(tl.float32)[None, :]
        partner_weight = tl.load(W + partner, c < D, 0).to(tl.float32)[None, :]
    angle = batch[:, None] * RB + seq[:, None] * RS + head[:, None] * RH + pair[None, :] * RP
    mask = ok[:, None] & rotated[None, :]
    if IDS is not None:
        angle = indexed_rope.angle_offsets(IDS, seq, pair, mask, PAIRS)
    cos = tl.load(ROPE + angle, mask, 1.0).to(tl.float32)
    sin = tl.load(ROPE + angle + RC, mask, 0.0).to(tl.float32)
    first = leading[None, :]
    if ROPE_FIRST:
        r = tl.fma(tl.where(first, cos, sin), tl.where(first, x, other), tl.where(first, -sin, cos) * tl.where(first, other, x))
        r = tl.where(rotated[None, :], r, x)
        inv = libdevice.rsqrt(tl.sum(r * r, 1) / D + EPS)[:, None]
        tl.store(ptr, r * inv * weight, valid)
    else:
        if D == 128:
            lanes = tl.reshape(tl.permute(tl.reshape(x, (BLOCK, 4, 32)), 0, 2, 1), (BLOCK, 32, 2, 2))  # variadic dims: Triton 3.2 rejects the tuple form
            even, odd = tl.split(lanes)
            x0, x2 = tl.split(even)
            x1, x3 = tl.split(odd)
            total = tl.sum(tl.fma(x3, x3, tl.fma(x2, x2, tl.fma(x1, x1, x0 * x0))), 1)
        else:
            total = tl.sum(x * x, 1)
        inv = libdevice.rsqrt(total / D + EPS)[:, None]
        y = (x * inv * weight).to(X.dtype.element_ty).to(tl.float32) if ROUND_NORM else x * inv * weight
        other = (other * inv * partner_weight).to(X.dtype.element_ty).to(tl.float32) if ROUND_NORM else other * inv * partner_weight
        out = tl.fma(tl.where(first, cos, sin), tl.where(first, y, other), tl.where(first, -sin, cos) * tl.where(first, other, y))
        tl.store(ptr, tl.where(rotated[None, :], out, y), valid)


def rms_rope_(x, weight, rope, eps, *, interleaved=False, rope_first=False, round_norm=True):
    """In place on Q or K (batch, tokens, heads, head_dim), any strides with contiguous channels (views of a fused projection); weight:
    the RMSNorm weight (head_dim,), or one per head (heads, head_dim); rope: (1 | batch, tokens, 1 | heads, pairs, 2) cos / sin of the
    rotation of the first 2 * pairs channels (one table for all heads, or one per head), split halves or interleaved pairs (2p, 2p + 1: a
    complex table viewed as real), None for the norm alone; rope_first: the rotation before the norm (both in FP32, rounded once); round_norm False: norm and rotation rounded once."""
    batch, seq, heads, dim = x.shape
    rope, offsets, pairs = indexed_rope.unpack(rope)
    rope_strides = (0, 0, 0, 0, 0) if rope is None else (0 if rope.shape[0] == 1 else rope.stride(0), rope.stride(1), rope.stride(2) if rope.shape[2] > 1 else 0,
                                                         rope.stride(3), rope.stride(4))
    per_head = weight.dim() == 2

    def launch(xx, config):
        block, warps = config
        rows = xx.shape[0] * xx.shape[1] * heads
        _rms_rope[(triton.cdiv(rows, block),)](xx, weight, xx if rope is None else rope, rows, heads, xx.shape[1], *xx.stride()[:3], *rope_strides[:3],
                                               weight.stride(0) if per_head else 0, eps, *rope_strides[3:], dim, pairs, block,
                                               interleaved, rope_first, per_head, triton.next_power_of_2(dim), round_norm, IDS=offsets,
                                               num_warps=warps, enable_fp_fusion=False)

    def prepare_scratch():  # a copy of the first rows, in the head layout of x
        tokens = max(1, min(seq, _TUNE_ROWS // heads))
        scratch = x.new_empty((1, tokens, heads, x.stride(2)))[..., :dim]
        scratch.copy_(x[:1, :tokens])
        return lambda config: launch(scratch, config)

    variant = ("|F" if rope_first else "") + ("|H" if per_head else "") + ("" if round_norm else "|R1")
    if offsets is not None:
        variant += "|indexed"
    # no head count in the identity: every Attention Head Split level (group size) reuses one launch configuration, compiling nothing
    config = _TUNER.config("rms_rope", f"{x.dtype}|d{dim}|p{pairs}|s{x.stride(2)}|I{int(interleaved)}{variant}", x.device, _ROPE_CONFIGS,
                           prepare_scratch, batch * seq * heads >= _TUNE_ROWS)
    launch(x, config)
    torch.autograd.graph.increment_version(x)
    return x


from shared.kernels.triton_compilation_log import install_triton_compilation_logger
install_triton_compilation_logger()


@triton.jit(do_not_specialize=['N', 'MOD_STRIDE'], do_not_specialize_on_alignment=['N', 'MOD_STRIDE'])
def _scale_shift(X, SCALE, SHIFT, Y, N, MOD_STRIDE, D, PER_TOKEN: tl.constexpr, BLOCK: tl.constexpr, DIVIDES: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    # A grid row owns one conditioning row and all tokens that borrow it.
    # No runtime integer divisions are needed to recover batch/frame indices.
    group = tl.program_id(1).to(tl.int64)
    offset = group * N + i
    if PER_TOKEN:
        s = i
    elif DIVIDES:  # BLOCK divides the width D (runtime): the program's columns, from its index alone
        s = group * MOD_STRIDE + (tl.program_id(0) % (D // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    else:
        s = group * MOD_STRIDE + i % D
    x = tl.load(X + offset, i < N, 0).to(tl.float32)
    scale = tl.load(SCALE + s, i < N, 0).to(tl.float32)
    shift = tl.load(SHIFT + s, i < N, 0).to(tl.float32)
    factor = (1.0 + scale).to(X.dtype.element_ty).to(tl.float32)
    value = (x * factor).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + offset, value + shift, i < N)


def scale_shift(x, scale, shift, in_place):
    out = x if in_place else torch.empty_like(x)
    per_token = scale.shape[1] == x.shape[1] and scale.is_contiguous()  # strided per-token rows go through the row groups
    groups = 1 if per_token else scale.shape[0] * scale.shape[1]
    size = x.numel() // groups
    block, divides = scale_shift_block(x.shape[2], per_token)
    _scale_shift[(triton.cdiv(size, block), groups)](
        x, scale, shift, out, size, modulation_stride(scale), x.shape[2], per_token, block, divides,
        enable_fp_fusion=False)
    if in_place:
        torch.autograd.graph.increment_version(out)
    return out


@triton.jit
def _axis_row(token, AXIS: tl.constexpr, G0, G1, G2):
    # The token's position along grid axis AXIS (0: first, 1: second, else: third) whose frequency table the kernel reads.
    if AXIS == 0:
        row = token // (G1 * G2) % G0
    elif AXIS == 1:
        row = token // G2 % G1
    else:
        row = token % G2
    return row


def _axis_ids(rope_axes):
    """The grid axis of each frequency table as three constexpr ints (a constexpr tuple is not subscriptable on Triton 3.2)."""
    return tuple(rope_axes) + (0,) * (3 - len(rope_axes))


def scale_shift_block(width, per_token):
    """(BLOCK, DIVIDES) of _scale_shift: the largest power of two up to 1024 dividing the width (a program's columns then come from its
    index, no division per element), 1024 and a modulo per element for widths not divisible by 128."""
    block = width & -width
    return (1024, False) if per_token or block < 128 else (min(block, 1024), True)


def modulation_stride(scale):
    """Elements between consecutive modulation rows: LTX hands unbind views of a (B, T, K, D) projection, stride K * D."""
    return scale.stride(1) if scale.shape[1] > 1 else scale.stride(0)


@triton.jit(do_not_specialize=['N', 'TOKENS', 'WIDTH', 'G0', 'G1', 'G2', 'BATCH_STRIDE', 'HEAD_START', 'TOKEN0', 'STEP', 'PAD', 'FREQ_WIDTH'], do_not_specialize_on_alignment=['N', 'TOKENS', 'WIDTH', 'G0', 'G1', 'G2', 'BATCH_STRIDE', 'HEAD_START', 'TOKEN0', 'STEP', 'PAD', 'FREQ_WIDTH'])
def _split_rope(X, C0, S0, C1, S1, C2, S2, N, TOKENS,
                WIDTH, HALF: tl.constexpr, PAD,
                AXES: tl.constexpr, G0, G1, G2, A0: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr,
                FREQ_WIDTH, BATCH_STRIDE, HEAD_START,
                FP32: tl.constexpr, BLOCK: tl.constexpr, COUNTER=None, TOKEN0=0, STEP=0, HAS_COUNTER: tl.constexpr = False,
                HEAD_STEP: tl.constexpr = 0):
    # X's tokens are the layout's tokens from TOKEN0 (+ counter * STEP: a CUDA graph loop's turn), the tables the layout's own
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    f = i % (WIDTH // 2)
    token = i // (WIDTH // 2) % TOKENS
    batch = i // (WIDTH // 2) // TOKENS
    head, local = f // HALF, f % HALF
    offset = batch * BATCH_STRIDE + token * WIDTH + head * HALF * 2 + local
    token = token + TOKEN0
    if HAS_COUNTER:
        if HEAD_STEP:
            HEAD_START = HEAD_START + tl.load(COUNTER) * HEAD_STEP
        else:
            token = token + tl.load(COUNTER) * STEP
    f = f + HEAD_START * HALF
    axis = (f - PAD) % AXES
    col = (f - PAD) // AXES
    c = tl.full((BLOCK,), 1.0, tl.float32)
    s = tl.full((BLOCK,), 0.0, tl.float32)
    for a in tl.static_range(AXES):
        valid = (i < N) & (f >= PAD) & (axis == a)
        if a == 0:
            row = _axis_row(token, A0, G0, G1, G2)
            cv = tl.load(C0 + row * FREQ_WIDTH + col, valid, 0).to(tl.float32)
            sv = tl.load(S0 + row * FREQ_WIDTH + col, valid, 0).to(tl.float32)
        elif a == 1:
            row = _axis_row(token, A1, G0, G1, G2)
            cv = tl.load(C1 + row * FREQ_WIDTH + col, valid, 0).to(tl.float32)
            sv = tl.load(S1 + row * FREQ_WIDTH + col, valid, 0).to(tl.float32)
        else:
            row = _axis_row(token, A2, G0, G1, G2)
            cv = tl.load(C2 + row * FREQ_WIDTH + col, valid, 0).to(tl.float32)
            sv = tl.load(S2 + row * FREQ_WIDTH + col, valid, 0).to(tl.float32)
        c = tl.where(valid, cv, c)
        s = tl.where(valid, sv, s)
    x0 = tl.load(X + offset, i < N, 0).to(tl.float32)
    x1 = tl.load(X + offset + HALF, i < N, 0).to(tl.float32)
    # CUDA rounding intrinsics preserve the existing path's denormal behavior
    # and prevent packed arithmetic substitutions. HIP has no matching libdevice
    # intrinsics; dispatch keeps this path on the validated NVIDIA SM120 target.
    a, b = libdevice.mul_rn(x0, c), libdevice.mul_rn(x1, c)
    if not FP32:
        a = a.to(X.dtype.element_ty).to(tl.float32)
        b = b.to(X.dtype.element_ty).to(tl.float32)
    # Preserve the native grouped layout's padding in every head group.
    valid = (i < N) & (((head + HEAD_START) % AXES != 0) | (local >= PAD))
    tl.store(X + offset, libdevice.sub_rn(a, libdevice.mul_rn(x1, s)), valid)
    tl.store(X + offset + HALF, libdevice.add_rn(b, libdevice.mul_rn(x0, s)), valid)


def split_rope(x, cache, layout, head_start=0, dim_head=None, token0=0, counter=None, step=0, head_step=0):
    """x's tokens: the layout's from token0 (+ counter * step, the counter on the device: a CUDA graph loop's turn), its whole tables."""
    cos, sin = layout.axis_cos, layout.axis_sin
    pointers = tuple(value for a in range(3) for value in (cos[min(a, len(cos)-1)], sin[min(a, len(sin)-1)]))
    size = x.numel() // 2
    return _split_rope[(triton.cdiv(size, 256),)](
        x, *pointers, size, x.shape[1], x.shape[2], (dim_head or x.shape[2] // cache.num_attention_heads) // 2,
        cache.pad_size, len(cos), *(layout.grid_sizes + (1,) * (3 - len(layout.grid_sizes))), *_axis_ids(cache.rope_axes), cos[0].shape[1],
        x.stride(0), head_start, cache.use_fp32_freqs, 256, counter, token0, step, counter is not None, head_step, enable_fp_fusion=False)

@triton.jit(do_not_specialize=['TOKENS', 'WIDTH', 'X_BATCH', 'X_TOKEN', 'S_BATCH', 'S_TOKEN'],
            do_not_specialize_on_alignment=['TOKENS', 'WIDTH', 'X_BATCH', 'X_TOKEN', 'S_BATCH', 'S_TOKEN'])
def _mean_square_scale(X, SQUARES, WEIGHT, TOKENS, WIDTH, X_BATCH, X_TOKEN, S_BATCH, S_TOKEN, EPS, BLOCK: tl.constexpr, SINGLE_ROUND: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    batch, token = row // TOKENS, row % TOKENS
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = column < WIDTH
    inverse = libdevice.rsqrt(tl.load(SQUARES + batch * S_BATCH + token * S_TOKEN) + EPS)
    pointer = X + batch * X_BATCH + token * X_TOKEN + column
    scaled = tl.load(pointer, valid, 0).to(tl.float32) * inverse
    if not SINGLE_ROUND:  # Two in-place multiplies round the intermediate. A fused RMSNorm rounds only at the store.
        scaled = scaled.to(X.dtype.element_ty).to(tl.float32)
    tl.store(pointer, (scaled * tl.load(WEIGHT + column, valid, 0).to(tl.float32)).to(X.dtype.element_ty), valid)


def mean_square_scale_(rows, squares, eps, weight, *, single_round=False):
    """rows (B, T, C, channels contiguous) scaled in place by rsqrt(squares + eps) (squares (B, T, 1) FP32), then by weight (C)."""
    block = min(1024, triton.next_power_of_2(rows.shape[2]))
    _mean_square_scale[(rows.shape[0] * rows.shape[1], triton.cdiv(rows.shape[2], block))](
        rows, squares, weight, rows.shape[1], rows.shape[2], rows.stride(0), rows.stride(1), squares.stride(0), squares.stride(1), eps, block,
        single_round, enable_fp_fusion=False)
    torch.autograd.graph.increment_version(rows)
    return rows


@triton.jit(do_not_specialize=['N'], do_not_specialize_on_alignment=['N'])
def _square_scale(X, N, INVERSE, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0)
    tl.store(X + i, (x * x) * INVERSE, i < N)


def square_div_(x, count):
    """x (FP32, contiguous) = x.square_().div_(count) in place, with PyTorch's roundings: its division by a number multiplies by the
    FP32 reciprocal."""
    inverse = 1.0 / count  # The host scalar is passed as FP32. No device tensor or scalar read during capture.
    _square_scale[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), inverse, 1024, enable_fp_fusion=False)
    torch.autograd.graph.increment_version(x)
    return x


@triton.jit
def _head_inv_rms128(value, eps, BLOCK: tl.constexpr):
    # Match the FP32 CUDA vectorized RMSNorm for 128 channels. Each of 32 lanes
    # starts with four consecutive elements. Reduce halves in descending order.
    # A generic tl.sum changes the order with the launch layout.
    even, odd = tl.split(tl.reshape(value, (BLOCK, 32, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    partial = tl.fma(x3, x3, tl.fma(x2, x2, tl.fma(x1, x1, x0 * x0)))
    for level in tl.static_range(5):
        left, right = tl.split(tl.permute(tl.reshape(partial, (BLOCK, 2, 16 >> level)), (0, 2, 1)))
        partial = left + right
    return libdevice.rsqrt(tl.reshape(partial, (BLOCK,)) * (1.0 / 128) + eps)


@triton.jit(do_not_specialize=["T", "H", "XB", "XT", "XH", "OB", "OT", "OH", "RB", "RT", "RH"])
def _rounded_rope(X, OUT, ROPE, BIAS, T, H, XB, XT, XH, OB, OT, OH, RB, RT, RH, RP: tl.constexpr, RC: tl.constexpr,
                  D: tl.constexpr, INTERLEAVED: tl.constexpr, BLOCK: tl.constexpr, WEIGHT=None, EPS=0., SAVE: tl.constexpr = False):
    channel = tl.arange(0, D)
    if WEIGHT is not None:
        # Contiguous head rows and a common contiguous table. Keep the four
        # adjacent channels in each lane instead of gathering strided heads.
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        offset = (tl.program_id(1) * (T * H) + row) * D
        src = X + offset[:, None]
        dst = OUT + offset[:, None]
        angle_offset = row // H * D
        mask = (row < T * H)[:, None]
    else:
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        batch = tl.program_id(1).to(tl.int64)
        token, head = row // H, row % H
        src = X + (batch * XB + token * XT + head * XH)[:, None]
        dst = OUT + (batch * OB + token * OT + head * OH)[:, None]
        angle_offset = batch * RB + token * RT + head * RH
        mask = (token < T)[:, None]
    value = tl.load(src + channel[None, :], mask, 0).to(OUT.dtype.element_ty).to(tl.float32)
    if WEIGHT is not None:
        inv = _head_inv_rms128(value, EPS, BLOCK)
        value = ((value * inv[:, None]) * tl.load(WEIGHT + channel).to(tl.float32)[None, :]).to(OUT.dtype.element_ty)
        if SAVE:
            tl.store(src + channel[None, :], value, mask)
        value = value.to(tl.float32)
    pair = channel // 2 if INTERLEAVED else channel % (D // 2)
    leading = channel % 2 == 0 if INTERLEAVED else channel < D // 2
    partner = channel ^ 1 if INTERLEAVED else channel ^ (D // 2)
    other = tl.gather(value, tl.broadcast_to(partner[None, :], (BLOCK, D)), 1)
    angle = ROPE + angle_offset[:, None] + pair[None, :] * RP
    cosine = tl.load(angle, mask, 0).to(tl.float32)
    sine = tl.load(angle + RC, mask, 0).to(tl.float32)
    # Match paired_rope_'s FP32 products at cancellation and at the final 16-bit rounding boundary.
    rotated = libdevice.add_rn(libdevice.mul_rn(value, cosine), libdevice.mul_rn(tl.where(leading, -other, other), sine))
    if BIAS is not None:
        # The unfused add reads a rounded projection, including at ties.
        rotated = rotated.to(OUT.dtype.element_ty).to(tl.float32) + tl.load(BIAS + channel).to(tl.float32)[None, :]
    tl.store(dst + channel[None, :], rotated, mask)


_HEAD_TUNER = LaunchTuner("wan2gp_rounded_head_norm", 2, "Rounded RMSNorm + RoPE")


def rounded_rope_(out, source, rope, interleaved, bias=None, rms=None):
    batch, tokens, heads, dim = out.shape
    def launch(target, values, config):
        block, warps = config
        _rounded_rope[(triton.cdiv(target.size(1) * heads, block), target.size(0))](
            values, target, rope, bias, target.size(1), heads, *values.stride()[:3], *target.stride()[:3],
            0 if rope.size(0) == 1 else rope.stride(0), rope.stride(1), 0 if rope.size(2) == 1 else rope.stride(2),
            *rope.stride()[3:], dim, interleaved, block, *(rms or ()), num_warps=warps, enable_fp_fusion=False)
    def scratch():
        size = min(tokens, max(1, _TUNE_ROWS // heads))
        values = source[:1, :size]
        if rms:
            # The key kernel writes normalized keys back into its source.
            values = values.clone()
        target = values if rms and not rms[2] else torch.empty((1, size, heads, dim), dtype=out.dtype, device=out.device)
        return lambda config: launch(target, values, config)
    if rms:
        identity = f"{source.dtype}|{rms[0].dtype}|{dim}|bias{int(bias is not None)}|save{int(rms[2])}"
        config = _HEAD_TUNER.config("rounded_rms", identity, out.device, ((8, 4), (16, 4), (4, 4)), scratch, tokens * heads >= 16384)
    else:
        config = _TUNER.config("rounded_rope", f"{source.dtype}|{out.dtype}|{dim}|{int(interleaved)}",
                               out.device, _ROPE_CONFIGS, scratch, batch * tokens * heads >= _TUNE_ROWS)
    launch(out, source, config)
    torch.autograd.graph.increment_version(out)
    if rms and rms[2]:
        torch.autograd.graph.increment_version(source)


@triton.jit(do_not_specialize=["ROWS", "XR", "OR"], do_not_specialize_on_alignment=["ROWS"])
def _swiglu7(X, OUT, ROWS, XR, OR, HALF: tl.constexpr, BLOCK: tl.constexpr, INTERLEAVED: tl.constexpr):
    """ops.swiglu7 in one pass: gate clamped at 7, linear to +-7 plus 1, gate * sigmoid(1.702 gate) * linear in
    FP32 with the PyTorch ops' roundings (IEEE division and expf in the sigmoid, the products in its order), rounded once."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < HALF
    gate_cols = 2 * cols if INTERLEAVED else cols
    linear_cols = 2 * cols + 1 if INTERLEAVED else cols + HALF
    gate = tl.minimum(tl.load(X + row * XR + gate_cols, mask, 0).to(tl.float32), 7.0)
    linear = tl.minimum(tl.maximum(tl.load(X + row * XR + linear_cols, mask, 0).to(tl.float32), -7.0), 7.0) + 1.0
    scaled = gate * 1.702
    sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-scaled))
    tl.store(OUT + row * OR + cols, (sigmoid * gate * linear).to(OUT.dtype.element_ty), mask)


def swiglu7(rows, out, *, interleaved=True):
    """rows [N, 2H] (16-bit, gate / linear interleaved or in halves) -> out [N, H]."""
    half = out.shape[1]
    block = min(1024, triton.next_power_of_2(half))
    _swiglu7[(rows.shape[0], triton.cdiv(half, block))](rows, out, rows.shape[0], rows.stride(0), out.stride(0), half, block, interleaved,
                                                         num_warps=4, enable_fp_fusion=False)
    return out


_RMS_TUNER = LaunchTuner("wan2gp_row_mean_square_scale", 1, "Row Mean-Square Scale")


@triton.jit
def _row_mean_square_scale(X, WEIGHT, EPS, ROPE, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # Match the FP32 CUDA mean of contiguous 1536- and 3072-wide rows. A single warp accumulates
    # four adjacent channels per lane, in 128-channel strides, then reduces across lanes.
    # The single warp and the order of the four accumulators are part of the arithmetic.
    base = tl.program_id(0) * WIDTH
    col = tl.arange(0, 128)
    sums = tl.full((128,), 0., tl.float32)
    for i in tl.static_range(WIDTH // 128):
        x = tl.load(X + base + i * 128 + col).to(tl.float32)
        sums = libdevice.add_rn(sums, libdevice.mul_rn(x, x))
    even, odd = tl.split(tl.reshape(sums, (32, 2, 2)))
    x0, x2 = tl.split(even)
    x1, x3 = tl.split(odd)
    mean = tl.sum(x0 + x1 + x2 + x3, axis=0) * (1.0 / WIDTH)
    inverse = libdevice.rsqrt(libdevice.add_rn(mean, EPS))
    for i in tl.static_range(WIDTH // BLOCK):
        offset = i * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(X + base + offset).to(tl.float32)
        weight = tl.load(WEIGHT + offset).to(tl.float32)
        scaled = (value * inverse).to(X.dtype.element_ty).to(tl.float32)
        scaled = scaled * weight
        if ROPE is not None:
            # Interleaved 128-wide heads share this token's phase. Round the
            # weighted result before the four separate FP32 products.
            value16 = scaled.to(X.dtype.element_ty).to(tl.float32)
            a, b = tl.split(tl.reshape(value16, (BLOCK // 2, 2)))
            angle = tl.load(ROPE + tl.program_id(0) * 128 + offset % 128)
            co, si = tl.split(tl.reshape(angle, (BLOCK // 2, 2)))
            left = libdevice.add_rn(libdevice.mul_rn(a, co), libdevice.mul_rn(-b, si))
            right = libdevice.add_rn(libdevice.mul_rn(b, co), libdevice.mul_rn(a, si))
            scaled = tl.reshape(tl.join(left, right), (BLOCK,))
        tl.store(X + base + offset, scaled)


def row_mean_square_scale_(rows, eps, weight, rope=None):
    width = rows.shape[-1]
    count = rows.numel() // width

    def launch(x, config):
        _row_mean_square_scale[(x.numel() // width,)](x, weight, eps, rope, width, config[0], num_warps=1, enable_fp_fusion=False)

    def scratch():
        sample = rows.view(-1, width)[:2048].clone()
        return lambda config: launch(sample, config)

    # Tune just the second pass. Changing the warp count would change the reduction order.
    choices = tuple((size,) for size in (1024, 512, 256) if width % size == 0)
    variant = f"{rows.dtype}|{weight.dtype}|{width}" + ("|interleaved" if rope is not None else "")
    config = _RMS_TUNER.config("row_mean_square_scale", variant, rows.device,
                               choices, scratch, count >= 256)
    launch(rows, config)
    torch.autograd.graph.increment_version(rows)
    return rows


@triton.jit
def _frame_transform(X, M, N, X_ROW, X_HEAD, M_FRAME, M_ROW: tl.constexpr, M_COL: tl.constexpr,
                     HEADS: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    frame = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = (frame * N + i) // (GROUPS * HEADS)
    src = X + row.to(tl.int64) * X_ROW + (i // GROUPS % HEADS) * X_HEAD + (i % GROUPS) * 4
    a = tl.load(src, i < N, 0).to(tl.float32)
    b = tl.load(src + 1, i < N, 0).to(tl.float32)
    c = tl.load(src + 2, i < N, 0).to(tl.float32)
    d = tl.load(src + 3, i < N, 0).to(tl.float32)
    for col in tl.static_range(4):
        m = M + frame * M_FRAME + col * M_COL
        v = a * tl.load(m)
        v = tl.fma(b, tl.load(m + M_ROW), v)
        v = tl.fma(c, tl.load(m + 2 * M_ROW), v)
        v = tl.fma(d, tl.load(m + 3 * M_ROW), v)
        tl.store(src + col, v, i < N)


def frame_transform_4x4_(x, matrices, frame_rows):
    heads, groups = x.size(2), x.size(3) // 4
    count = frame_rows * heads * groups
    _frame_transform[(triton.cdiv(count, 128), len(matrices))](
        x, matrices, count, x.stride(1), x.stride(2), *matrices.stride(), heads, groups, 128)
    torch.autograd.graph.increment_version(x)
    return x


@triton.jit
def _interleaved_grid_rope(X, A0, A1, A2, START, BATCH_STRIDE, TOKEN_STRIDE, HEAD_STRIDE,
                           H: tl.constexpr, Y: tl.constexpr, W: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr,
                           D: tl.constexpr, FP32: tl.constexpr, BLOCK: tl.constexpr):
    # One token, a tile of heads. Axes store adjacent (cos, sin) pairs and
    # are shared by all heads, including when attention projects a head range.
    pid = tl.program_id(0)
    row = pid // tl.cdiv(H, BLOCK)
    token = row + START
    head = pid % tl.cdiv(H, BLOCK) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, D)
    end = D0 + D1
    f = tl.load(A0 + token // (Y * W) * D0 + col, col < D0, 0)
    y = tl.load(A1 + (token // W % Y) * D1 + (col - D0), (col >= D0) & (col < end), 0)
    x = tl.load(A2 + (token % W) * (D - end) + (col - end), col >= end, 0)
    angles = tl.where(col < D0, f, tl.where(col < end, y, x))
    c, s = tl.split(tl.reshape(angles.to(tl.float32), (D // 2, 2)))
    base = X + tl.program_id(1).to(tl.int64) * BATCH_STRIDE + row.to(tl.int64) * TOKEN_STRIDE
    ptr = base + head[:, None] * HEAD_STRIDE + col[None, :]
    values = tl.load(ptr, head[:, None] < H, 0).to(tl.float32)
    even, odd = tl.split(tl.reshape(values, (BLOCK, D // 2, 2)))
    a = libdevice.mul_rn(even, c[None, :])
    b = libdevice.mul_rn(odd, c[None, :])
    if not FP32:  # in-place mul_ rounds before addcmul_ in the activation dtype
        a = a.to(X.dtype.element_ty).to(tl.float32)
        b = b.to(X.dtype.element_ty).to(tl.float32)
    lo = libdevice.sub_rn(a, libdevice.mul_rn(odd, s[None, :]))
    hi = libdevice.add_rn(b, libdevice.mul_rn(even, s[None, :]))
    tl.store(ptr, tl.reshape(tl.join(lo, hi), (BLOCK, D)), head[:, None] < H)


def interleaved_grid_rope_(x, axes, token_start):
    batch, tokens, heads, dim = x.shape
    block = min(8, triton.next_power_of_2(heads))
    _interleaved_grid_rope[(tokens * triton.cdiv(heads, block), batch)](
        x, *axes, token_start, *x.stride()[:3], heads, axes[1].size(0), axes[2].size(0),
        2 * axes[0].size(1), 2 * axes[1].size(1), dim, axes[0].dtype == torch.float32,
        block, num_warps=4, enable_fp_fusion=False)
