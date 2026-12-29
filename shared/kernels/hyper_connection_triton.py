# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Written for the LM engine with ideas of Strata (MIT License, https://github.com/Niko1221/Strata): the kernels of a hyper-connection read their weights once.
"""Fused kernels of hyper-connections (parallel residual streams mixed through a low-rank gate) and of softmax routers, for decoding and verification passes (a few rows): BF16
projections with float32 activations and accumulation, float32 norms and streams, one launch per weight pass instead of about 25 small operations. Compiled once per model: the row
count is the grid, never a specialization. Passes of many rows (prompts) keep BLAS for the projections and fuse what surrounds them: the injection and the norm in one pass over the streams, the gate and the mean in another."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from shared.kernels.triton_compilation_log import install_triton_compilation_logger

MAX_ROWS = 16  # larger passes (prompt processing) keep the PyTorch path

# Launch configurations: rows per program, columns per tile, warps
DOWN_CONFIG = (4, 2048, 8)
UP_CONFIG = (8, 64, 4)  # columns of the output per program, tile of the rank, warps
ROUTER_CONFIG = (4, 512, 4)


@triton.jit
def _sigmoid(x):
    return tl.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _silu(x):
    return tl.div_rn(x, 1.0 + libdevice.exp(-x))


@triton.jit
def _norm_kernel(STATE, NEXT, OUTPUT, WEIGHTS, NORM, NORMED, LOW, EPS, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, FOLD: tl.constexpr, HAS_LOW: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = False):
    """RMS norm of a stream of a row, weighted; with FOLD, the output of the mixer before it injected first (combine); with HAS_LOW, in BF16 as well, for projections."""
    token, stream = tl.program_id(0), tl.program_id(1); pdl.start(PDL)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < HIDDEN
    base = token * (STREAMS * HIDDEN) + stream * HIDDEN + offsets
    norm = tl.load(NORM + stream * HIDDEN + offsets, mask=mask, other=0.0); pdl.wait(PDL); x = tl.load(STATE + base, mask=mask, other=0.0)
    if FOLD:
        x = x + tl.load(OUTPUT + token * HIDDEN + offsets, mask=mask, other=0.0).to(tl.float32) * tl.load(WEIGHTS + token * STREAMS + stream)
        tl.store(NEXT + base, x, mask=mask)
    scale = tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(x * x, 0), float(HIDDEN)) + EPS))
    normed = x * scale * norm
    tl.store(NORMED + base, normed, mask=mask)
    if HAS_LOW:
        tl.store(LOW + base, normed.to(tl.bfloat16), mask=mask)


@triton.jit
def _mix_kernel(GATE, NORMED, MIXED, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, COLUMNS: tl.constexpr):
    """COLUMNS columns of the mix of a row: each stream's normed value behind the sigmoid of its gate, then their mean, one rounding to the output's dtype."""
    chunk, token = tl.program_id(0), tl.program_id(1)
    index = tl.arange(0, STREAMS * COLUMNS)
    places = token * (STREAMS * HIDDEN) + index // COLUMNS * HIDDEN + chunk * COLUMNS + index % COLUMNS
    gated = tl.load(NORMED + places) * _sigmoid(tl.load(GATE + places).to(tl.float32))
    mixed = tl.div_rn(tl.sum(tl.reshape(gated, (STREAMS, COLUMNS)), 0), float(STREAMS))
    tl.store(MIXED + token * HIDDEN + chunk * COLUMNS + tl.arange(0, COLUMNS), mixed.to(MIXED.dtype.element_ty))


@triton.jit
def _down_kernel(NORMED, W_DOWN, W_INJECT, LOW, INJECT, RANK: tl.constexpr, WIDTH: tl.constexpr, STREAMS: tl.constexpr, GROUPS: tl.constexpr, M: tl.constexpr, N: tl.constexpr, FULL: tl.constexpr):
    """One group of rows of the low-rank projection (silu of the dot over the streams), the last group being the rows of the inject weights (2 sigmoid of the same)."""
    group, token = tl.program_id(0), tl.program_id(1)
    inject = group >= GROUPS
    rows = (tl.where(inject, group - GROUPS, group) * M + tl.arange(0, M)).to(tl.int64)
    weight = tl.where(inject, W_INJECT, W_DOWN)
    valid = tl.where(inject, rows < STREAMS, rows < RANK)
    row_offsets = rows[:, None] * WIDTH
    acc = tl.zeros((M,), tl.float32)
    for start in range(0, WIDTH, N):
        columns = start + tl.arange(0, N)
        x = tl.load(NORMED + token * WIDTH + columns)
        if FULL:  # every group has M rows
            w = tl.load(weight + row_offsets + columns[None, :])
        else:
            w = tl.load(weight + row_offsets + columns[None, :], mask=valid[:, None], other=0.0)
        acc += tl.sum(w.to(tl.float32) * x[None, :], 1)
    x = tl.div_rn(acc, float(STREAMS))
    output = tl.where(inject, INJECT + token * STREAMS + rows, LOW + token * RANK + rows)
    tl.store(output, tl.where(inject, 2.0 * _sigmoid(x), _silu(x)), mask=valid)


@triton.jit
def _up_kernel(LOW, NORMED, W_UP, MIXED, UNROUNDED, RANK: tl.constexpr, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, COLUMNS: tl.constexpr, K: tl.constexpr, KEEP_FP32: tl.constexpr):
    """COLUMNS columns of the mix: each stream's normed value behind its sigmoid gate (the gate: the row of the up projection, over the low-rank values), then their mean; with
    KEEP_FP32, also in float32 (for consumers reading its unrounded values)."""
    group, token = tl.program_id(0), tl.program_id(1)
    index = tl.arange(0, STREAMS * COLUMNS)
    rows = (index // COLUMNS * HIDDEN + group * COLUMNS + index % COLUMNS).to(tl.int64)
    acc = tl.zeros((STREAMS * COLUMNS,), tl.float32)
    for start in range(0, RANK, K):
        columns = start + tl.arange(0, K)
        low = tl.load(LOW + token * RANK + columns)
        acc += tl.sum(tl.load(W_UP + rows[:, None] * RANK + columns[None, :]).to(tl.float32) * low[None, :], 1)
    gated = tl.load(NORMED + token * (STREAMS * HIDDEN) + rows) * _sigmoid(acc)
    mixed = tl.div_rn(tl.sum(tl.reshape(gated, (STREAMS, COLUMNS)), 0), float(STREAMS))
    offsets = token * HIDDEN + group * COLUMNS + tl.arange(0, COLUMNS)
    tl.store(MIXED + offsets, mixed.to(MIXED.dtype.element_ty))
    if KEEP_FP32:
        tl.store(UNROUNDED + offsets, mixed)


@triton.jit
def _combine_kernel(STATE, ROUTED, SHARED, GATE, WEIGHTS, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, HAS_SHARED: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = False):
    """state += (routed + gate * shared) * weight of the stream, in float32."""
    chunk, stream, token = tl.program_id(0), tl.program_id(1), tl.program_id(2); pdl.start(PDL); pdl.wait(PDL)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    output = tl.load(ROUTED + token * HIDDEN + offsets).to(tl.float32)
    if HAS_SHARED:
        output = output + tl.load(GATE + token) * tl.load(SHARED + token * HIDDEN + offsets).to(tl.float32)
    place = STATE + token * (STREAMS * HIDDEN) + stream * HIDDEN + offsets
    tl.store(place, tl.load(place) + output * tl.load(WEIGHTS + token * STREAMS + stream))


@triton.jit
def _router_kernel(X, W_ROUTER, W_GATE, LOGITS, GATE, EXPERTS: tl.constexpr, WIDTH: tl.constexpr, GROUPS: tl.constexpr, M: tl.constexpr, N: tl.constexpr, PDL: tl.constexpr = False):
    """A group of rows of the router's float32 logits, the last group being the one row of the shared expert's gate (its sigmoid)."""
    group, token = tl.program_id(0), tl.program_id(1); pdl.start(PDL)
    shared = group == GROUPS
    rows = (tl.where(shared, 0, group) * M + tl.arange(0, M)).to(tl.int64)
    weight = tl.where(shared, W_GATE, W_ROUTER)
    valid = tl.where(shared, rows < 1, rows < EXPERTS)
    acc = tl.zeros((M,), tl.float32); first = tl.load(weight + rows[:, None] * WIDTH + tl.arange(0, N)[None, :], mask=valid[:, None], other=0.0).to(tl.float32); pdl.wait(PDL)
    for start in range(0, WIDTH, N):
        columns = start + tl.arange(0, N)
        x = tl.load(X + token * WIDTH + columns).to(tl.float32)
        acc += tl.sum((first if start == 0 else tl.load(weight + rows[:, None] * WIDTH + columns[None, :], mask=valid[:, None], other=0.0).to(tl.float32)) * x[None, :], 1)
    tl.store(tl.where(shared, GATE + token + rows, LOGITS + token * EXPERTS + rows), tl.where(shared, _sigmoid(acc), acc), mask=valid)


@triton.jit
def _larger(a, a_id, b, b_id):  # the larger probability, the first expert of a tie
    take = (b > a) | ((b == a) & (b_id < a_id))
    return tl.where(take, b, a), tl.where(take, b_id, a_id)


@triton.jit(do_not_specialize_on_alignment=("IDS", "WEIGHTS"))  # views of a payload at offsets depending on the row count
def _route_kernel(LOGITS, IDS, WEIGHTS, EXPERTS: tl.constexpr, TOP: tl.constexpr, BLOCK: tl.constexpr, TOP_BLOCK: tl.constexpr, PDL: tl.constexpr = False):
    """Softmax of a row's logits, its TOP largest probabilities in descending order (the first expert of a tie), normalized over them."""
    token = tl.program_id(0); pdl.start(PDL); pdl.wait(PDL)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < EXPERTS
    logits = tl.load(LOGITS + token * EXPERTS + offsets, mask=mask, other=float("-inf"))
    exponentials = tl.where(mask, libdevice.exp(logits - tl.max(logits, 0)), 0.0)
    probabilities = tl.where(mask, tl.div_rn(exponentials, tl.sum(exponentials, 0)), float("-inf"))
    ranks = tl.arange(0, TOP_BLOCK)
    ids = tl.zeros((TOP_BLOCK,), tl.int32)
    values = tl.zeros((TOP_BLOCK,), tl.float32)
    for rank in range(TOP):
        value, best = tl.reduce((probabilities, offsets), 0, _larger)
        ids = tl.where(ranks == rank, best, ids)
        values = tl.where(ranks == rank, value, values)
        probabilities = tl.where(offsets == best, float("-inf"), probabilities)
    tl.store(IDS + token * TOP + ranks, ids, mask=ranks < TOP)
    tl.store(WEIGHTS + token * TOP + ranks, tl.div_rn(values, tl.sum(values, 0)), mask=ranks < TOP)


@triton.jit
def _silu_product_kernel(GATE, VALUE, OUT, WIDTH: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = False):
    """silu(gate) * value, one rounding to the output's dtype."""
    chunk, token = tl.program_id(0), tl.program_id(1); pdl.start(PDL); pdl.wait(PDL)
    offsets = token * WIDTH + chunk * BLOCK + tl.arange(0, BLOCK)
    tl.store(OUT + offsets, (_silu(tl.load(GATE + offsets).to(tl.float32)) * tl.load(VALUE + offsets).to(tl.float32)).to(OUT.dtype.element_ty))


# The projections above on weights of any row format of gguf_rows (GGUF blocks read in place, or dense rows), each weight with its own type and row size.


@triton.jit
def _down_rows_kernel(NORMED, W_DOWN, W_INJECT, LOW, INJECT, DOWN_BYTES, INJECT_BYTES, RANK: tl.constexpr, WIDTH: tl.constexpr, STREAMS: tl.constexpr, GROUPS: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
                      DOWN_TYPE: tl.constexpr, INJECT_TYPE: tl.constexpr):
    """As _down_kernel."""
    group, token = tl.program_id(0), tl.program_id(1)
    acc = tl.zeros((M,), tl.float32)
    if group >= GROUPS:
        rows = (group - GROUPS) * M + tl.arange(0, M)
        valid = rows < STREAMS
        weight = W_INJECT + tl.where(valid, rows, 0).to(tl.int64) * INJECT_BYTES
        for start in range(0, WIDTH, N):
            columns = start + tl.arange(0, N)
            acc += tl.sum(gguf_rows.values(weight[:, None], columns[None, :], INJECT_TYPE) * tl.load(NORMED + token * WIDTH + columns)[None, :], 1)
        tl.store(INJECT + token * STREAMS + rows, 2.0 * _sigmoid(tl.div_rn(acc, float(STREAMS))), mask=valid)
    else:
        rows = group * M + tl.arange(0, M)
        valid = rows < RANK
        weight = W_DOWN + tl.where(valid, rows, 0).to(tl.int64) * DOWN_BYTES
        for start in range(0, WIDTH, N):
            columns = start + tl.arange(0, N)
            acc += tl.sum(gguf_rows.values(weight[:, None], columns[None, :], DOWN_TYPE) * tl.load(NORMED + token * WIDTH + columns)[None, :], 1)
        tl.store(LOW + token * RANK + rows, _silu(tl.div_rn(acc, float(STREAMS))), mask=valid)


@triton.jit
def _up_rows_kernel(LOW, NORMED, W_UP, MIXED, UNROUNDED, UP_BYTES, RANK: tl.constexpr, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, COLUMNS: tl.constexpr, K: tl.constexpr, KEEP_FP32: tl.constexpr, TYPE: tl.constexpr):
    """As _up_kernel."""
    group, token = tl.program_id(0), tl.program_id(1)
    index = tl.arange(0, STREAMS * COLUMNS)
    rows = (index // COLUMNS * HIDDEN + group * COLUMNS + index % COLUMNS).to(tl.int64)
    weight = W_UP + rows * UP_BYTES
    acc = tl.zeros((STREAMS * COLUMNS,), tl.float32)
    for start in range(0, RANK, K):
        columns = start + tl.arange(0, K)
        acc += tl.sum(gguf_rows.values(weight[:, None], columns[None, :], TYPE) * tl.load(LOW + token * RANK + columns)[None, :], 1)
    gated = tl.load(NORMED + token * (STREAMS * HIDDEN) + rows) * _sigmoid(acc)
    mixed = tl.div_rn(tl.sum(tl.reshape(gated, (STREAMS, COLUMNS)), 0), float(STREAMS))
    offsets = token * HIDDEN + group * COLUMNS + tl.arange(0, COLUMNS)
    tl.store(MIXED + offsets, mixed.to(MIXED.dtype.element_ty))
    if KEEP_FP32:
        tl.store(UNROUNDED + offsets, mixed)


install_triton_compilation_logger()

from optimum.quanto import QTensor  # noqa: E402
from shared.kernels import gguf_rows_triton as gguf_rows  # noqa: E402


def launch_norm(state, next_state, output, weights, norm, normed, eps, streams, hidden, low=None):
    fold = output is not None
    assert state.is_cuda and norm.is_cuda and (not fold or (output.is_cuda and weights.is_cuda))
    flag = pdl.enabled(state.device)
    _norm_kernel[(state.shape[0], streams)](state, next_state, output if fold else state, weights if fold else state, norm, normed, normed if low is None else low, eps, hidden, streams, fold, low is not None, triton.next_power_of_2(hidden),
                                            PDL=flag, num_warps=8, **pdl.pdl_kwargs(state.device))


def dense(weight):
    """Whether the first kernels read this weight: a dense tensor of a float dtype (else gguf_rows reads its rows in place)."""
    return not isinstance(weight, QTensor)


def supported(weight):
    """Whether the kernels read this weight, dense or in a GGUF format of gguf_rows."""
    return weight.is_cuda and (dense(weight) or gguf_rows.supported(weight))


def launch_down(normed, down, inject, low, connection, streams, config=DOWN_CONFIG):
    rows, columns, warps = config
    rank, width = down.shape
    assert width % columns == 0 and normed.is_cuda and down.is_cuda and low.is_cuda
    groups = triton.cdiv(rank, rows)
    if not (dense(down) and (inject is None or dense(inject))):
        down_rows, down_type, down_bytes = gguf_rows.row_source(down)
        inject_rows, inject_type, inject_bytes = gguf_rows.row_source(down if inject is None else inject)
        _down_rows_kernel[(groups + (0 if inject is None else triton.cdiv(streams, rows)), normed.shape[0])](normed, down_rows, inject_rows, low, low if inject is None else connection, down_bytes, inject_bytes, rank, width, streams, groups, rows, columns,
                                                                                                          down_type, inject_type, num_warps=warps)
        return
    _down_kernel[(groups + (0 if inject is None else triton.cdiv(streams, rows)), normed.shape[0])](normed, down, down if inject is None else inject, low, low if inject is None else connection, rank, width, streams, groups, rows, columns, rank % rows == 0 and streams % rows == 0, num_warps=warps)


def launch_up(low, normed, up, mixed, unrounded, streams, hidden, config=UP_CONFIG):
    columns, tile, warps = config
    keep = unrounded is not None
    assert up.shape[1] % tile == 0 and hidden % columns == 0 and normed.is_cuda and up.is_cuda and low.is_cuda
    if not dense(up):
        up_rows, up_type, up_bytes = gguf_rows.row_source(up)
        _up_rows_kernel[(hidden // columns, normed.shape[0])](low, normed, up_rows, mixed, unrounded if keep else low, up_bytes, up.shape[1], hidden, streams, columns, tile, keep, up_type, num_warps=warps)
        return
    _up_kernel[(hidden // columns, normed.shape[0])](low, normed, up, mixed, unrounded if keep else low, up.shape[1], hidden, streams, columns, tile, keep, num_warps=warps)


def read(state, norm, down, up, inject, streams, hidden, eps, mixed_dtype, output=None, weights=None, unrounded=None, config=None):
    """state [tokens, streams * hidden] float32. (mixed [tokens, hidden] in mixed_dtype, weights [tokens, streams] or None, next state). With output and weights, the mixer's output
    before this connection is injected first, into a new state (combine). unrounded: a float32 tensor [tokens, hidden] to write the mix into as well."""
    down_config, up_config = config or (DOWN_CONFIG, UP_CONFIG)
    tokens, device = state.shape[0], state.device
    next_state = state if output is None else torch.empty(state.shape, dtype=state.dtype, device=device)
    normed = torch.empty(tokens, streams * hidden, dtype=torch.float32, device=device)
    launch_norm(state, next_state, output, weights, norm, normed, eps, streams, hidden)
    low = torch.empty(tokens, down.shape[0], dtype=torch.float32, device=device)
    connection = torch.empty(tokens, streams, dtype=torch.float32, device=device) if inject is not None else None
    mixed = torch.empty(tokens, hidden, dtype=mixed_dtype, device=device)
    if config is None and tokens <= MAX_ROWS:  # each row as a pass of that row alone computes it, whatever the rows of the pass (see launch_plan)
        plan = launch_plan(down, up, inject, streams, hidden, device)
        launch_down_tokens(normed, down, inject, low, connection, streams, plan.group("down", tokens), plan.down)
        launch_up_tokens(low, normed, up, mixed, unrounded, streams, hidden, plan.group("up", tokens), plan.up)
    else:
        launch_down(normed, down, inject, low, connection, streams, down_config)
        launch_up(low, normed, up, mixed, unrounded, streams, hidden, up_config)
    return mixed, connection, next_state


def norm_rows(state, norm, eps, streams, hidden, output=None, weights=None):
    """state [tokens, streams * hidden] float32, written in place when the mixer's output before this connection is injected first: (normed float32, the same in BF16)."""
    normed = torch.empty(state.shape, dtype=torch.float32, device=state.device)
    low = torch.empty(state.shape, dtype=torch.bfloat16, device=state.device)
    launch_norm(state, state, output, weights, norm, normed, eps, streams, hidden, low)
    if output is not None:
        torch.autograd.graph.increment_version(state)
    return normed, low


def mix_rows(gate, normed, streams, hidden, dtype):
    """[tokens, hidden] in dtype: the mean over the streams of normed behind the sigmoid of gate, both [tokens, streams * hidden]."""
    columns = min(512, hidden & -hidden)
    assert gate.is_cuda and normed.is_cuda
    mixed = torch.empty(gate.shape[0], hidden, dtype=dtype, device=gate.device)
    _mix_kernel[(hidden // columns, gate.shape[0])](gate, normed, mixed, hidden, streams, columns, num_warps=8)
    return mixed


def combine_(state, routed, weights, streams, hidden, shared=None, gate=None):
    """state += (routed [+ gate * shared]) * weights, all [tokens, ...], in place."""
    tokens = state.shape[0]
    block, has_shared = 256, shared is not None
    assert hidden % block == 0 and state.is_cuda and routed.is_cuda and weights.is_cuda and (not has_shared or (shared.is_cuda and gate.is_cuda))
    flag = pdl.enabled(state.device)
    _combine_kernel[(hidden // block, streams, tokens)](state, routed, shared if has_shared else routed, gate if has_shared else weights, weights, hidden, streams, has_shared, block, PDL=flag, num_warps=4, **pdl.pdl_kwargs(state.device))
    torch.autograd.graph.increment_version(state)
    return state


def router_rows(x, router, gate_row, config=None):
    """x [tokens, hidden]: float32 logits [tokens, experts] of router (BF16 or F32 [experts, hidden]) and sigmoid gate [tokens, 1] of gate_row (same dtype, [1, hidden]).
    config: (rows per program, columns per tile, warps); by default the one probed for these shapes on this GPU (router_plan)."""
    rows, columns, warps = config or router_plan(router, x.device)
    tokens, device = x.shape[0], x.device
    experts, width = router.shape
    assert width % columns == 0 and x.is_cuda and router.is_cuda and gate_row.is_cuda
    logits = torch.empty(tokens, experts, dtype=torch.float32, device=device)
    gate = torch.empty(tokens, 1, dtype=torch.float32, device=device)
    groups = triton.cdiv(experts, rows)
    flag = pdl.enabled(device)
    _router_kernel[(groups + 1, tokens)](x, router, gate_row, logits, gate, experts, width, groups, rows, columns, PDL=flag, num_warps=warps, **pdl.pdl_kwargs(device))
    return logits, gate


def softmax_topk(logits, top, ids=None, weights=None):
    """float32 logits [tokens, experts]: ids int32, weights float32 [tokens, top], as softmax, topk and normalization, written into ids and weights when given."""
    tokens, experts = logits.shape
    ids = torch.empty(tokens, top, dtype=torch.int32, device=logits.device) if ids is None else ids
    weights = torch.empty(tokens, top, dtype=torch.float32, device=logits.device) if weights is None else weights
    flag = pdl.enabled(logits.device)
    _route_kernel[(tokens,)](logits, ids, weights, experts, top, triton.next_power_of_2(experts), triton.next_power_of_2(top), PDL=flag, num_warps=1, **pdl.pdl_kwargs(logits.device))
    return ids, weights


def silu_product(gate, value):
    """silu(gate) * value of two tensors [tokens, width], in gate's dtype."""
    tokens, width = gate.shape
    output = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
    block = 64
    flag = pdl.enabled(gate.device)
    _silu_product_kernel[(width // block, tokens)](gate, value, output, width, block, PDL=flag, num_warps=2, **pdl.pdl_kwargs(gate.device))
    return output


@triton.jit
def _ngram_gate_kernel(STATE, KEY, VALUE, NORM_QUERY, NORM_KEY, NORM_CONV, GATED, NORMALIZED, EPS, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr = False):
    """The n-gram gate of a stream of a row (Flash-Next's per-layer embedding): its state and key RMS-normed, their scaled dot product through a signed square root and a sigmoid
    gates the value, then RMS-normed again for the convolution. One program per row and stream: a row's result does not depend on the rows beside it."""
    token, stream = tl.program_id(0), tl.program_id(1); pdl.start(PDL); pdl.wait(PDL)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < HIDDEN
    base = token * (STREAMS * HIDDEN) + stream * HIDDEN + offsets
    query = tl.load(STATE + base, mask=mask, other=0.0).to(tl.float32)
    query = query * tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(query * query, 0), float(HIDDEN)) + EPS)) * tl.load(NORM_QUERY + stream * HIDDEN + offsets, mask=mask, other=0.0)
    key = tl.load(KEY + base, mask=mask, other=0.0).to(tl.float32)
    key = key * tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(key * key, 0), float(HIDDEN)) + EPS)) * tl.load(NORM_KEY + stream * HIDDEN + offsets, mask=mask, other=0.0)
    score = tl.div_rn(tl.sum(key * query, 0), tl.sqrt_rn(float(HIDDEN)))
    root = tl.sqrt_rn(tl.maximum(tl.abs(score), 1e-6))
    gate = _sigmoid(tl.where(score > 0, root, tl.where(score < 0, -root, 0.0)))
    gated = gate * tl.load(VALUE + token * HIDDEN + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(GATED + base, gated, mask=mask)
    normalized = gated * tl.div_rn(1.0, tl.sqrt_rn(tl.div_rn(tl.sum(gated * gated, 0), float(HIDDEN)) + EPS)) * tl.load(NORM_CONV + stream * HIDDEN + offsets, mask=mask, other=0.0)
    tl.store(NORMALIZED + base, normalized, mask=mask)


def _ngram_gate_into(state, key, value, norm_query, norm_key, norm_conv, eps, streams, hidden, gated, normalized, flag):
    tokens = state.shape[0]
    _ngram_gate_kernel[(tokens, streams)](state, key, value, norm_query, norm_key, norm_conv, gated, normalized, eps, hidden, streams, triton.next_power_of_2(hidden), PDL=flag, num_warps=8, **pdl.pdl_kwargs(state.device))


def ngram_gate(state, key, value, norm_query, norm_key, norm_conv, eps, streams, hidden):
    """(gated, normalized), float32 [tokens, streams * hidden], of state [tokens, streams * hidden], key [tokens, streams * hidden] and value [tokens, hidden] (any float dtypes, contiguous)."""
    tokens = state.shape[0]
    gated = torch.empty(tokens, streams * hidden, dtype=torch.float32, device=state.device)
    normalized = torch.empty_like(gated)
    _ngram_gate_into(state, key, value, norm_query, norm_key, norm_conv, eps, streams, hidden, gated, normalized, pdl.enabled(state.device))
    return gated, normalized


@triton.jit
def _down_tile(W_DOWN, W_INJECT, rows, valid, inject, columns, DOWN_BYTES, INJECT_BYTES, WIDTH: tl.constexpr, FULL: tl.constexpr, DENSE: tl.constexpr, DOWN_TYPE: tl.constexpr,
               INJECT_TYPE: tl.constexpr):
    """float32 [rows, columns] of the down (or, for inject programs, the inject) weights."""
    if DENSE:
        weight = tl.where(inject, W_INJECT, W_DOWN) + rows.to(tl.int64)[:, None] * WIDTH + columns[None, :]
        w = (tl.load(weight) if FULL else tl.load(weight, mask=valid[:, None], other=0.0)).to(tl.float32)
    elif inject:
        w = gguf_rows.values((W_INJECT + tl.where(valid, rows, 0).to(tl.int64) * INJECT_BYTES)[:, None], columns[None, :], INJECT_TYPE)
    else:
        w = gguf_rows.values((W_DOWN + tl.where(valid, rows, 0).to(tl.int64) * DOWN_BYTES)[:, None], columns[None, :], DOWN_TYPE)
    return w


@triton.jit(do_not_specialize=("TOKENS",))
def _down_tokens_kernel(NORMED, W_DOWN, W_INJECT, LOW, INJECT, TOKENS, DOWN_BYTES, INJECT_BYTES, RANK: tl.constexpr, WIDTH: tl.constexpr, STREAMS: tl.constexpr, GROUPS: tl.constexpr,
                        M: tl.constexpr, N: tl.constexpr, T: tl.constexpr, FULL: tl.constexpr, DENSE: tl.constexpr, DOWN_TYPE: tl.constexpr, INJECT_TYPE: tl.constexpr,
                        PDL: tl.constexpr = False):
    """_down_kernel (DENSE) or _down_rows_kernel for T rows of a pass: each weight tile read and decoded once for the T rows, each row's dot summed as a pass of that row
    alone sums it (the same tile, the same reduction, the same order), so that a row's result depends neither on T nor on the rows beside it. With PDL, the first tile is decoded
    while the kernel before ends."""
    group, block = tl.program_id(0), tl.program_id(1)
    pdl.start(PDL)
    inject = group >= GROUPS
    rows = tl.where(inject, group - GROUPS, group) * M + tl.arange(0, M)
    valid = tl.where(inject, rows < STREAMS, rows < RANK)
    slots = tl.arange(0, T)
    acc = tl.zeros((T, M), tl.float32)
    first = _down_tile(W_DOWN, W_INJECT, rows, valid, inject, tl.arange(0, N), DOWN_BYTES, INJECT_BYTES, WIDTH, FULL, DENSE, DOWN_TYPE, INJECT_TYPE)
    pdl.wait(PDL)
    for start in range(0, WIDTH, N):
        columns = start + tl.arange(0, N)
        if start == 0:
            w = first
        else:
            w = _down_tile(W_DOWN, W_INJECT, rows, valid, inject, columns, DOWN_BYTES, INJECT_BYTES, WIDTH, FULL, DENSE, DOWN_TYPE, INJECT_TYPE)
        for t in tl.static_range(T):
            token = block * T + t
            x = tl.load(NORMED + token * WIDTH + columns, mask=token < TOKENS, other=0.0)
            acc = tl.where(slots[:, None] == t, acc + tl.sum(w * x[None, :], 1)[None, :], acc)
    x = tl.div_rn(acc, float(STREAMS))
    tokens = block * T + slots
    output = tl.where(inject, INJECT + tokens[:, None] * STREAMS + rows[None, :], LOW + tokens[:, None] * RANK + rows[None, :])
    tl.store(output, tl.where(inject, 2.0 * _sigmoid(x), _silu(x)), mask=(tokens < TOKENS)[:, None] & valid[None, :])


@triton.jit(do_not_specialize=("TOKENS",))
def _up_tokens_kernel(LOW, NORMED, W_UP, MIXED, UNROUNDED, TOKENS, UP_BYTES, RANK: tl.constexpr, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, COLUMNS: tl.constexpr, K: tl.constexpr,
                      T: tl.constexpr, KEEP_FP32: tl.constexpr, DENSE: tl.constexpr, TYPE: tl.constexpr, PDL: tl.constexpr = False):
    """_up_kernel (DENSE) or _up_rows_kernel for T rows of a pass: each weight tile read and decoded once for the T rows, each row summed as alone (see _down_tokens_kernel)."""
    group, block = tl.program_id(0), tl.program_id(1)
    pdl.start(PDL)
    pdl.wait(PDL)
    index = tl.arange(0, STREAMS * COLUMNS)
    rows = (index // COLUMNS * HIDDEN + group * COLUMNS + index % COLUMNS).to(tl.int64)
    slots = tl.arange(0, T)
    acc = tl.zeros((T, STREAMS * COLUMNS), tl.float32)
    for start in range(0, RANK, K):
        columns = start + tl.arange(0, K)
        if DENSE:
            w = tl.load(W_UP + rows[:, None] * RANK + columns[None, :]).to(tl.float32)
        else:
            w = gguf_rows.values((W_UP + rows * UP_BYTES)[:, None], columns[None, :], TYPE)
        for t in tl.static_range(T):
            token = block * T + t
            low = tl.load(LOW + token * RANK + columns, mask=token < TOKENS, other=0.0)
            acc = tl.where(slots[:, None] == t, acc + tl.sum(w * low[None, :], 1)[None, :], acc)
    streams = tl.arange(0, STREAMS)
    for t in tl.static_range(T):
        token = block * T + t
        if token < TOKENS:
            # the row (a sum with exact zeros), then the mean over the streams in a fixed order: the same bits whatever the layout T gives the accumulator
            gated = tl.reshape(tl.load(NORMED + token * (STREAMS * HIDDEN) + rows) * _sigmoid(tl.sum(tl.where(slots[:, None] == t, acc, 0.0), 0)), (STREAMS, COLUMNS))
            mixed = tl.sum(tl.where(streams[:, None] == 0, gated, 0.0), 0)
            for stream in tl.static_range(1, STREAMS):
                mixed = mixed + tl.sum(tl.where(streams[:, None] == stream, gated, 0.0), 0)
            mixed = tl.div_rn(mixed, float(STREAMS))
            offsets = token * HIDDEN + group * COLUMNS + tl.arange(0, COLUMNS)
            tl.store(MIXED + offsets, mixed.to(MIXED.dtype.element_ty))
            if KEEP_FP32:
                tl.store(UNROUNDED + offsets, mixed)


@triton.jit(do_not_specialize=("TOKENS",))
def _up_whole_kernel(LOW, NORMED, W_UP, MIXED, UNROUNDED, TOKENS, UP_BYTES, RANK: tl.constexpr, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, COLUMNS: tl.constexpr,
                     T: tl.constexpr, KEEP_FP32: tl.constexpr, DENSE: tl.constexpr, TYPE: tl.constexpr, PDL: tl.constexpr = False):
    """_up_tokens_kernel with the whole rank in one tile (a power of two): the weights decoded once, then each row of the pass finished in the row loop, with no
    accumulator shared by the rows (with one warp: 3.9 instead of 6.4 us at 3 rows on an RTX 5090). Each row as a pass of that row alone computes it."""
    group, block = tl.program_id(0), tl.program_id(1)
    pdl.start(PDL)
    index = tl.arange(0, STREAMS * COLUMNS)
    rows = (index // COLUMNS * HIDDEN + group * COLUMNS + index % COLUMNS).to(tl.int64)
    columns = tl.arange(0, RANK)
    w = tl.load(W_UP + rows[:, None] * RANK + columns[None, :]).to(tl.float32) if DENSE else gguf_rows.values((W_UP + rows * UP_BYTES)[:, None], columns[None, :], TYPE)
    pdl.wait(PDL)
    streams = tl.arange(0, STREAMS)
    for t in tl.static_range(T):
        token = block * T + t
        if token < TOKENS:
            gated = tl.reshape(tl.load(NORMED + token * (STREAMS * HIDDEN) + rows) * _sigmoid(tl.sum(w * tl.load(LOW + token * RANK + columns)[None, :], 1)), (STREAMS, COLUMNS))
            mixed = tl.sum(tl.where(streams[:, None] == 0, gated, 0.0), 0)
            for stream in tl.static_range(1, STREAMS):
                mixed = mixed + tl.sum(tl.where(streams[:, None] == stream, gated, 0.0), 0)
            mixed = tl.div_rn(mixed, float(STREAMS))
            offsets = token * HIDDEN + group * COLUMNS + tl.arange(0, COLUMNS)
            tl.store(MIXED + offsets, mixed.to(MIXED.dtype.element_ty))
            if KEEP_FP32:
                tl.store(UNROUNDED + offsets, mixed)


def _sources(weight):
    """(rows the kernels read, ggml type, row bytes; 0 and 0 for a dense weight, read as it is)."""
    return (weight, 0, 0) if dense(weight) else gguf_rows.row_source(weight)


def _down_tokens(normed, down, inject, low, connection, streams, group, config, rank, width, dense_weights):
    """down, inject: _sources() of the weights (inject None: no injection rows)."""
    rows, columns, warps = config
    tokens = normed.shape[0]
    groups = triton.cdiv(rank, rows)
    inject_rows, inject_type, inject_bytes = down if inject is None else inject
    _down_tokens_kernel[(groups + (0 if inject is None else triton.cdiv(streams, rows)), triton.cdiv(tokens, group))](
        normed, down[0], inject_rows, low, low if inject is None else connection, tokens, down[2], inject_bytes, rank, width, streams, groups, rows, columns, group,
        rank % rows == 0 and streams % rows == 0, dense_weights, down[1], inject_type, PDL=pdl.enabled(normed.device), num_warps=warps, **pdl.pdl_kwargs(normed.device))


def _up_tokens(low, normed, up, mixed, unrounded, streams, hidden, group, config, rank, dense_weight):
    columns, tile, warps = config
    keep = unrounded is not None
    if tile == rank:  # the candidates' tiles are powers of two
        _up_whole_kernel[(hidden // columns, triton.cdiv(normed.shape[0], group))](low, normed, up[0], mixed, unrounded if keep else low, normed.shape[0], up[2], rank, hidden, streams, columns, group,
                                                                                    keep, dense_weight, up[1], PDL=pdl.enabled(normed.device), num_warps=warps, **pdl.pdl_kwargs(normed.device))
        return
    _up_tokens_kernel[(hidden // columns, triton.cdiv(normed.shape[0], group))](low, normed, up[0], mixed, unrounded if keep else low, normed.shape[0], up[2], rank, hidden, streams, columns, tile, group,
                                                                                 keep, dense_weight, up[1], PDL=pdl.enabled(normed.device), num_warps=warps, **pdl.pdl_kwargs(normed.device))


def launch_down_tokens(normed, down, inject, low, connection, streams, group, config=DOWN_CONFIG):
    """launch_down with `group` rows of the pass per program (results do not depend on it)."""
    rank, width = down.shape
    assert width % config[1] == 0 and normed.is_cuda and down.is_cuda and low.is_cuda
    dense_weights = dense(down) and (inject is None or dense(inject))
    _down_tokens(normed, _sources(down), None if inject is None else _sources(inject), low, connection, streams, group, config, rank, width, dense_weights)


def launch_up_tokens(low, normed, up, mixed, unrounded, streams, hidden, group, config=UP_CONFIG):
    """launch_up with `group` rows of the pass per program (results do not depend on it)."""
    assert up.shape[1] % config[1] == 0 and hidden % config[0] == 0 and normed.is_cuda and up.is_cuda and low.is_cuda
    _up_tokens(low, normed, _sources(up), mixed, unrounded, streams, hidden, group, config, up.shape[1], dense(up))


# Launch plans of the multi-row kernels, per GPU and weight shape. A kernel's configuration sets the order of each row's sums: it is chosen once (probed on this GPU, then
# saved) and kept for every row count, so that a row of a verification pass computes as a pass of that row alone. The rows each program takes are chosen per row count:
# any choice gives the same results. Probed on zero weights of the same formats and shapes (the timing does not depend on the values), outside any CUDA graph recording.
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from tqdm import tqdm  # noqa: E402

PLAN_VERSION = 2  # bumped when the kernels, their candidates or the benchmark change
DOWN_CANDIDATES = (DOWN_CONFIG, (2, 8192, 8), (1, 8192, 4), (2, 4096, 4), (2, 2048, 4))  # (rows, columns, warps), the first fastest on an RTX 5090 for BF16 rows, the second for GGUF rows
UP_CANDIDATES = (UP_CONFIG, (4, 64, 2), (2, 256, 2), (1, 256, 2), (2, 256, 4), (1, 256, 1), (2, 256, 1))  # (columns, tile, warps); a tile of the whole rank: _up_whole_kernel
GROUP_CHOICES = (1, 2, 4)  # 8 was never the fastest (RTX 5090, 2 to 16 rows)
PLAN_ROWS = (2, 3, 4, 5, 6, 8, 9, 16)  # row counts whose group is probed (others take the one of the next count below)
_PLAN_PATH = Path.home() / ".triton" / "autotune" / "wan2gp_hyper_connection.json"
_plans, _saved_plans = {}, None


class LaunchPlan:
    def __init__(self, down, up, groups=None):
        self.down, self.up, self.groups = tuple(down), tuple(up), groups or {}

    def group(self, kernel, rows):
        if rows <= 1:
            return 1
        probed = [count for count in PLAN_ROWS if count <= rows]
        return self.groups.get(f"{kernel}{probed[-1]}", 1) if probed else 1


def _recording():
    from mmgp import cuda_graphs
    return torch.cuda.is_current_stream_capturing() or cuda_graphs.recording() or cuda_graphs.capturing()


def _graph_us(launch, repeats=16):
    """Microseconds of one launch, replayed from a CUDA graph of its own (host launch costs would hide the kernels)."""
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(repeats):
                launch()
        graph.replay()
        best = float("inf")
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            best = min(best, start.elapsed_time(end) * 1000 / repeats)
        return best
    finally:
        del graph


def _probe(device, shapes, types, streams, hidden, has_inject):
    """The LaunchPlan of these weights on this GPU, measured on zero weights: the configuration of each kernel that is fastest on one row plus three (plain decoding
    and the verification of two drafts), then the fastest group of each probed row count. Each configuration and group is a compilation: few of each."""
    (rank, width), up_rank = shapes
    down_type, inject_type, up_type = types
    dense_weights = down_type in (gguf_rows.BF16, gguf_rows.F16, gguf_rows.F32)
    torch_dtype = {gguf_rows.BF16: torch.bfloat16, gguf_rows.F16: torch.float16, gguf_rows.F32: torch.float32}

    def zeros(type, rows, columns):
        return torch.zeros(rows, columns, dtype=torch_dtype[type], device=device) if type in torch_dtype else torch.zeros(rows, gguf_rows.row_bytes(type, columns), dtype=torch.uint8, device=device)
    down = (zeros(down_type, rank, width), down_type if not dense_weights else 0, 0 if dense_weights else gguf_rows.row_bytes(down_type, width))
    inject = (zeros(inject_type, streams, width), inject_type if not dense_weights else 0, 0 if dense_weights else gguf_rows.row_bytes(inject_type, width)) if has_inject else None
    up_dense = up_type in torch_dtype
    up = (zeros(up_type, streams * hidden, up_rank), 0 if up_dense else up_type, 0 if up_dense else gguf_rows.row_bytes(up_type, up_rank))
    most = max(PLAN_ROWS)
    normed, low = torch.randn(most, width, device=device), torch.randn(most, up_rank, device=device)
    low_out, connection = torch.empty(most, rank, device=device), torch.empty(most, streams, device=device)
    mixed = torch.empty(most, hidden, dtype=torch.bfloat16, device=device)

    def down_launch(config, rows, group):
        return lambda: _down_tokens(normed[:rows], down, inject, low_out[:rows], connection[:rows], streams, group, config, rank, width, dense_weights)

    def up_launch(config, rows, group):
        return lambda: _up_tokens(low[:rows], normed[:rows], up, mixed[:rows], None, streams, hidden, group, config, up_rank, up_dense)

    def score(launch, config):
        return _graph_us(launch(config, 1, 1)) + _graph_us(launch(config, 3, 1))
    down_config = min((config for config in DOWN_CANDIDATES if width % config[1] == 0), key=lambda config: score(down_launch, config))
    up_config = min((config for config in UP_CANDIDATES if up_rank % config[1] == 0 and hidden % config[0] == 0), key=lambda config: score(up_launch, config))
    groups = {}
    for rows in PLAN_ROWS:
        for kernel, launch, config in (("down", down_launch, down_config), ("up", up_launch, up_config)):
            groups[f"{kernel}{rows}"] = min((group for group in GROUP_CHOICES if group == 1 or group < 2 * rows), key=lambda group: _graph_us(launch(config, rows, group)))
    return LaunchPlan(down_config, up_config, groups)


ROUTER_CANDIDATES = (ROUTER_CONFIG, (2, 2048, 2), (2, 2048, 4), (1, 2048, 2), (4, 2048, 4), (1, 1024, 2), (2, 1024, 4))  # (rows, columns, warps)
_router_plans = {}


def router_plan(router, device):
    """The router_rows configuration of a router's dtype and shape on `device`: the fastest candidate on one row plus four (decoding and a verification), timed on
    distinct zero routers (VRAM reads), saved with the launch plans; kept for every row count, so that each row is computed as alone. While a CUDA graph
    records and nothing is saved: ROUTER_CONFIG for this session."""
    global _saved_plans
    index = torch.cuda.current_device() if device.index is None else device.index
    experts, width = router.shape
    key = f"router|{router.dtype}|{experts}x{width}|{torch.cuda.get_device_name(index)}"
    plan = _router_plans.get(key)
    if plan is not None:
        return plan
    if _saved_plans is None:
        try:
            payload = json.loads(_PLAN_PATH.read_text(encoding="utf-8"))
            _saved_plans = payload["plans"] if payload.get("version") == PLAN_VERSION else {}
        except (OSError, ValueError, KeyError):
            _saved_plans = {}
    saved = _saved_plans.get(key)
    candidates = [config for config in ROUTER_CANDIDATES if width % config[1] == 0]
    if saved is not None:
        plan = tuple(saved)
    elif _recording():
        plan = candidates[0]
    else:
        started = time.time()
        with torch.cuda.device(index):
            target = torch.device("cuda", index)
            routers = [(torch.zeros(experts, width, dtype=router.dtype, device=target), torch.zeros(1, width, dtype=router.dtype, device=target)) for _ in range(64)]  # 256 MiB of F32 routers: beyond the L2 cache
            inputs = {rows: torch.zeros(rows, width, device=target) for rows in (1, 4)}

            def score(config):
                return sum(_graph_us(lambda: [router_rows(inputs[rows], weight, gate, config) for weight, gate in routers], repeats=1) for rows in (1, 4))
            plan = min(candidates, key=score)
            routers = inputs = None
        _saved_plans[key] = list(plan)
        tqdm.write(f"[Kernels] Router kernel probed for {router.dtype} {experts}x{width}: {plan} ({time.time() - started:.1f} s).")
        try:
            _PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
            _PLAN_PATH.write_text(json.dumps({"version": PLAN_VERSION, "plans": _saved_plans}, indent=1), encoding="utf-8")
        except OSError as error:
            tqdm.write(f"[Kernels] Could not save the router probe {_PLAN_PATH}: {error}")
    _router_plans[key] = plan
    return plan


def launch_plan(down, up, inject, streams, hidden, device):
    """The LaunchPlan of a hyper-connection's weights (any device: only their formats and shapes are read) on `device`: of this session, saved, or probed now
    (outside a CUDA graph recording; while one runs, the first kernels' configurations for this session, unsaved)."""
    global _saved_plans
    index = torch.cuda.current_device() if device.index is None else device.index
    types = (gguf_rows.ggml_type(down), gguf_rows.ggml_type(down if inject is None else inject), gguf_rows.ggml_type(up))
    key = f"{types}|{tuple(down.shape)}|{tuple(up.shape)}|{streams}|{hidden}|{inject is not None}|{torch.cuda.get_device_name(index)}"
    plan = _plans.get(key)
    if plan is not None:
        return plan
    if _saved_plans is None:
        try:
            payload = json.loads(_PLAN_PATH.read_text(encoding="utf-8"))
            _saved_plans = payload["plans"] if payload.get("version") == PLAN_VERSION else {}
        except (OSError, ValueError, KeyError):
            _saved_plans = {}
    saved = _saved_plans.get(key)
    if saved is not None:
        plan = LaunchPlan(saved["down"], saved["up"], saved["groups"])
    elif _recording():
        plan = LaunchPlan(DOWN_CONFIG, UP_CONFIG)
    else:
        started = time.time()
        with torch.cuda.device(index):
            plan = _probe(torch.device("cuda", index), (tuple(down.shape), up.shape[1]), types, streams, hidden, inject is not None)
        _saved_plans[key] = {"down": plan.down, "up": plan.up, "groups": plan.groups}
        tqdm.write(f"[Kernels] Hyper-connection kernels probed for weights {types[0]}/{types[2]} {tuple(down.shape)}: down {plan.down}, up {plan.up} ({time.time() - started:.1f} s).")
        try:
            _PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
            _PLAN_PATH.write_text(json.dumps({"version": PLAN_VERSION, "plans": _saved_plans}, indent=1), encoding="utf-8")
        except OSError as error:
            tqdm.write(f"[Kernels] Could not save the hyper-connection probe {_PLAN_PATH}: {error}")
    _plans[key] = plan
    return plan


from shared.kernels import pdl  # noqa: E402  (after the kernels: their source lines stay where Triton's cache keys saw them)


@triton.jit
def _ngram_conv_kernel(STATE, GATED, NORMALIZED, RING, CONV, SEQUENCE, OUT, WIDTH: tl.constexpr, TAPS: tl.constexpr, DILATION: tl.constexpr,
                       SLOTS: tl.constexpr, BLOCK: tl.constexpr, FRESH: tl.constexpr, WRITE_RING: tl.constexpr):
    """A block of columns of a token of the n-gram layer: out = state + gated + silu(the dilated convolution of the normalized rows, those of the pass and before them
    those the ring keeps by position). Write the ring here only when its input and output slots are disjoint."""
    block, token = tl.program_id(0) % (WIDTH // BLOCK), tl.program_id(0) // (WIDTH // BLOCK)
    columns = block * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(SEQUENCE).to(tl.int32)
    tapped = tl.zeros((BLOCK,), tl.float32)
    for tap in tl.static_range(TAPS):
        source = token - (TAPS - 1 - tap) * DILATION
        if source >= 0:
            value = tl.load(NORMALIZED + source * WIDTH + columns).to(tl.float32)
        elif FRESH:
            value = tl.zeros((BLOCK,), tl.float32)
        else:
            value = tl.load(RING + (((first + source) % SLOTS + SLOTS) % SLOTS) * WIDTH + columns).to(tl.float32)
        term = libdevice.mul_rn(value, tl.load(CONV + columns * TAPS + tap).to(tl.float32))  # each product rounded before the sums, as PyTorch's (never contracted)
        tapped = term if tap == 0 else tapped + term
    out = tl.load(STATE + token * WIDTH + columns).to(tl.float32) + tl.load(GATED + token * WIDTH + columns).to(tl.float32) + tl.div_rn(tapped, 1.0 + libdevice.exp(-tapped))
    tl.store(OUT + token * WIDTH + columns, out)
    if WRITE_RING:
        own = tl.load(NORMALIZED + token * WIDTH + columns)
        tl.store(RING + (tl.load(SEQUENCE + token).to(tl.int32) % SLOTS) * WIDTH + columns, own)


def ngram_conv(state, gated, normalized, ring, conv, sequence, dilation, *, fresh=False, reuse_gated=False):
    """state + gated + silu(dilated convolution of normalized), float32 [tokens, width] at consecutive positions.
    Before the pass, read zeros for a fresh prompt or the preceding rows from the ring. With reuse_gated the output replaces gated in place."""
    tokens, width = state.shape
    block = min(512, width & -width)
    slots, taps = ring.shape[0], conv.shape[1]
    write_ring = tokens + (taps - 1) * dilation <= slots
    out = gated if reuse_gated else torch.empty(tokens, width, dtype=torch.float32, device=state.device)
    _ngram_conv_kernel[(tokens * (width // block),)](state, gated, normalized, ring, conv, sequence, out, width, taps, dilation, slots, block,
                                                    fresh, write_ring, num_warps=4, enable_fp_fusion=False)
    if reuse_gated:
        torch.autograd.graph.increment_version(out)
    if write_ring:
        torch.autograd.graph.increment_version(ring)
    else:
        # A long pass can wrap many times. Finish every read of the old history before writing each slot at most once.
        ring.index_copy_(0, sequence[-slots:] % slots, normalized[-slots:])
    return out


# Keep at most 24 MiB of normalized rows at width 8,192. Short prompts cost less in one launch.
NGRAM_PREFILL_MIN = 2048
_NGRAM_TILE_ROWS = 768


def ngram_prefill(state, key, value, norm_query, norm_key, norm_conv, eps, streams, hidden, ring, conv, sequence, dilation, *, fresh):
    """FP32 residual, contiguous inputs and consecutive positions. Write the gate into its final output rows
    and consume it there. Each tile reads its left context from the ring updated by the preceding tile."""
    tokens, width = state.shape
    out = torch.empty_like(state)
    # Balance the tiles so a short tail never pays for a full pair of launches.
    tiles = max(1, triton.cdiv(tokens, _NGRAM_TILE_ROWS))
    rows = triton.cdiv(tokens, tiles)
    scratch = out.new_empty((rows, width))
    flag = pdl.enabled(state.device)
    for start in range(0, tokens, rows):
        span = slice(start, start + rows)
        x, gated = state[span], out[span]
        normalized = scratch[:x.shape[0]]
        _ngram_gate_into(x, key[span], value[span], norm_query, norm_key, norm_conv, eps, streams, hidden, gated, normalized, flag)
        ngram_conv(x, gated, normalized, ring, conv, sequence[span], dilation, fresh=fresh and start == 0, reuse_gated=True)
    return out
