# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A residual writer's refusal edit on residual streams (Qwen4's hyper-connections): y' = y + u^T (k (u y)) with two orthonormal directions u [2, hidden]
and k [2, 2], applied to an output before its injection, or to the streams it was already written into (the streams' change along u is the injected
part of u y). Float32 throughout. One program per stream row (or per token): its dots are summed in a fixed order, so a row's result never depends on the
other rows of a pass (a verification window computes each token as a pass of one row does)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _dots(x, U, c, H):
    u0 = tl.load(U + c, c < H, 0)
    u1 = tl.load(U + H + c, c < H, 0)
    return u0, u1, tl.sum(x * u0, 0), tl.sum(x * u1, 0)


@triton.jit(do_not_specialize=['ROWS'])
def _components(STATE, U, OUT, ROWS, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    s = tl.load(STATE + row * H + c, c < H, 0)
    _, _, d0, d1 = _dots(s, U, c, H)
    tl.store(OUT + 2 * row, d0)
    tl.store(OUT + 2 * row + 1, d1)


@triton.jit(do_not_specialize=['ROWS'])
def _correct(STATE, U, K, BEFORE, U_NEXT, NEXT, ROWS, H: tl.constexpr, BLOCK: tl.constexpr, HAS_NEXT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    s = tl.load(STATE + row * H + c, c < H, 0)
    u0, u1, d0, d1 = _dots(s, U, c, H)
    d0 = d0 - tl.load(BEFORE + 2 * row)
    d1 = d1 - tl.load(BEFORE + 2 * row + 1)
    t0 = tl.load(K) * d0 + tl.load(K + 1) * d1
    t1 = tl.load(K + 2) * d0 + tl.load(K + 3) * d1
    s = s + t0 * u0 + t1 * u1
    tl.store(STATE + row * H + c, s, c < H)
    if HAS_NEXT:
        _, _, n0, n1 = _dots(s, U_NEXT, c, H)
        tl.store(NEXT + 2 * row, n0)
        tl.store(NEXT + 2 * row + 1, n1)


@triton.jit(do_not_specialize=['TOKENS'])
def _inject(STATE, OUT, Y, W, U, K, U_NEXT, NEXT, TOKENS, H: tl.constexpr, STREAMS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    y = tl.load(Y + token * H + c, c < H, 0).to(tl.float32)
    u0, u1, d0, d1 = _dots(y, U, c, H)
    t0 = tl.load(K) * d0 + tl.load(K + 1) * d1
    t1 = tl.load(K + 2) * d0 + tl.load(K + 3) * d1
    y = y + t0 * u0 + t1 * u1
    for stream in tl.static_range(STREAMS):
        row = token * STREAMS + stream
        s = tl.load(STATE + row * H + c, c < H, 0) + y * tl.load(W + row)
        tl.store(OUT + row * H + c, s, c < H)
        _, _, n0, n1 = _dots(s, U_NEXT, c, H)
        tl.store(NEXT + 2 * row, n0)
        tl.store(NEXT + 2 * row + 1, n1)


def _warps(hidden):
    return 4 if hidden <= 4096 else 8


def components(state, u, hidden):
    """u . each stream of state [tokens, streams * hidden] (float32, contiguous): [tokens * streams, 2]."""
    rows = state.numel() // hidden
    out = torch.empty(rows, 2, dtype=torch.float32, device=state.device)
    if rows:
        _components[(rows,)](state, u, out, rows, hidden, triton.next_power_of_2(hidden), num_warps=_warps(hidden))
    return out


def correct_(state, u, k, before, hidden, u_next=None):
    """The edit of what a writer added to state since components() gave before, in place; with u_next, the corrected streams' components along it."""
    rows = state.numel() // hidden
    following = torch.empty(rows, 2, dtype=torch.float32, device=state.device) if u_next is not None else before
    if rows:
        _correct[(rows,)](state, u, k, before, u if u_next is None else u_next, following, rows, hidden, triton.next_power_of_2(hidden), u_next is not None, num_warps=_warps(hidden))
        torch.autograd.graph.increment_version(state)
    return following if u_next is not None else None


def inject(state, output, weights, u, k, u_next, hidden, streams):
    """A new state: state [tokens, streams * hidden] plus the edited output [tokens, hidden] times its inject weights [tokens, streams]; and the new streams'
    components along u_next [tokens * streams, 2]."""
    tokens = output.shape[0]
    out = torch.empty_like(state)
    following = torch.empty(tokens * streams, 2, dtype=torch.float32, device=state.device)
    if tokens:
        _inject[(tokens,)](state, out, output, weights, u, k, u_next, following, tokens, hidden, streams, triton.next_power_of_2(hidden), num_warps=_warps(hidden))
    return out, following


from .triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
