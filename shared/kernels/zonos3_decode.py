# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Single-row operations for ZONOS3 Full AttnRes, latent experts and DeltaNet on resident CUDA tensors."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from . import pdl


# On older Triton versions the launch keyword itself is unavailable.
def _launch(device):
    return {"PDL": True, "launch_pdl": True} if pdl.enabled(device) else {"PDL": False}


@triton.jit
def _embed(Ids, Tables, Y, TEXT_ROWS: tl.constexpr, PDL: tl.constexpr):
    pdl.start(PDL)
    pdl.wait(PDL)
    col = tl.program_id(0) * 64 + tl.arange(0, 64)
    value = tl.full((64,), 0, tl.bfloat16)
    for i in tl.static_range(11):
        row = tl.load(Ids + i).to(tl.int32)
        limit = TEXT_ROWS if i == 10 else 4098
        valid = (row >= 0) & (row < limit)
        tl.device_assert(valid, "ZONOS embedding ID out of range")
        x = tl.load(Tables[i] + row * 1024 + col, valid, 0.)
        # Keep the eleven separate lookups' original left-to-right BF16 rounding.
        if i == 0:
            value = x
        else:
            value = (value.to(tl.float32) + x.to(tl.float32)).to(tl.bfloat16)
    tl.store(Y + col, value)


def embed(ids, tables):
    out = tables[0].new_empty(1, 1024)
    _embed[(16,)](ids, tables, out, tables[-1].shape[0], num_warps=1, **_launch(ids.device))
    return out


@triton.jit
def _recent(History, Penalized, Seen, PDL: tl.constexpr):
    pdl.start(PDL)
    book = tl.program_id(0)
    row = tl.arange(0, 128)
    pdl.wait(PDL)
    code = tl.load(History + row * 10 + book, row < 96, 4096).to(tl.int32)
    valid = (code >= 0) & (code < 4096) & tl.load(Penalized + book)
    # Repeated occurrences get the same penalty. Atomics keep simultaneous bits in the same word.
    tl.atomic_or(Seen + book * 128 + (code >> 5), 1 << (code & 31), mask=valid, sem="relaxed")


@triton.jit
def _sampling_logits(Logits, Seen, Invalid, Stop, Output, EOA: tl.constexpr,
                     PENALTY: tl.constexpr, TEMP: tl.constexpr, PDL: tl.constexpr):
    pdl.start(PDL)
    book = tl.program_id(1)
    code = tl.program_id(0) * 256 + tl.arange(0, 256)
    pos = book * 4098 + code
    valid = code < 4098
    pdl.wait(PDL)
    value = tl.load(Logits + pos, valid, 0.).to(tl.float32)
    value = tl.where(tl.load(Invalid + code, valid, 0), -float("inf"), value)
    value = tl.where(code == EOA, value + tl.load(Stop), value)
    bits = tl.load(Seen + book * 128 + (code >> 5), code < 4096, 0)
    repeated = (bits & (1 << (code & 31))) != 0
    # PyTorch's CUDA scalar division multiplies by a reciprocal rounded to FP32.
    adjusted = tl.where(value > 0., value * (1. / PENALTY), value * PENALTY)
    tl.store(Output + pos, tl.where(repeated, adjusted, value) * (1. / TEMP), valid)


def sampling_logits(logits, recent, sampling, invalid, penalized, codebook_size, eoa_id, stop_bias):
    seen = torch.zeros((10, 128), dtype=torch.int32, device=logits.device)
    out = torch.empty_like(logits, dtype=torch.float32)
    launch = _launch(logits.device)
    _recent[(10,)](recent, penalized, seen, num_warps=4, **launch)
    _sampling_logits[(17, 10)](logits, seen, invalid, stop_bias, out, eoa_id,
                               sampling.repetition_penalty, sampling.temperature, num_warps=2, **launch)
    return out


@triton.jit
def _nucleus_scatter(Ordered, Order, Cumulative, Out, mass, PDL: tl.constexpr):
    pdl.start(PDL)
    book = tl.program_id(1)
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    offset = book * 4098 + col
    valid = col < 4098
    pdl.wait(PDL)
    prob = tl.load(Ordered + offset, valid, 0.)
    token = tl.load(Order + offset, valid, 0).to(tl.int32)
    total = tl.load(Cumulative + offset, valid, 0.)
    tl.store(Out + book * 4098 + token, tl.where(total - prob > mass, 0., prob), valid)


@triton.jit
def _normalize(Probs, Denom, Out, PDL: tl.constexpr):
    pdl.start(PDL)
    book = tl.program_id(1)
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    offset = book * 4098 + col
    pdl.wait(PDL)
    prob = tl.load(Probs + offset, col < 4098, 0.)
    total = tl.load(Denom + book)
    tl.store(Out + offset, tl.div_rn(prob, tl.where(total < 1e-8, 1e-8, total)), col < 4098)


def nucleus(probs, mass):
    # Keep PyTorch's exact tie order, prefix scan and sum in vocabulary order. With no min-p
    # filter the first token always survives, so an empty-row fallback is unnecessary.
    ordered, order = torch.sort(probs, dim=-1, descending=True)
    kept = torch.empty_like(probs)
    out = torch.empty_like(probs)
    launch = _launch(probs.device)
    _nucleus_scatter[(17, 10)](ordered, order, ordered.cumsum(-1), kept, mass, num_warps=2, **launch)
    _normalize[(17, 10)](kept, kept.sum(-1), out, num_warps=2, **launch)
    return out


@triton.jit
def _route(L, Bias, Latent, Ids, Rows, PDL: tl.constexpr):
    pdl.start(PDL)
    e = tl.arange(0, 64)
    bias = tl.load(Bias + e)
    pdl.wait(PDL)
    # Match CUDA topk's radix selection and its two-element descending sort.
    # Equal scores select the first two slots, then put the second one first.
    score = tl.load(L + e).to(tl.float32) - bias
    bits = score.to(tl.int32, bitcast=True)
    key = tl.where(bits < 0, bits ^ 0x7fffffff, bits)
    first = tl.argmax(key, 0)
    rest = tl.where(e == first, -2147483648, key)
    second = tl.argmax(rest, 0)
    equal = tl.max(key, 0) == tl.max(rest, 0)
    tl.store(Ids, tl.where(equal, second, first))
    tl.store(Ids + 1, tl.where(equal, first, second))
    col = tl.arange(0, 256)
    x = tl.load(Latent + col)
    tl.store(Rows + col, x)
    tl.store(Rows + 256 + col, x)


def route(logits, bias, latent):
    ids = torch.empty(2, dtype=torch.int64, device=latent.device)
    rows = latent.new_empty(2, 256)
    _route[(1,)](logits, bias, latent, ids, rows, num_warps=1, **_launch(latent.device))
    return ids, rows


@triton.jit
def _rope(X, Cos, Sin, Temp, Y, PDL: tl.constexpr):
    pdl.start(PDL)
    head = tl.program_id(0)
    pdl.wait(PDL)
    col = tl.arange(0, 16)
    off = head * 32 + col * 2
    a = tl.load(X + off).to(tl.float32)
    b = tl.load(X + off + 1).to(tl.float32)
    if Temp is not None:
        t = tl.abs(tl.load(Temp + head).to(tl.float32))
        a = (a * t).to(tl.bfloat16).to(tl.float32)
        b = (b * t).to(tl.bfloat16).to(tl.float32)
    c = tl.load(Cos + col)
    s = tl.load(Sin + col)
    # Explicit addition prevents contraction of the two FP32 products on Blackwell.
    even = tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=r,r,r", [a*c, b*s], dtype=tl.float32, is_pure=True, pack=1)
    odd = tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=r,r,r", [a*s, b*c], dtype=tl.float32, is_pure=True, pack=1)
    tl.store(Y + off, even)
    tl.store(Y + off + 1, odd)


def rope(x, cos, sin, temp):
    out = torch.empty_like(x)
    _rope[(x.shape[-2],)](x, cos, sin, temp, out, num_warps=1, **_launch(x.device))
    return out


@triton.jit
def _attnres_scores(Keys, Query, Scores, PDL: tl.constexpr):
    pdl.start(PDL)
    source = tl.program_id(0)
    col = tl.arange(0, 1024)
    # Only the immutable query weight is independent of the preceding write.
    q = tl.load(Query + col).to(tl.float32)
    pdl.wait(PDL)
    k = tl.load(Keys + source * 1024 + col).to(tl.float32)
    products = (k * q).to(tl.bfloat16).to(tl.float32)
    tl.store(Scores + source, tl.sum(products, 0))


@triton.jit
def _attnres_mix(Bank, Scores, Y, count, PDL: tl.constexpr):
    pdl.start(PDL)
    pdl.wait(PDL)
    source = tl.arange(0, 32)
    col = tl.program_id(0) * 64 + tl.arange(0, 64)
    values = tl.load(Bank + source[:, None] * 1024 + col[None, :], source[:, None] < count, 0.0).to(tl.float32)
    scores = tl.load(Scores + source, source < count, -float("inf"))
    exp = tl.exp(scores - tl.max(scores, 0))
    weights = (exp / tl.sum(exp, 0)).to(tl.bfloat16).to(tl.float32)
    # Match the two BF16 casts of the unfused mix. The parallel FP32 reductions can round differently.
    products = (values * weights[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + col, tl.sum(products, 0))


def attnres_mix(bank, keys, count, query):
    if count == 1:
        return bank[0]
    scores = bank.new_empty(count, dtype=torch.float32)
    _attnres_scores[(count,)](keys, query, scores, **_launch(keys.device))
    out = torch.empty_like(bank[0])
    _attnres_mix[(16,)](bank, scores, out, count, num_warps=2, **_launch(bank.device))
    return out


@triton.jit
def _attnres_write(X, V, K, Delta, eps: tl.constexpr, PDL: tl.constexpr):
    pdl.start(PDL)
    pdl.wait(PDL)
    col = tl.arange(0, 1024)
    x = tl.load(X + col)
    if Delta is not None:
        x = (x.to(tl.float32) + tl.load(Delta + col).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(V + col, x)
    xf = x.to(tl.float32)
    inv = tl.rsqrt(tl.sum(xf * xf, 0) * (1.0 / 1024.0) + eps)
    tl.store(K + col, xf * inv)


def attnres_write_(bank, keys, index, value, delta, eps):
    _attnres_write[(1,)](value, bank[index], keys[index], delta, eps, **_launch(bank.device))
    torch.autograd.graph.increment_version((bank, keys))


@triton.jit
def _prepare(X, C, W, A, B, LOG, DT, Y, G, BETA, HEADS: tl.constexpr, BLOCK: tl.constexpr, PDL: tl.constexpr):
    pdl.start(PDL)
    pdl.wait(PDL)
    # One program also prepares the head gates. The three historical taps are consecutive per channel.
    block = tl.program_id(0)
    if block == 0:
        h = tl.arange(0, HEADS)
        a = tl.load(A + h).to(tl.float32) + tl.load(DT + h).to(tl.float32)
        b = tl.load(B + h).to(tl.float32)
        softplus = tl.where(a > 20.0, a, libdevice.log1p(libdevice.exp(a)))
        tl.store(G + h, -libdevice.exp(tl.load(LOG + h).to(tl.float32)) * softplus)
        tl.store(BETA + h, tl.div_rn(1.0, 1.0 + libdevice.exp(-b)))
    else:
        i = (block - 1) * BLOCK + tl.arange(0, BLOCK)
        x0 = tl.load(C + i * 3)
        x1 = tl.load(C + i * 3 + 1)
        x2 = tl.load(C + i * 3 + 2)
        x3 = tl.load(X + i)
        v = x0.to(tl.float32) * tl.load(W + i * 4).to(tl.float32)
        v += x1.to(tl.float32) * tl.load(W + i * 4 + 1).to(tl.float32)
        v += x2.to(tl.float32) * tl.load(W + i * 4 + 2).to(tl.float32)
        v += x3.to(tl.float32) * tl.load(W + i * 4 + 3).to(tl.float32)
        tl.store(C + i * 3, x1)
        tl.store(C + i * 3 + 1, x2)
        tl.store(C + i * 3 + 2, x3)
        v = v.to(tl.bfloat16).to(tl.float32)
        tl.store(Y + i, tl.div_rn(v, 1.0 + libdevice.exp(-v)))


def prepare(qkv, conv_state, weight, a, b, a_log, dt_bias):
    mixed = torch.empty_like(qkv)
    decay = a.new_empty(a.shape, dtype=torch.float32)
    beta = torch.empty_like(decay)
    _prepare[(1 + qkv.numel() // 64,)](qkv, conv_state, weight, a, b, a_log, dt_bias, mixed, decay, beta, a.numel(), 64, num_warps=2, **_launch(qkv.device))
    torch.autograd.graph.increment_version(conv_state)
    return mixed, decay, beta


@triton.jit
def _gate(N, Z, Y, BLOCK: tl.constexpr, PDL: tl.constexpr):
    pdl.start(PDL)
    pdl.wait(PDL)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(N + col).to(tl.float32)
    z = tl.load(Z + col).to(tl.float32)
    tl.store(Y + col, n * tl.div_rn(z, 1.0 + libdevice.exp(-z)))


def gate(normalized, z):
    out = torch.empty_like(normalized)
    _gate[(normalized.numel() // 128,)](normalized, z, out, 128, num_warps=1, **_launch(normalized.device))
    return out


@triton.jit
def _combine(X, L, IDS, Y, D: tl.constexpr, PDL: tl.constexpr):
    pdl.start(PDL)
    pdl.wait(PDL)
    # Weight by the raw logits, without the selection bias.
    i = tl.load(IDS)
    j = tl.load(IDS + 1)
    x = tl.load(L + i).to(tl.float32)
    y = tl.load(L + j).to(tl.float32)
    high = tl.maximum(x, y)
    u = libdevice.exp(x - high)
    v = libdevice.exp(y - high)
    col = tl.arange(0, D)
    left = tl.load(X + col).to(tl.float32)
    right = tl.load(X + D + col).to(tl.float32)
    # Both products are rounded before the reduction, as in the multi-row path.
    a = (left * tl.div_rn(u, u + v)).to(tl.bfloat16).to(tl.float32)
    b = (right * tl.div_rn(v, u + v)).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + col, a + b)


def combine(rows, logits, ids):
    result = rows.new_empty(1, rows.shape[-1])
    _combine[(1,)](rows, logits, ids, result, rows.shape[-1], num_warps=2, **_launch(rows.device))
    return result
