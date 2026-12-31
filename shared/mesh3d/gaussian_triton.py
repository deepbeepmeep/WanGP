# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)

"""Tile-parallel Gaussian compositing and first derivatives. Imported only on the Triton path."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _shell_sources(DEPTH, SOURCE, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(DEPTH + p, p < H * W, other=0.)
    best = float("inf")
    src = tl.full((BLOCK,), -1, tl.int32)
    for step in tl.static_range(2, 9, 3):
        for axis in tl.static_range(4):
            if axis < 2:
                q = p // W * W + (p % W + W + (2 * axis - 1) * step) % W
            else:
                q = p + (2 * axis - 5) * step * W
            d = tl.load(DEPTH + q, (q >= 0) & (q < H * W), other=0.)
            take = (z > 0.) & (d > z * 1.15) & (d < best)
            src = tl.where(take, q, src)
            best = tl.where(take, d, best)
    tl.store(SOURCE + p, src, p < H * W)


def shell_sources(depth):
    h, w = depth.shape
    result = torch.empty_like(depth, dtype=torch.int32)
    _shell_sources[(triton.cdiv(h*w, 256),)](depth.contiguous(), result, h, w, 256)
    return result.flatten()


@triton.jit
def _compose(P, IDS, ENDS, OUT, DOUT, DP, W: tl.constexpr, H: tl.constexpr, K: tl.constexpr, GRAD: tl.constexpr, MEDIAN=None):
    tile = tl.program_id(0)
    side = (W + 7) // 8
    stride = W * H
    lanes = tl.arange(0, 64)
    x = (tile % side) * 8 + lanes % 8
    y = (tile // side) * 8 + lanes // 8
    pixel = y * W + x
    inside = (x < W) & (y < H)
    start = tl.load(ENDS + tile)
    end = tl.load(ENDS + tile + 1)
    trans = tl.full((64,), 1., tl.float32)
    if MEDIAN is not None:
        crossing = tl.full((64,), -1, tl.int32)
    if GRAD:
        dr = tl.load(DOUT + pixel, inside, 0.)
        dg = tl.load(DOUT + pixel + stride, inside, 0.)
        db = tl.load(DOUT + pixel + 2 * stride, inside, 0.)
        dz = tl.load(DOUT + pixel + 3 * stride, inside, 0.)
        da = tl.load(DOUT + pixel + 4 * stride, inside, 0.)
        # The suffix after splat i is the output minus the accumulated prefix.
        tail = (dr * tl.load(OUT + pixel, inside, 0.) + dg * tl.load(OUT + pixel + stride, inside, 0.)
                + db * tl.load(OUT + pixel + 2 * stride, inside, 0.) + dz * tl.load(OUT + pixel + 3 * stride, inside, 0.)
                + da * tl.load(OUT + pixel + 4 * stride, inside, 0.))
    else:
        red = tl.full((64,), 0., tl.float32)
        green = tl.full((64,), 0., tl.float32)
        blue = tl.full((64,), 0., tl.float32)
        depth = tl.full((64,), 0., tl.float32)
    base = start
    while base < end:
        idx = base + tl.arange(0, K)
        keep = idx < end
        p = tl.load(IDS + idx, keep, 0) * 11
        cx = tl.load(P + p, keep, 0.)
        cy = tl.load(P + p + 1, keep, 0.)
        a = tl.load(P + p + 2, keep, 0.)
        b = tl.load(P + p + 3, keep, 0.)
        c = tl.load(P + p + 4, keep, 0.)
        opacity = tl.load(P + p + 5, keep, 0.)
        r = tl.load(P + p + 6, keep, 0.)
        g = tl.load(P + p + 7, keep, 0.)
        color_b = tl.load(P + p + 8, keep, 0.)
        z = tl.load(P + p + 9, keep, 0.)
        radius = tl.load(P + p + 10, keep, 0.)
        u = x[:, None] - cx[None, :]
        v = y[:, None] - cy[None, :]
        valid = (tl.abs(x[:, None] - libdevice.rint(cx)[None, :]) <= radius[None, :])
        valid = valid & (tl.abs(y[:, None] - libdevice.rint(cy)[None, :]) <= radius[None, :])
        power = -.5 * (a[None, :] * u * u + c[None, :] * v * v) - b[None, :] * u * v
        raw = opacity[None, :] * tl.exp(power)
        alpha = tl.where(valid & (raw >= 1. / 255.), tl.minimum(raw, .99), 0.)
        remain = 1. - alpha
        after = trans[:, None] * tl.cumprod(remain, axis=1)
        before = after / remain
        if MEDIAN is not None:
            hit = (after <= .5) & (before > .5)
            found = tl.max(tl.where(hit, p[None, :] // 11, -1), 1)
            crossing = tl.where(crossing < 0, found, crossing)
        weight = alpha * before
        if GRAD:
            value = (dr[:, None] * r[None, :] + dg[:, None] * g[None, :] + db[:, None] * color_b[None, :]
                     + dz[:, None] * z[None, :] + da[:, None])
            suffix = tail[:, None] - tl.cumsum(weight * value, axis=1)
            tail -= tl.sum(weight * value, axis=1)
            dpower = tl.where((alpha > 0) & (raw < .99), alpha * (before * value - suffix / remain), 0.)
            tl.atomic_add(DP + p, tl.sum(dpower * (a[None, :] * u + b[None, :] * v), 0), keep, sem="relaxed")
            tl.atomic_add(DP + p + 1, tl.sum(dpower * (b[None, :] * u + c[None, :] * v), 0), keep, sem="relaxed")
            tl.atomic_add(DP + p + 2, -.5 * tl.sum(dpower * u * u, 0), keep, sem="relaxed")
            tl.atomic_add(DP + p + 3, -tl.sum(dpower * u * v, 0), keep, sem="relaxed")
            tl.atomic_add(DP + p + 4, -.5 * tl.sum(dpower * v * v, 0), keep, sem="relaxed")
            tl.atomic_add(DP + p + 5, tl.sum(dpower, 0) / tl.maximum(opacity, 1.e-10), keep, sem="relaxed")
            tl.atomic_add(DP + p + 6, tl.sum(weight * dr[:, None], 0), keep, sem="relaxed")
            tl.atomic_add(DP + p + 7, tl.sum(weight * dg[:, None], 0), keep, sem="relaxed")
            tl.atomic_add(DP + p + 8, tl.sum(weight * db[:, None], 0), keep, sem="relaxed")
            tl.atomic_add(DP + p + 9, tl.sum(weight * dz[:, None], 0), keep, sem="relaxed")
        elif OUT is not None:
            red += tl.sum(weight * r[None, :], 1)
            green += tl.sum(weight * g[None, :], 1)
            blue += tl.sum(weight * color_b[None, :], 1)
            depth += tl.sum(weight * z[None, :], 1)
        trans = tl.min(after, axis=1)
        base += K
        if OUT is None:
            # Only the first crossing is requested. Later splats cannot change it.
            if tl.min(((crossing >= 0) | ~inside).to(tl.int32), 0) != 0:
                base = end
    if OUT is None:
        depth_hit = tl.load(P + crossing * 11 + 9, crossing >= 0, 0.)
        tl.store(MEDIAN + pixel, depth_hit, inside)
    elif MEDIAN is not None:
        tl.store(MEDIAN + pixel, crossing, inside)
    if not GRAD and OUT is not None:
        tl.store(OUT + pixel, red, inside)
        tl.store(OUT + pixel + stride, green, inside)
        tl.store(OUT + pixel + 2 * stride, blue, inside)
        tl.store(OUT + pixel + 3 * stride, depth, inside)
        tl.store(OUT + pixel + 4 * stride, 1. - trans, inside)


def composite_depth(records, ids, ends, size):
    depth = records.new_empty((size, size))
    with torch.cuda.device(records.device):
        _compose[(len(ends) - 1,)](records, ids, ends, None, None, None, size, size, 16, False, depth)
    return depth


@triton.jit(do_not_specialize=["rows", "cols"])
def _filter_moments(X, F, Y, rows, cols, VERTICAL: tl.constexpr, BACK: tl.constexpr, B: tl.constexpr):
    # 15 contiguous channels per pixel. The transpose of the valid convolution
    # pads the incoming derivative with ten zeros on each side.
    lane = tl.program_id(0) * B + tl.arange(0, B)
    active = lane < rows * cols
    row, col = lane // cols, lane % cols
    diff: tl.constexpr = -10 if BACK else 10
    if VERTICAL:
        stride = cols
        base = lane
        coord = row
        length = rows + diff
    else:
        stride = 15
        base = lane + row * (diff * 15)
        coord = col // 15
        length = cols // 15 + diff
    result = tl.full((B,), 0., tl.float32)
    for tap in tl.static_range(11):
        offset = tap - 10 if BACK else tap
        if BACK:
            mask = active & (coord + offset >= 0) & (coord + offset < length)
        else:
            mask = active
        value = tl.load(X + base + offset * stride, mask, 0.)
        coefficient = tl.load(F + (10 - tap if BACK else tap))
        result = tl.fma(value, coefficient, result)
    tl.store(Y + lane, result, active)


def _filter_pass(x, kernel, vertical, backward):
    n, h, w, c = x.shape
    change = 10 if backward else -10
    out = x.new_empty((n, h + (change if vertical else 0), w + (0 if vertical else change), c))
    with torch.cuda.device(x.device):
        _filter_moments[(triton.cdiv(out.numel(), 256),)](
            x, kernel, out, out.shape[1], out.shape[2] * c, vertical, backward, 256)
    return out


class FilterMoments(torch.autograd.Function):
    """Separable 11-tap Gaussian on the five RGB moments for a single training image."""
    @staticmethod
    def forward(ctx, x, kernel):
        ctx.save_for_backward(kernel)
        return _filter_pass(_filter_pass(x, kernel, False, False), kernel, True, False)

    @staticmethod
    def backward(ctx, grad):
        kernel, = ctx.saved_tensors
        return _filter_pass(_filter_pass(grad.contiguous(), kernel, True, True), kernel, False, True), None


def composite_median(records, ids, ends, size):
    out = records.new_empty((5, size, size))
    median = ids.new_empty((size, size))
    with torch.cuda.device(records.device):
        _compose[(len(ends) - 1,)](records, ids, ends, out, None, None, size, size, 16, False, median)
    return out, median


class Composite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, records, ids, ends, width, height):
        out = records.new_empty((5, height, width))
        with torch.cuda.device(records.device):
            _compose[(len(ends) - 1,)](records, ids, ends, out, None, None, width, height, 16, False)
        ctx.save_for_backward(records, ids, ends, out)
        return out

    @staticmethod
    def backward(ctx, dout):
        records, ids, ends, out = ctx.saved_tensors
        grad = torch.zeros_like(records)
        with torch.cuda.device(records.device):
            _compose[(len(ends) - 1,)](records, ids, ends, out, dout.contiguous(), grad, out.shape[-1], out.shape[-2], 16, True)
        return grad, None, None, None, None


@triton.jit
def _update(X, GRAD, M, V, NORMALIZER, RATE, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = i < N
    g = tl.load(GRAD + i, keep, 0.) * tl.load(NORMALIZER)
    m = tl.load(M + i, keep, 0.) * .9 + .1 * g
    v = tl.load(V + i, keep, 0.) * .999 + .001 * g * g
    x = tl.load(X + i, keep, 0.) - RATE * m / (tl.sqrt(v) + 1.e-8)
    tl.store(X + i, tl.maximum(-1., tl.minimum(1., x)), keep)
    tl.store(M + i, m, keep)
    tl.store(V + i, v, keep)


def adam_step_(delta, grad, m, v, normalizer, rate):
    """Update bounded parameters and both moments without materializing a denominator."""
    n = delta.numel()
    with torch.cuda.device(delta.device):
        _update[(triton.cdiv(n, 256),)](delta, grad.contiguous(), m, v, normalizer, rate, n, 256)
    torch.autograd.graph.increment_version((delta, m, v))


@triton.jit
def _visible_adam(X, G, M, V, IDS, SCALES, rate, count, channels: tl.constexpr, relative: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    keep = i < count
    row = tl.load(IDS + i // channels, keep, 0)
    k = row * channels + i % channels
    g = tl.load(G + k, keep, 0.)
    m = tl.load(M + k, keep, 0.) * .9 + .1 * g
    v = tl.load(V + k, keep, 0.) * .999 + .001 * g * g
    delta = rate * m / (tl.sqrt(v) + 1.e-15)
    if relative:
        largest = tl.maximum(tl.load(SCALES + row*3), tl.load(SCALES + row*3 + 1))
        delta *= tl.exp(tl.maximum(largest, tl.load(SCALES + row*3 + 2)))
    tl.store(X + k, tl.load(X + k, keep, 0.) - delta, keep)
    tl.store(M + k, m, keep)
    tl.store(V + k, v, keep)


def visible_adam_(x, m, v, ids, rate, scales):
    channels = x.numel() // len(x)
    n = len(ids) * channels
    if n:
        with torch.cuda.device(x.device):
            _visible_adam[(triton.cdiv(n, 256),)](x, x.grad.contiguous(), m, v, ids, scales, rate, n, channels, scales is not None, 256)
        torch.autograd.graph.increment_version((x, m, v))
