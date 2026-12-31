# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""FP32 camera, conic and tile operations for calibrated Gaussian views."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from shared.kernels.triton_compilation_log import install_triton_compilation_logger


@triton.jit(do_not_specialize=["N", "SIZE"])
def _tile_spans(RECORDS, COUNTS, START, SPAN, N, SIZE, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < N
    x = libdevice.nearbyint(tl.load(RECORDS + i*11, active, 0.)).to(tl.int32)
    y = libdevice.nearbyint(tl.load(RECORDS + i*11+1, active, 0.)).to(tl.int32)
    r = tl.load(RECORDS + i*11+10, active, 0.).to(tl.int32)
    x0, y0 = tl.maximum(x-r, 0) >> 3, tl.maximum(y-r, 0) >> 3
    x1, y1 = tl.minimum(x+r, SIZE-1) >> 3, tl.minimum(y+r, SIZE-1) >> 3
    span = tl.maximum(0, x1-x0+1)
    tl.store(COUNTS+i, span*tl.maximum(0, y1-y0+1), active)
    tl.store(START+i, y0*((SIZE+7) >> 3)+x0, active)
    tl.store(SPAN+i, span, active)


@triton.jit(do_not_specialize=["N", "COLS"])
def _tile_keys(ROWS, END, START, SPAN, KEYS, N, COLS, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < N
    row = tl.load(ROWS+i, active, 0)
    offset = i - tl.load(END+row-1, active & (row > 0), 0)
    span = tl.load(SPAN+row, active, 1)
    start = tl.load(START+row, active, 0)
    tl.store(KEYS+i, start+(offset//span)*COLS+offset%span, active)


@torch.no_grad()
def tile_rows(records, size):
    """Keep row-major footprints in stable depth order without building coordinate arrays."""
    side, n = (size+7)//8, len(records)
    counts, start, span = records.new_empty((3,n), dtype=torch.int32)
    with torch.cuda.device(records.device):
        if n:
            _launch(_tile_spans, (records, counts, start, span), (size,))
        rows = torch.repeat_interleave(counts)
        if not len(rows):
            return rows, counts.new_zeros(side*side+1)
        ends = counts.cumsum(0, dtype=torch.int32)
        keys = torch.empty_like(rows)
        _launch(_tile_keys, (rows, ends, start, span, keys), (side,), borrow=(1, 2, 3))
    keys, order = keys.sort(stable=True)
    tiles = torch.arange(side*side+1, device=keys.device, dtype=keys.dtype)
    return rows[order], torch.searchsorted(keys, tiles, out_int32=True)


@triton.jit(do_not_specialize=["N"])
def _frustum(XYZ, S, BOUNDS, K, MASK, N, NEAR, FAR, HALF, RAW: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    z = tl.load(XYZ + i * 3 + 2, valid, 0.)
    x = tl.load(XYZ + i * 3, valid, 0.)
    y = tl.load(XYZ + i * 3 + 1, valid, 0.)
    if BOUNDS is not None:
        bound = tl.load(BOUNDS + i, valid, 0.)
    else:
        s0 = tl.load(S + 3*i, valid, 0.)
        s1 = tl.load(S + 3*i + 1, valid, 0.)
        s2 = tl.load(S + 3*i + 2, valid, 0.)
        s = tl.maximum(s0, tl.maximum(s1, s2))
        if RAW:
            s = libdevice.exp(s)
        bound = 3.33 * s
    mask = (z > NEAR) & (z < FAR)
    mask &= tl.abs(x) < tl.div_rn(HALF, tl.load(K)) * z + 2. * bound
    mask &= tl.abs(y) < tl.div_rn(HALF, tl.load(K+4)) * z + 2. * bound
    tl.store(MASK+i, mask, valid)


def frustum(xyz, scales, bounds, k, size, near, far, raw):
    inside = xyz.new_empty(len(xyz), dtype=torch.bool)
    if len(inside):
        with torch.cuda.device(xyz.device):
            _launch(_frustum, (xyz, scales, bounds, k, inside),
                    (float(near), float(far), size*.5+2., raw),
                    "fixed" if bounds is not None else "raw" if raw else "linear")
    return inside


@triton.jit(do_not_specialize=["N", "SIZE"])
def _ahead(XYZ, K, SURFACE, HIT, N, SIZE, RATIO, NEAR, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    x = tl.load(XYZ + 3*i, valid, 0.)
    y = tl.load(XYZ + 3*i + 1, valid, 0.)
    z = tl.load(XYZ + 3*i + 2, valid, 0.)
    d = tl.maximum(1.e-6, z)
    u = tl.floor(tl.div_rn(tl.load(K)*x, d) + tl.load(K+2))
    v = tl.floor(tl.div_rn(tl.load(K+4)*y, d) + tl.load(K+5))
    inside = (z > NEAR) & (u >= 0) & (u < SIZE) & (v >= 0) & (v < SIZE)
    seen = tl.load(SURFACE + v.to(tl.int32)*SIZE + u.to(tl.int32), valid & inside, 0.)
    tl.store(HIT+i, True, valid & inside & (seen > 0) & (z < RATIO*seen))


def mark_ahead_(hit, camera, k, surface, ratio, near):
    if len(hit):
        with torch.cuda.device(camera.device):
            _launch(_ahead, (camera, k, surface, hit), (surface.shape[0], ratio, near), borrow=(2,))
        torch.autograd.graph.increment_version(hit)


@triton.jit(do_not_specialize=["N", "SIZE"])
def _conic(XYZ, AXES, ALPHA, K, DATA, KEEP, GRAD, DXYZ, DAXES, DALPHA, N, SIZE, BLOCK: tl.constexpr):
    # Dx and Dy are the rows of the local perspective Jacobian multiplied
    # by the three scaled ellipsoid axes. Recompute them for the reverse pass.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    z = tl.load(XYZ + 3*i + 2, valid, 1.)
    x = tl.div_rn(tl.load(XYZ + 3*i, valid, 0.), z)
    y = tl.div_rn(tl.load(XYZ + 3*i + 1, valid, 0.), z)
    fx, fy = tl.load(K), tl.load(K+4)
    sx, sy = tl.div_rn(fx, z), tl.div_rn(fy, z)
    a = tl.full((BLOCK,), 0., tl.float32)
    b = tl.full((BLOCK,), 0., tl.float32)
    c = tl.full((BLOCK,), 0., tl.float32)
    # PyTorch's three-element GPU sum reduces with two lanes. The first
    # accumulates elements 0 and 2, then combines with lane 1. This order
    # matters for thin ellipses whose determinant is close to zero.
    for lane in tl.static_range(3):
        j = (lane * 2) % 3
        ax = tl.load(AXES + 9*i + j, valid, 0.)
        ay = tl.load(AXES + 9*i + j + 3, valid, 0.)
        az = tl.load(AXES + 9*i + j + 6, valid, 0.)
        # Pin the rounding of products before the next addition. Packed FP32
        # instructions can otherwise contract even with enable_fp_fusion=False.
        dx, dy = (ax - tl.fma(x, az, 0.))*sx, (ay - tl.fma(y, az, 0.))*sy
        a += tl.fma(dx, dx, 0.)
        b += tl.fma(dx, dy, 0.)
        c += tl.fma(dy, dy, 0.)
    a, c = a+.3, c+.3
    area = tl.fma(a, c, 0.) - tl.fma(b, b, 0.)
    det = tl.maximum(area, 1.e-8)
    if GRAD is None:
        cx = tl.fma(x, fx, 0.) + (tl.load(K+2)-.5)
        cy = tl.fma(y, fy, 0.) + (tl.load(K+5)-.5)
        radius = tl.minimum(tl.ceil(3.33 * tl.sqrt_rn(tl.maximum(a,c))), SIZE*2.)
        opacity = tl.load(ALPHA + i, valid, 0.)
        keep = (cx+radius >= 0.) & (cy+radius >= 0.) & (cx-radius < SIZE) & (cy-radius < SIZE)
        keep &= (opacity >= 1./255.) & (area == area) & (det < float("inf"))
        tl.store(KEEP+i, keep, valid)
        tl.store(DATA+8*i, cx, valid)
        tl.store(DATA+8*i+1, cy, valid)
        tl.store(DATA+8*i+2, tl.div_rn(c, det), valid)
        tl.store(DATA+8*i+3, tl.div_rn(-b, det), valid)
        tl.store(DATA+8*i+4, tl.div_rn(a, det), valid)
        tl.store(DATA+8*i+5, opacity, valid)
        tl.store(DATA+8*i+6, z, valid)
        tl.store(DATA+8*i+7, radius, valid)
    else:
        # Differentiate the three entries of the inverse covariance, including
        # the determinant clamp. The pixel footprint and visibility are discrete.
        g0 = tl.load(GRAD+8*i+2, valid, 0.)
        g1 = tl.load(GRAD+8*i+3, valid, 0.)
        g2 = tl.load(GRAD+8*i+4, valid, 0.)
        gd = tl.fma(-g2, tl.div_rn(tl.div_rn(a, det), det), 0.) - tl.fma(g1, tl.div_rn(tl.div_rn(-b, det), det), 0.)
        gd = tl.where(area >= 1.e-8, gd - tl.fma(g0, tl.div_rn(tl.div_rn(c, det), det), 0.), 0.)
        da = tl.div_rn(g2, det) + tl.fma(gd, c, 0.)
        db = -tl.div_rn(g1, det) - tl.fma(gd, 2.*b, 0.)
        dc = tl.div_rn(g0, det) + tl.fma(gd, a, 0.)
        gx = tl.load(GRAD+8*i, valid, 0.)*fx
        gy = tl.load(GRAD+8*i+1, valid, 0.)*fy
        gsx = tl.full((BLOCK,), 0., tl.float32)
        gsy = tl.full((BLOCK,), 0., tl.float32)
        px = tl.full((BLOCK,), 0., tl.float32)
        py = tl.full((BLOCK,), 0., tl.float32)
        for lane in tl.static_range(3):
            j = (lane * 2) % 3
            az = tl.load(AXES + 9*i + j + 6, valid, 0.)
            ux = tl.load(AXES + 9*i + j, valid, 0.) - tl.fma(x, az, 0.)
            uy = tl.load(AXES + 9*i + j + 3, valid, 0.) - tl.fma(y, az, 0.)
            dx, dy = ux*sx, uy*sy
            du = tl.fma(da, 2.*dx, 0.) + tl.fma(db, dy, 0.)
            dv = tl.fma(dc, 2.*dy, 0.) + tl.fma(db, dx, 0.)
            gsx += tl.fma(du, ux, 0.)
            gsy += tl.fma(dv, uy, 0.)
            ax, ay = du*sx, dv*sy
            px += tl.fma(ax, az, 0.)
            py += tl.fma(ay, az, 0.)
            tl.store(DAXES + 9*i + j, ax, valid)
            tl.store(DAXES + 9*i + j + 3, ay, valid)
            tl.store(DAXES + 9*i + j + 6, tl.fma(-ax, x, 0.) - tl.fma(ay, y, 0.), valid)
        gx, gy = gx-px, gy-py
        gz = tl.load(GRAD+8*i+6, valid, 0.) - gsy*tl.div_rn(sy,z) - gsx*tl.div_rn(sx,z)
        gz -= gx*tl.div_rn(x,z) + gy*tl.div_rn(y,z)
        tl.store(DXYZ + 3*i, tl.div_rn(gx,z), valid)
        tl.store(DXYZ + 3*i + 1, tl.div_rn(gy,z), valid)
        tl.store(DXYZ + 3*i + 2, gz, valid)
        tl.store(DALPHA + i, tl.load(GRAD+8*i+5, valid, 0.), valid)


class Conic(torch.autograd.Function):
    """Project a row of scaled axes into each Gaussian's screen-space ellipse."""

    @staticmethod
    def forward(ctx, xyz, axes, opacity, k, size):
        n = len(xyz)
        data = xyz.new_empty((n, 8))
        keep = xyz.new_empty(n, dtype=torch.bool)
        ctx.save_for_backward(xyz, axes, k)
        if n:
            with torch.cuda.device(xyz.device):
                _launch(_conic, (xyz, axes, opacity, k, data, keep, None, None, None, None), (size,), "forward")
        return data, keep

    @staticmethod
    def backward(ctx, grad, _):
        xyz, axes, k = ctx.saved_tensors
        n = len(xyz)
        dxyz, daxes, dalpha = torch.empty_like(xyz), torch.empty_like(axes), xyz.new_empty(n)
        if n:
            with torch.cuda.device(xyz.device):
                _launch(_conic, (xyz, axes, None, k, None, None, grad.contiguous(), dxyz, daxes, dalpha),
                        (0,), "backward")
        return dxyz, daxes, dalpha, None, None


from shared.kernels.triton_tuner import LaunchTuner

_tuner = LaunchTuner("gaussian_projection", 2, "Gaussian projection", graph_timing=True)
_configs = ((256, 4), (128, 4), (512, 4))


def _launch(kernel, arrays, params, variant="fp32", *, borrow=()):
    """Benchmark only bounded scratch rows. Random-access tables are read-only."""
    n = len(arrays[0])

    def run(buffers, rows, config):
        block, warps = config
        kernel[(triton.cdiv(rows, block),)](*buffers, rows, *params, block, num_warps=warps, enable_fp_fusion=False)

    def scratch():
        rows = min(n, 131072)
        buffers = tuple(a if a is None or i in borrow else a[:rows].detach().clone()
                        for i, a in enumerate(arrays))
        return lambda cfg: run(buffers, rows, cfg)

    config = _tuner.config(kernel.__name__, variant, arrays[0].device, _configs, scratch, n >= 65536)
    run(arrays, n, config)


install_triton_compilation_logger()
