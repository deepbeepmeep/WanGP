# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One conjugate-gradient step, retaining PyTorch's FP32 reduction order."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

def prepare_step(solution, residual, direction, energy, done, *, free, weight_x, weight_y, screen, tolerance):
    """Bind the launches and reuse the two image-sized work buffers for this solve only."""
    from functools import partial

    height, width = direction.shape[-2:]
    channels = direction.shape[1] if direction.ndim == 4 else 1
    area, systems = height * width, energy.numel()
    shape = (height, width, channels, 0 if free.ndim == 2 else area)
    # The dot products are dead before the residual squares, and the sums
    # are consumed before the next reduction. Keep PyTorch's summation order.
    product, terms = torch.empty_like(direction), torch.empty_like(direction)
    scalar = torch.empty_like(energy)
    samples = min(systems, max(1, (1 << 20) // area))

    def copy(x):
        return x.view(-1)[:samples * area].clone()

    def bind(kernel, args, scratch):
        def launch(count, inputs, config):
            block, warps = config
            return partial(kernel.run, *inputs, block=block, num_warps=warps, grid=(triton.cdiv(area, block), count),
                           warmup=False, enable_fp_fusion=False)

        def prepare():
            buffers = scratch()
            return lambda config: launch(samples, buffers, config)()

        config = _TUNER.config(kernel.__name__, "fp32", direction.device, ((1024, 4), (512, 4), (1024, 8)),
                               prepare, area >= 65536)
        return launch(systems, args, config)

    inputs, stencil = (direction, free, done), (weight_x, weight_y, screen)
    operator = bind(_operator_kernel, (inputs, stencil, (product, terms), shape),
                    lambda: (inputs, stencil, (copy(direction), copy(direction)), shape))
    update = bind(_update_kernel, ((solution, residual, direction), (product, terms), (energy, scalar, done), area),
                  lambda: ((copy(solution), copy(residual), direction), (residual, copy(direction)), (energy, energy, done), area))
    change = bind(_direction_kernel, (direction, residual, (scalar, done), area),
                  lambda: (copy(direction), residual, (torch.ones_like(energy), done), area))
    # One scalar per system (at most 35 in a recovery batch).
    advance = partial(_advance_kernel.run, energy, scalar, done, systems, tolerance, block=64,
                      grid=(triton.cdiv(systems, 64),), num_warps=1, warmup=False, enable_fp_fusion=False)
    reduce = partial(torch.sum, terms, dim=(-2, -1), keepdim=True, out=scalar)
    written = (solution, residual, direction, energy, done, product, terms, scalar)

    def step():
        operator()
        reduce()
        update()
        reduce()
        advance()
        change()
        torch.autograd.graph.increment_version(written)

    return step


@triton.jit
def _operator_kernel(
    inputs: tl.tuple,
    stencil: tl.tuple,
    outputs: tl.tuple,
    shape: tl.tuple,
    block: tl.constexpr,
) -> None:
    direction_ptr, free_ptr, done_ptr = inputs
    wx_ptr, wy_ptr, screen = stencil
    product_ptr, dp_ptr = outputs
    height, width, channels, free_batch = shape
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    area = height * width
    mask = pixel < area
    system = tl.program_id(1)
    # One row of the launch grid owns a system. A finished system's scratch
    # may remain untouched because no subsequent update will consume it.
    if tl.load(done_ptr + system):
        return
    index = system * area + pixel
    row = pixel // width
    col = pixel - row * width
    batch = system // channels
    free_index = batch * free_batch + pixel
    right, left = mask & (col < width - 1), mask & (col >= 1)
    down, up = mask & (row < height - 1), mask & (row >= 1)
    direction = tl.load(direction_ptr + index, mask=mask, other=0.0)
    # The initial residual vanishes at fixed pixels. Every product is masked
    # below, so direction stays zero there throughout the recurrence.
    free = tl.load(free_ptr + free_index, mask=mask, other=0)
    center = direction
    xr = tl.load(direction_ptr + index + 1, mask=right, other=0.0)
    xl = tl.load(direction_ptr + index - 1, mask=left, other=0.0)
    xd = tl.load(direction_ptr + index + width, mask=down, other=0.0)
    xu = tl.load(direction_ptr + index - width, mask=up, other=0.0)
    wx_row = batch * height * (width - 1) + row * (width - 1) + col
    wy_row = batch * (height - 1) * width + row * width + col
    wr = tl.load(wx_ptr + wx_row, mask=right, other=0.0)
    wl = tl.load(wx_ptr + wx_row - 1, mask=left, other=0.0)
    wd = tl.load(wy_ptr + wy_row, mask=down, other=0.0)
    wu = tl.load(wy_ptr + wy_row - width, mask=up, other=0.0)
    acc = tl.full([block], 0, tl.float32)
    # Force each FP32 product to round before the following add, including
    # packed instructions on Blackwell (also used for unaligned row widths).
    acc = tl.where(right, acc + tl.fma(wr, center - xr, 0.), acc)
    acc = tl.where(left, acc - tl.fma(wl, xl - center, 0.), acc)
    acc = tl.where(down, acc + tl.fma(wd, center - xd, 0.), acc)
    acc = tl.where(up, acc - tl.fma(wu, xu - center, 0.), acc)
    product = (acc + tl.fma(screen, center, 0.)) * free
    tl.store(product_ptr + index, product, mask=mask)
    tl.store(dp_ptr + index, direction * product, mask=mask)


@triton.jit(do_not_specialize=["area"], do_not_specialize_on_alignment=["area"])
def _update_kernel(
    state: tl.tuple,
    products: tl.tuple,
    control: tl.tuple,
    area,
    block: tl.constexpr,
) -> None:
    solution_ptr, residual_ptr, direction_ptr = state
    product_ptr, rr_ptr = products
    energy_ptr, dot_ptr, done_ptr = control
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    mask = pixel < area
    system = tl.program_id(1)
    if tl.load(done_ptr + system):
        return
    index = system * area + pixel
    dot = tl.load(dot_ptr + system)
    step = tl.div_rn(tl.load(energy_ptr + system), tl.where(dot < 1e-30, 1e-30, dot))
    solution = tl.load(solution_ptr + index, mask=mask, other=0.0)
    residual = tl.load(residual_ptr + index, mask=mask, other=0.0)
    moved = solution + tl.fma(step, tl.load(direction_ptr + index, mask=mask, other=0.0), 0.)
    reduced = residual - tl.fma(step, tl.load(product_ptr + index, mask=mask, other=0.0), 0.)
    tl.store(rr_ptr + index, reduced * reduced, mask=mask)
    tl.store(solution_ptr + index, moved, mask=mask)
    tl.store(residual_ptr + index, reduced, mask=mask)


@triton.jit(do_not_specialize=["area"], do_not_specialize_on_alignment=["area"])
def _direction_kernel(
    direction_ptr: tl.tensor,
    residual_ptr: tl.tensor,
    control: tl.tuple,
    area,
    block: tl.constexpr,
) -> None:
    ratio_ptr, hold_ptr = control
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    mask = pixel < area
    system = tl.program_id(1)
    if tl.load(hold_ptr + system):
        return
    index = system * area + pixel
    ratio = tl.load(ratio_ptr + system)
    direction = tl.load(direction_ptr + index, mask=mask, other=0.0)
    residual = tl.load(residual_ptr + index, mask=mask, other=0.0)
    tl.store(direction_ptr + index, residual + tl.fma(ratio, direction, 0.), mask=mask)


# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
@triton.jit(do_not_specialize=["systems"], do_not_specialize_on_alignment=["systems"])
def _advance_kernel(energy_ptr, scalar_ptr, done_ptr, systems, tolerance, block: tl.constexpr):
    system = tl.program_id(0) * block + tl.arange(0, block)
    mask = system < systems
    old = tl.load(energy_ptr + system, mask, 1.0)
    new = tl.load(scalar_ptr + system, mask, 0.0)
    done = tl.load(done_ptr + system, mask, 0) | (new < tolerance)
    tl.store(scalar_ptr + system, tl.div_rn(new, tl.where(done, 1., old)), mask)
    tl.store(energy_ptr + system, tl.where(done, old, new), mask)
    tl.store(done_ptr + system, done, mask)


from shared.kernels.triton_compilation_log import install_triton_compilation_logger
from shared.kernels.triton_tuner import LaunchTuner

install_triton_compilation_logger()
_TUNER = LaunchTuner("wangp_mundus_cg", 2, "Mundus Depth Alignment")
