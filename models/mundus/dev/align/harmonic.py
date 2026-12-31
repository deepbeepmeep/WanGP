# Adapted from Sperid Labs Corp., mundus-dev@362d9308504e5ca032cf6632296aaa4991a10598 (see models/mundus/LICENSE_Mundus.md).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""A screened Poisson solver whose links weaken at depth edges."""

from collections.abc import Callable
from functools import partial

import torch
from shared.kernels.dispatch import choose, cuda_inference
from shared.utils.phase_progress import check_abort
from torch import Tensor

try:
    from .cg import prepare_step
except (ImportError, OSError, RuntimeError):
    prepare_step = None

SOLVE_TOLERANCE = 1e-12
CHECK_INTERVAL = 50


def weighted_harmonic(
    initial: Tensor,
    fixed: Tensor,
    weight_x: Tensor,
    weight_y: Tensor,
    screen: float,
    *,
    iterations: int,
) -> Tensor:
    """Spread the fixed values over the free pixels, more easily where the edge weights are high."""
    free = ~fixed
    base = initial * fixed
    rhs = (-_divergence(base, weight_x, weight_y) + screen * initial) * free
    solution = initial * free
    residual = rhs - _operator(solution, free, weight_x, weight_y, screen)
    del rhs
    energy = (residual * residual).sum(dim=(-2, -1), keepdim=True)
    done = torch.zeros_like(energy, dtype=torch.bool)
    state = (solution, residual, residual.clone(), energy, done)
    accelerated = (prepare_step is not None and cuda_inference(solution, dtypes=(torch.float32,), hip=True)
                   and solution.is_contiguous() and residual.is_contiguous() and energy.numel() <= 65535)
    if choose("Mundus Depth Alignment", owned_triton=accelerated):
        step = prepare_step(
            *state,
            free=free.contiguous(),
            weight_x=weight_x.contiguous(),
            weight_y=weight_y.contiguous(),
            screen=screen,
            tolerance=SOLVE_TOLERANCE,
        )
    else:
        step = partial(_cg_step, *state, free=free, weight_x=weight_x, weight_y=weight_y, screen=screen)
    blocks, rest = divmod(iterations, CHECK_INTERVAL)
    for _ in range(blocks):
        check_abort()
        _block(step)
        if bool(done.all()):
            break
    for _ in range(rest):
        step()
    return solution * free + base


def _block(step: Callable[[], None]) -> None:
    for _ in range(CHECK_INTERVAL):
        step()


def _cg_step(
    solution: Tensor,
    residual: Tensor,
    direction: Tensor,
    energy: Tensor,
    done: Tensor,
    *,
    free: Tensor,
    weight_x: Tensor,
    weight_y: Tensor,
    screen: float,
) -> None:
    product = _operator(direction, free, weight_x, weight_y, screen)
    step = energy / (direction * product).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    moved = solution + step * direction
    reduced = residual - step * product
    next_energy = (reduced * reduced).sum(dim=(-2, -1), keepdim=True)
    converged = next_energy < SOLVE_TOLERANCE
    hold = done | converged
    solution.copy_(torch.where(done, solution, moved))
    residual.copy_(torch.where(done, residual, reduced))
    direction.copy_(torch.where(hold, direction, reduced + (next_energy / energy) * direction))
    energy.copy_(torch.where(hold, energy, next_energy))
    done.logical_or_(converged)


def _operator(values: Tensor, free: Tensor, weight_x: Tensor, weight_y: Tensor, screen: float) -> Tensor:
    masked = values * free
    return (_divergence(masked, weight_x, weight_y) + screen * masked) * free


def _divergence(values: Tensor, weight_x: Tensor, weight_y: Tensor) -> Tensor:
    flow_x = weight_x * (values[..., :, :-1] - values[..., :, 1:])
    flow_y = weight_y * (values[..., :-1, :] - values[..., 1:, :])
    out = torch.zeros_like(values)
    out[..., :, :-1] += flow_x
    out[..., :, 1:] -= flow_x
    out[..., :-1, :] += flow_y
    out[..., 1:, :] -= flow_y
    return out
