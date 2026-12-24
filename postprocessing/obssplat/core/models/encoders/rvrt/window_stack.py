# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Execute a prepared RVRT window stack with private, per-invocation feature scratch."""

from __future__ import annotations

import torch
import triton

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except (ImportError, AttributeError):  # Triton < 3.3 without TensorDescriptor
    TensorDescriptor = None

from postprocessing.obssplat.core.models.encoders.rvrt.norm_triton import _boundary_kernel, boundary_reference
from postprocessing.obssplat.core.models.encoders.rvrt.project_attention import _run_attention, project_attention_reference
from postprocessing.obssplat.core.models.encoders.rvrt.window_tail import TAIL_SIZE, _tail_kernel, window_tail_reference


def _layers(params, config, eps):
    # Entry has the two input norms. Each block has its own attention parameters,
    # norm2, output consumer (next norm1 or group linear) and outer norm, if used.
    count = (len(config) - 1) // 3
    if (
        len(config) != 1 + 3 * count
        or count == 0
        or len(params) != 4 + 10 * count
        or len(eps) != 2 + 3 * count
        or config[-1] != 1
    ):
        raise ValueError("invalid window stack descriptor")
    for i in range(count):
        start = 4 + i * 10
        sh, sw, end = config[1 + 3 * i : 4 + 3 * i]
        yield params[start : start + 10], (sh, sw, bool(end), i + 1 == count), eps[2 + 3 * i : 5 + 3 * i]


def window_stack_reference(x, delta, post, gelu, params, config, eps, bf16_output=False):
    q, group = boundary_reference(x, delta, *params[:2], eps[0], *params[2:4], eps[1], False, None)
    base = group
    for par, (sh, sw, end, final), (e1, e2, e3) in _layers(params, config, eps):
        add, pw, pb, tail, nw, nb, cw, cb, bw, bb = par
        a = project_attention_reference(q, pw, pb, add, config[0], sh, sw)
        q, base = window_tail_reference(
            a,
            base,
            tail,
            nw,
            nb,
            e1,
            cw,
            cb,
            not end,
            e2,
            group if end else None,
            bw if end else None,
            bb if end else None,
            e3,
            final,
            post if final else None,
        )
        if end:
            group = base
    return q.bfloat16() if bf16_output else q


@torch.library.custom_op("wangp_obssplat::rvrt_window_stack", mutates_args=(), device_types="cuda")
def window_stack(
    x: torch.Tensor,
    delta: torch.Tensor | None,
    post: torch.Tensor | None,
    gelu: torch.Tensor,
    params: list[torch.Tensor],
    config: list[int],
    eps: list[float],
    bf16_output: bool = False,
) -> torch.Tensor:
    """Window stack, including entry norm and the final norm/post. Does not modify inputs."""
    return _run_stack(x, delta, post, gelu, params, config, eps, bf16_output, False)


@torch.library.custom_op("wangp_obssplat::rvrt_window_stack_", mutates_args=("x", "delta"), device_types="cuda")
def window_stack_(
    x: torch.Tensor,
    delta: torch.Tensor | None,
    post: torch.Tensor | None,
    gelu: torch.Tensor,
    params: list[torch.Tensor],
    config: list[int],
    eps: list[float],
) -> None:
    """Consume private BF16 convolution outputs, returning the final result in x."""
    if x.dtype != torch.bfloat16 or (delta is not None and delta.dtype != x.dtype):
        raise ValueError("in-place window scratch requires BF16 inputs")
    _run_stack(x, delta, post, gelu, params, config, eps, True, True)


def _run_stack(x, delta, post, gelu, params, config, eps, bf16_output, consume):
    b, t, h, w, c = x.shape
    if (
        c != 128
        or not config
        or config[0] not in (1, 2)
        or any(
            z is not None and (z.shape != x.shape or z.dtype not in (torch.bfloat16, torch.float32))
            for z in (x, delta, post)
        )
        or any(
            z is not None and (not z.is_contiguous() or z.device != x.device)
            for z in (x, delta, post, *params)
        )
    ):
        raise ValueError("invalid window stack inputs")
    layers = list(_layers(params, config, eps))
    wd = config[0]
    n = wd * 64
    if (
        gelu.shape != (65536,)
        or gelu.dtype != torch.bfloat16
        or gelu.device != x.device
        or not gelu.is_contiguous()
    ):
        raise ValueError("invalid BF16 activation table")
    if any(z.shape != (128,) or z.dtype != torch.float32 for z in params[:4]):
        raise ValueError("invalid entry norm parameters")
    rows = b * t * h * w
    # Entry normalization reads complete, disjoint rows before replacing x.
    # The first attention starts after the last read of delta. The FP32 skip
    # paths and the borrowed outer residual (post) stay independent.
    q = x if consume else x.new_empty(x.shape, dtype=torch.bfloat16)
    a = delta if consume and delta is not None else torch.empty_like(q)
    group = x.new_empty(x.shape, dtype=torch.float32)
    inner = torch.empty_like(group)
    capability = torch.cuda.get_device_capability(x.device)
    hopper = capability == (9, 0)
    sm120 = capability == (12, 0)
    ada = capability in ((8, 0), (8, 6), (8, 9))
    from postprocessing.obssplat.core.utils.triton_compat import gluon_supported, tma_descriptor_supported

    # q and a are BF16; group and inner are FP32. For a cache-sized stack
    # prefer to keep an inner layer's base for the later group skip.
    l2_size = getattr(torch.cuda.get_device_properties(x.device), "L2_cache_size", 0)
    fits = (ada or sm120) and l2_size > 0 and rows * c * 12 <= l2_size
    use_gluon = gluon_supported()
    use_tma = TensorDescriptor is not None and tma_descriptor_supported()
    with torch.cuda.device(x.device):
        # One warp per row on Ada keeps both norm reductions warp-local.
        entry_rows = 8 if ada else 16
        _boundary_kernel[(triton.cdiv(rows, entry_rows),)](
            x,
            delta if delta is not None else x,
            *params[:4],
            x,
            q,
            group,
            rows,
            eps[0],
            eps[1],
            delta is not None,
            delta is not None and delta.dtype == x.dtype == torch.bfloat16,
            True,
            False,
            False,
            entry_rows,
            ada and rows <= (1 << 24),
            num_warps=8 if ada else 4,
        )
        base = group
        for par, (sh, sw, end, final), (e1, e2, e3) in layers:
            add, pw, pb, tail, nw, nb, cw, cb, bw, bb = par
            if (
                not (0 <= sh < 8 and 0 <= sw < 8)
                or add.shape != ((1 + bool(sh)) * (1 + bool(sw)), 4, n, n)
                or pw.shape != (4, 96, 128)
                or pb.shape != (4, 96)
                or not (
                    tail.shape == (TAIL_SIZE,)
                    or (end and (hopper or ada or sm120) and tail.shape == (TAIL_SIZE // 128 + 128, 128))
                    or (not end and (ada or sm120) and tail.shape == (TAIL_SIZE // 128, 128))
                )
                or any(z.dtype != torch.bfloat16 for z in par[:4])
                or any(z.dtype != torch.float32 for z in par[4:])
                or cw.shape != ((128, 128) if end else (128,))
                or any(z.shape != (128,) for z in (nw, nb, cb, bw, bb))
            ):
                raise ValueError("invalid packed parameters for window stack layer")
            _run_attention(q, pw, pb, add, a, wd, sh, sw, capability)
            # The tail owns complete, disjoint rows. Both its residuals are
            # private allocations and can be updated after loading the old row.
            if tail.ndim == 2 and tail.data_ptr() % 16:
                tail = tail.clone()
            args = (
                a,
                base,
                tail,
                nw,
                nb,
                cw,
                cb,
                inner if final and not bf16_output else q,
                group if end else inner,
                rows,
                e1,
                e2,
                not end,
                group if end else None,
                bw if end else None,
                bb if end else None,
                post if final else None,
                e3,
                final,
                gelu,
            )
            launched = False
            if use_gluon and tail.ndim == 2 and (ada or (sm120 and rows <= (1 << 24))):
                try:
                    from postprocessing.obssplat.core.models.encoders.rvrt.tail_sm120 import _descriptor, _tail
                except (ImportError, AttributeError):  # Triton versions without Gluon warp MMA
                    pass
                else:
                    _tail[(triton.cdiv(rows, 64),)](
                        *args,
                        None if ada else _descriptor(tail),
                        fits and not end,
                        rows > (1 << 24),
                        num_warps=4,
                    )
                    launched = True
            if not launched:
                slabs = hidden = None
                if tail.ndim == 2:
                    if not use_tma:
                        raise RuntimeError(
                            "2D packed RVRT tail requires triton TensorDescriptor or Gluon tail_sm120"
                        )
                    slabs = TensorDescriptor.from_tensor(tail, [128, 128])
                    if sm120:
                        hidden = TensorDescriptor.from_tensor(tail, [64, 128])
                # Eight warps reduce spilling of the residual and hidden expansion on Ada.
                # With linear weights on SM120 the 64-row tile spills the
                # residual and accumulator. Keep the four-warp reduction order.
                block = 32 if sm120 and slabs is None else 64
                _tail_kernel[(triton.cdiv(rows, block),)](
                    *args, rows <= (1 << 24), slabs, hidden, block, num_warps=8 if ada else 4
                )
            base = group if end else inner
    return q if bf16_output else inner


@window_stack.register_fake
def _(x, delta, post, gelu, params, config, eps, bf16_output=False):
    return x.new_empty(x.shape, dtype=torch.bfloat16 if bf16_output else torch.float32)
