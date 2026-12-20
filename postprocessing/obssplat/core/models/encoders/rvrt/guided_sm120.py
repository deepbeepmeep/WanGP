# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Fused width-128 guided alignment output projection and residual MLP on Ada and sm_120.

Backend of rvrt_guided_output and rvrt_guided_alignment. Each warp owns 16
complete rows through all three linears. Shared BF16 weight buffers
serve first the projection and then alternating expansion and contraction tiles.
"""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    DotOperandLayout,
    NVMMADistributedLayout,
    NVMMASharedLayout,
    SliceLayout,
    SwizzledSharedLayout,
)
from triton.experimental.gluon.language.extra import libdevice
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, mma_v2, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@gluon.jit
def _prefetch(weights, buf, bars, step: gl.constexpr):
    # The first four panels reduce the projected input. The next eight
    # alternate FC1 and FC2, with the first pair in flight as projection ends.
    if step < 12:
        slot: gl.constexpr = step % 2
        bar = bars.index(slot)
        if step >= 2:
            # All warps must have read the old panel before TMA overwrites it.
            gl.barrier()
        mbarrier.expect(bar, 128 * 64 * 2)
        if step < 4:
            tma.async_load(weights[0], [0, step * 64], bar, buf.index(slot))
        else:
            tma.async_load(weights[1 + slot], [0, (step // 2 - 2) * 64], bar, buf.index(slot))


@gluon.jit
def _panel(weights, buf, bars, step: gl.constexpr, LB: gl.constexpr):
    slot: gl.constexpr = step % 2
    mbarrier.wait(bars.index(slot), step // 2 % 2)
    if step >= 4 and slot == 0:
        w = buf.index(slot).load(LB)  # FC1 packed as [input, hidden]
    else:
        w = buf.index(slot).permute((1, 0)).load(LB)
    _prefetch(weights, buf, bars, step + 2)
    return w


@gluon.jit
def _copy(weights, buf, step: gl.constexpr, K: gl.constexpr, S: gl.constexpr):
    # WP, FC1.T and FC2 are all [128, 256]. Interleave the FC panels.
    if step < 3 * (256 // K):
        L: gl.constexpr = BlockedLayout([1, 8], [256 // K, K // 8], [4, 1], [1, 0])
        row = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(1, L)))
        col = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, L)))
        if step < 256 // K:
            ptr = weights[0] + step * K
        else:
            ptr = weights[1 + step % 2] + (step - 256 // K) // 2 * K
        async_copy.async_load(buf.index(step % S), ptr + row[:, None] * 256 + col[None, :])
        async_copy.commit_group()


@gluon.jit
def _read(weights, buf, bars, step: gl.constexpr, LB: gl.constexpr, K: gl.constexpr, S: gl.constexpr):
    if bars is not None:
        return _panel(weights, buf, bars, step, LB)
    else:
        # Publish this panel and release the previous one for refill.
        async_copy.wait_group(gl.constexpr(min(S - 2, 3 * (256 // K) - step - 1)))
        gl.barrier()
        _copy(weights, buf, step + S - 1, K, S)
        panel = buf.index(step % S)
        if step >= 256 // K and step % 2 == 0:
            return panel.load(LB)
        else:
            return panel.permute((1, 0)).load(LB)


@gluon.jit
def _linear_bias(ptr, N: gl.constexpr, ML: gl.constexpr):
    ch = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, ML)))
    return gl.load(ptr + ch).to(gl.bfloat16).to(gl.float32)


@gluon.jit
def _output_kernel(X, WEIGHTS, BP, B1, B2, OUT, rows, ADA: gl.constexpr):
    K: gl.constexpr = 32 if ADA else 64
    S: gl.constexpr = 5 if ADA else 2
    L: gl.constexpr = BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    ML: gl.constexpr = NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])
    LA: gl.constexpr = DotOperandLayout(0, ML, 2)
    LB: gl.constexpr = DotOperandLayout(1, ML, 2)
    if ADA:
        layout: gl.constexpr = SwizzledSharedLayout(8, 2, 4, [1, 0])
        buf = gl.allocate_shared_memory(gl.bfloat16, (S, 128, K), layout)
        bars = None
        for i in gl.static_range(S - 1):
            _copy(WEIGHTS, buf, i, K, S)
    else:
        buf = gl.allocate_shared_memory(gl.bfloat16, (2, 128, 64), WEIGHTS[0].layout)
        bars = mbarrier.allocate_mbarrier(2)
        for i in gl.static_range(2):
            mbarrier.init(bars.index(i), count=1)
            _prefetch(WEIGHTS, buf, bars, i)

    row = gl.program_id(0) * 64 + gl.arange(0, 64, layout=gl.constexpr(SliceLayout(1, L)))
    k = gl.arange(0, K, layout=gl.constexpr(SliceLayout(0, L)))
    proj = gl.full((64, 128), 0.0, gl.float32, layout=gl.constexpr(ML))
    for i in gl.static_range(256 // K):
        x = gl.load(X + row[:, None] * 256 + (k[None, :] + K * i), (row < rows)[:, None], 0.0)
        wp = _read(WEIGHTS, buf, bars, i, LB, K, S)
        proj = mma_v2(gl.convert_layout(x, LA), wp, proj, input_precision="ieee")
    skip = (proj + _linear_bias(BP, 128, ML)[None, :]).to(gl.bfloat16)

    # Keep only one panel of hidden columns live. Match the linear and GELU rounding
    # boundaries of guided_output_reference before accumulating into FC2.
    acc = gl.full((64, 128), 0.0, gl.float32, layout=gl.constexpr(ML))
    for i in gl.static_range(256 // K):
        zero = gl.full((64, K), 0.0, gl.float32, layout=gl.constexpr(ML))
        w1 = _read(WEIGHTS, buf, bars, 256 // K + 2 * i, LB, K, S)
        h = mma_v2(gl.convert_layout(skip, LA), w1, zero, input_precision="ieee")
        v = (h + _linear_bias(B1 + K * i, K, ML)[None, :]).to(gl.bfloat16).to(gl.float32)
        g = (0.5 * v) * (1.0 + libdevice.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
        operand = gl.convert_layout(g.to(gl.bfloat16), LA)
        w2 = _read(WEIGHTS, buf, bars, 256 // K + 1 + 2 * i, LB, K, S)
        acc = mma_v2(operand, w2, acc, input_precision="ieee")
    if not ADA:
        gl.barrier()
        for i in gl.static_range(2):
            mbarrier.invalidate(bars.index(i))
    out = (acc + _linear_bias(B2, 128, ML)[None, :]).to(gl.bfloat16)
    value = (out.to(gl.float32) + skip.to(gl.float32)).to(gl.bfloat16)
    ch = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, L)))
    gl.store(OUT + row[:, None] * 128 + ch[None, :], gl.convert_layout(value, L), (row < rows)[:, None])


def _descriptor(w: torch.Tensor) -> TensorDescriptor:
    # Convert once per call. A private dense allocation also ensures TMA alignment.
    packed = w.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format, copy=True)
    return TensorDescriptor.from_tensor(packed, [128, 64], NVMMASharedLayout(128, 16, 2))


def project_output(x: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> torch.Tensor:
    """Contiguous BF16 samples and validated projection parameters on the current device."""
    rows = x.numel() // 256
    out = x.new_empty((*x.shape[:-1], 128))
    if rows:
        wp, w1, w2 = weights
        ada = torch.cuda.get_device_capability(x.device) in ((8, 0), (8, 6), (8, 9))
        if ada:
            panels = tuple(
                w.to(dtype=torch.bfloat16, memory_format=torch.contiguous_format, copy=True)
                for w in (wp, w1.T, w2)
            )
        else:
            panels = tuple(_descriptor(w) for w in (wp, w1.T, w2))
        _output_kernel[(triton.cdiv(rows, 64),)](
            x, panels, *(b.contiguous() for b in biases), out, rows, ada, num_warps=4
        )
    return out
