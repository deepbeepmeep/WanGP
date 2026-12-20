# Copyright 2026 Latrix Labs / ObsSplat contributors. Licensed under Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# SPDX-License-Identifier: Apache-2.0
"""Inference window attention for 4 heads of width 32 on the RVRT feature grid.

One program projects and attends the tokens of one head in one (possibly shifted)
window. No partitioned features or QKV buffer is needed. The small per-head additive
matrices are prepared once per call, not once per window. They include the BF16
rounding *after* the relative bias and the shift mask have been added.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except (ImportError, AttributeError):  # Triton < 3.3 without TensorDescriptor
    TensorDescriptor = None

from postprocessing.obssplat.core.models.encoders.rvrt.window_tail import TAIL_SHAPES, TAIL_SIZE


def window_bias_reference(table, index, sh, sw, shared):
    n = index.shape[0]
    if shared:
        bias = table.flatten()[index].expand(4, n, n)
    else:
        bias = table[index].permute(2, 0, 1)
    r = torch.arange(n, device=table.device)
    rh, rw = r // 8 % 8 >= 8 - sh, r % 8 >= 8 - sw
    regions = [
        (a * (rh[:, None] != rh[None, :])) | (b * (rw[:, None] != rw[None, :]))
        for a in range(1 + bool(sh))
        for b in range(1 + bool(sw))
    ]
    return (
        torch.stack([bias + torch.where(mask.bool(), -100.0, 0.0) for mask in regions])
        .bfloat16()
        .contiguous()
    )


def pack_projection_reference(weight, bias):
    def pack(x):
        tail = x.shape[1:]
        parts = x.bfloat16().reshape(3, 4, 32, *tail).transpose(0, 1)
        return torch.cat((parts[:, :2].transpose(1, 2).reshape(4, 64, *tail), parts[:, 2]), 1)

    return pack(weight), pack(bias)


def window_parameters_reference(
    table, index, weight, bias, tail, sh, sw, shared, group_weight=None, tiled=False
):
    if group_weight is None and not tiled:
        packed = torch.cat([t.flatten() for t in tail]).bfloat16()
    else:
        wp, w1, w2, *biases = tail
        slabs = [wp.T, w1, w2.T, *biases]
        if group_weight is not None:
            slabs.append(group_weight)
        packed = torch.cat([t.reshape(-1) for t in slabs]).bfloat16().view(-1, 128)
    return (
        window_bias_reference(table, index, sh, sw, shared),
        *pack_projection_reference(weight, bias),
        packed,
    )


@triton.jit
def _prepare_kernel(
    TABLE,
    INDEX,
    W,
    B,
    OUT,
    WT,
    BT,
    WP,
    W1,
    W2,
    BP,
    B1,
    B2,
    TAIL,
    N: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    SHARED: tl.constexpr,
    ROWS: tl.constexpr,
    GROUP,
    TILED: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles: tl.constexpr = N * N // 256 * 4 * (1 + (SH > 0)) * (1 + (SW > 0))
    if pid >= tiles + 192:
        # Contiguous BF16 linear parameters for the output/MLP consumer.
        block = pid - tiles - 192
        tail_off = block * 128 + tl.arange(0, 128)
        if block < 128:
            value = tl.load(WP + ((tail_off % 128) * 128 + block if TILED else tail_off))
        elif block < 384:
            value = tl.load(W1 + tail_off - 16384)
        elif block < 640:
            off = tail_off - 49152
            value = tl.load(W2 + (off % 128 * 256 + off // 128 if TILED else off))
        elif block == 640:
            value = tl.load(BP + tail_off - 81920)
        elif block < 643:
            value = tl.load(B1 + tail_off - 82048)
        elif block == 643:
            value = tl.load(B2 + tail_off - 82304)
        elif GROUP is not None:
            value = tl.load(GROUP + tail_off - 82432)
        else:
            value = tl.full((128,), 0, tl.float32)
        tl.store(TAIL + tail_off, value)
    elif pid >= tiles:
        off = (pid - tiles) * 256 + tl.arange(0, 256)
        row = off // 128
        col = row % 96
        source = row // 96 * 32 + tl.where(col < 64, (col % 2) * 128 + col // 2, 256 + col - 64)
        tl.store(WT + off, tl.load(W + source * 128 + off % 128))
        tl.store(BT + row, tl.load(B + source), off % 128 == 0)
    else:
        cls = pid // (N * N // 256 * 4)
        head = pid // (N * N // 256) % 4
        off = (pid % (N * N // 256)) * 256 + tl.arange(0, 256)
        index = tl.maximum(0, tl.minimum(tl.load(INDEX + off), ROWS - 1)).to(tl.int32)
        if SHARED:
            bias = tl.load(TABLE + index)
        else:
            bias = tl.load(TABLE + index * 4 + head)
        r, c = off // N, off % N
        mask = ((cls // (1 + (SW > 0)) == 1) & ((r // 8 % 8 >= 8 - SH) != (c // 8 % 8 >= 8 - SH))) | (
            (SW > 0) & (cls % 2 == 1) & ((r % 8 >= 8 - SW) != (c % 8 >= 8 - SW))
        )
        tl.store(OUT + (cls * 4 + head) * N * N + off, bias + tl.where(mask, -100.0, 0.0))


def _bias_shape(index, sh, sw):
    return ((1 + bool(sh)) * (1 + bool(sw)), 4, index.shape[0], index.shape[1])


@torch.library.custom_op("wangp_obssplat::rvrt_inference_window_parameters", mutates_args=(), device_types="cuda")
def window_parameters(
    table: torch.Tensor,
    index: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    tail: list[torch.Tensor],
    sh: int,
    sw: int,
    shared: bool,
    group_weight: torch.Tensor | None = None,
    tiled: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack attention and tail. Tiled tails have 128 columns and an optional group linear slab."""
    n = index.shape[0]
    if (
        n not in (64, 128)
        or table.ndim != 2
        or table.shape[1] != 4
        or index.shape != (n, n)
        or not (0 <= sh < 8 and 0 <= sw < 8)
        or weight.shape != (384, 128)
        or bias.shape != (384,)
        or any(a.device != table.device or a.dtype != torch.float32 for a in (weight, bias))
        or (
            group_weight is not None
            and (
                group_weight.shape != (128, 128)
                or group_weight.device != table.device
                or group_weight.dtype != torch.float32
            )
        )
        or len(tail) != 6
        or any(
            t.shape != s or t.device != table.device or t.dtype != torch.float32
            for t, s in zip(tail, TAIL_SHAPES, strict=True)
        )
        or table.device != index.device
        or table.shape[0] == 0
        or table.dtype != torch.float32
        or index.dtype != torch.int64
    ):
        raise ValueError("invalid RVRT relative-position table or index")
    out = table.new_empty(_bias_shape(index, sh, sw), dtype=torch.bfloat16)
    wt = weight.new_empty((4, 96, 128), dtype=torch.bfloat16)
    bt = bias.new_empty((4, 96), dtype=torch.bfloat16)
    packed = weight.new_empty(_tail_shape(group_weight, tiled), dtype=torch.bfloat16)
    with torch.cuda.device(table.device):
        _prepare_kernel[(out.numel() // 256 + 384 * 128 // 256 + packed.numel() // 128,)](
            table.contiguous(),
            index.contiguous(),
            weight.contiguous(),
            bias.contiguous(),
            out,
            wt,
            bt,
            *(p.contiguous() for p in tail),
            packed,
            n,
            sh,
            sw,
            shared,
            table.numel() if shared else table.shape[0],
            group_weight.contiguous() if group_weight is not None else None,
            tiled or group_weight is not None,
        )
    return out, wt, bt, packed


def _tail_shape(group_weight, tiled):
    if group_weight is not None:
        return (TAIL_SIZE // 128 + 128, 128)
    return (TAIL_SIZE // 128, 128) if tiled else (TAIL_SIZE,)


@window_parameters.register_fake
def _(table, index, weight, bias, tail, sh, sw, shared, group_weight=None, tiled=False):
    return (
        table.new_empty(_bias_shape(index, sh, sw), dtype=torch.bfloat16),
        weight.new_empty((4, 96, 128), dtype=torch.bfloat16),
        bias.new_empty((4, 96), dtype=torch.bfloat16),
        weight.new_empty(_tail_shape(group_weight, tiled), dtype=torch.bfloat16),
    )


def project_attention_reference(x, weight, bias, add, wd, sh, sw):
    from postprocessing.obssplat.core.models.encoders.rvrt.layers import window_partition, window_reverse

    with torch.autocast(x.device.type, enabled=False):
        b, t, h, w, c = x.shape
        grid = (triton.cdiv(t, wd), triton.cdiv(h, 8), triton.cdiv(w, 8))
        dp, hp, wp = grid[0] * wd, grid[1] * 8, grid[2] * 8
        window = (wd, 8, 8)
        padded = F.pad(x, (0, 0, 0, wp - w, 0, hp - h, 0, dp - t))
        tokens = window_partition(torch.roll(padded, (-sh, -sw), (2, 3)), window)

        def unpack(p):
            dims = p.shape[2:]
            q, k = p[:, :64].reshape(4, 32, 2, *dims).unbind(2)
            return torch.cat((q.reshape(128, *dims), k.reshape(128, *dims), p[:, 64:].reshape(128, *dims)))

        qkv = F.linear(tokens, unpack(weight), unpack(bias))
        q, k, v = qkv.reshape(tokens.shape[0], wd * 64, 3, 4, 32).permute(2, 0, 3, 1, 4).unbind(0)
        idx = torch.arange(tokens.shape[0], device=x.device)
        cls = ((idx // grid[2] % grid[1] == grid[1] - 1) * int(bool(sh))) * (1 + bool(sw)) + (
            idx % grid[2] == grid[2] - 1
        ) * int(bool(sw))
        s = q.float() @ k.float().transpose(-1, -2) * (32**-0.5) + add[cls].float()
        p = (s - s.amax(-1, keepdim=True)).exp()
        out = (p.bfloat16().float() @ v.float()) / p.sum(-1, keepdim=True)
        out = out.bfloat16().transpose(1, 2).reshape_as(tokens)
        dense = window_reverse(out, window, b, dp, hp, wp)
        return torch.roll(dense, (sh, sw), (2, 3))[:, :t, :h, :w].contiguous()


@triton.jit
def _attention_kernel(
    X,
    WEIGHT,
    BIAS,
    ADD,
    OUT,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    WD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    WQ=None,
    WV=None,
    AD=None,
):
    pid = tl.program_id(0)
    head = pid % 4
    win = pid // 4
    N: tl.constexpr = WD * 64
    nw: tl.constexpr = ((W + 8 - 1) // 8)
    nh: tl.constexpr = ((H + 8 - 1) // 8)
    nd: tl.constexpr = ((T + WD - 1) // WD)
    wx = win % nw
    wy = win // nw % nh
    token = tl.arange(0, N)
    x = (wx * 8 + SW + token % 8) % (nw * 8)
    y = (wy * 8 + SH + token // 8 % 8) % (nh * 8)
    t = win // (nw * nh) % nd * WD + token // 64
    batch = (win // (nw * nh * nd)).to(tl.int64)
    row = ((batch * T + t) * H + y) * W + x
    valid = (x < W) & (y < H) & (t < T)
    channels = tl.arange(0, 128)
    ch = head * 32 + tl.arange(0, 32)
    # Out-of-grid tokens are zeros after normalization. The projected value of
    # such a token is the bias, not zero, and participates in the softmax.
    feat = tl.load(X + row[:, None] * 128 + channels[None, :], valid[:, None], 0.0)
    ck = head * 96 + tl.arange(0, 64)
    cv = head * 96 + 64 + tl.arange(0, 32)
    wqk = tl.load(WEIGHT + ck[:, None] * 128 + channels[None, :]) if WQ is None else WQ.load([head * 96, 0])
    wv = (
        tl.load(WEIGHT + cv[:, None] * 128 + channels[None, :])
        if WV is None
        else WV.load([head * 96 + 64, 0])
    )
    pair = (tl.dot(feat, tl.trans(wqk)) + tl.load(BIAS + ck)[None, :].to(tl.float32)).to(tl.bfloat16)
    q, k = tl.split(tl.reshape(pair, (N, 32, 2)))
    v = (tl.dot(feat, tl.trans(wv)) + tl.load(BIAS + cv)[None, :].to(tl.float32)).to(tl.bfloat16)
    cls = ((wy == nh - 1) & (SH > 0)).to(tl.int32) * (1 + (SW > 0)) + ((wx == nw - 1) & (SW > 0)).to(tl.int32)
    # Share both frames' K/V, but keep only 64 query rows of scores live.
    # Every query still normalizes over all WD*64 keys, including padding.
    if WD == 2:
        q0, q1 = tl.split(tl.permute(tl.reshape(q, (2, 64, 32)), (1, 2, 0)))
        r0, r1 = tl.split(tl.trans(tl.reshape(row, (2, 64))))
        m0, m1 = tl.split(tl.trans(tl.reshape(valid, (2, 64))))
    for part in tl.static_range(WD):
        if WD == 2:
            query = q0 if part == 0 else q1
            dst = r0 if part == 0 else r1
            mask = m0 if part == 0 else m1
        else:
            query = q
            dst = row
            mask = valid
        start = (cls * 4 + head) * N + part * 64
        additive = (
            tl.load(ADD + (start + tl.arange(0, 64)[:, None]) * N + token[None, :])
            if AD is None
            else AD.load([start, 0])
        )
        score = tl.dot(query, tl.trans(k)) * (32**-0.5) + additive.to(tl.float32)
        prob = tl.exp(score - tl.max(score, 1)[:, None])
        o = tl.dot(prob.to(tl.bfloat16), v) / tl.sum(prob, 1)[:, None]
        tl.store(OUT + dst[:, None] * 128 + ch[None, :], o, mask[:, None])


def _run_attention(x, weight, bias, add, out, wd, sh, sw, capability):
    from postprocessing.obssplat.core.utils.triton_compat import gluon_supported, tma_descriptor_supported

    b, t, h, w, _ = x.shape
    windows = b * triton.cdiv(t, wd) * triton.cdiv(h, 8) * triton.cdiv(w, 8)
    if gluon_supported() and capability in ((8, 0), (8, 6), (8, 9), (12, 0)):
        try:
            from postprocessing.obssplat.core.models.encoders.rvrt.project_sm120 import projected_attention
        except (ImportError, AttributeError):  # Triton versions without Gluon warp MMA
            pass
        else:
            # Bound the offsets even for lanes in the padded part of a window.
            small = windows * wd * 64 * 128 <= 1 << 31
            split_q = capability in ((8, 6), (8, 9)) or (capability == (8, 0) and h * w < 120_000)
            projected_attention[(4 * windows,)](
                x,
                weight,
                bias,
                add,
                out,
                t,
                h,
                w,
                wd,
                sh,
                sw,
                small,
                split_q,
                num_warps=4,
            )
            return
    hopper = capability == (9, 0)
    use_tma = TensorDescriptor is not None and tma_descriptor_supported()
    maps = ()
    if (
        use_tma
        and wd == 1
        and hopper
        and windows >= 256
        and weight.data_ptr() % 16 == 0
        and add.data_ptr() % 16 == 0
    ):
        # Each CTA consumes the same projection slabs and one complete spatial
        # bias tile. Stage them directly, leaving the input on its native grid.
        matrix = weight.view(384, 128)
        maps = (
            TensorDescriptor.from_tensor(matrix, [64, 128]),
            TensorDescriptor.from_tensor(matrix, [32, 128]),
            TensorDescriptor.from_tensor(add.view(-1, 64), [64, 64]),
        )
    elif use_tma and wd == 2 and hopper and windows >= 256 and add.data_ptr() % 16 == 0:
        maps = (None, None, TensorDescriptor.from_tensor(add.view(-1, 128), [64, 128]))
    # Keep the 4 heads of each window contiguous in gridDim.x to preserve L2 reuse
    # without hitting CUDA's 65,535 gridDim.y limit on 20-frame tiled streams.
    _attention_kernel[(4 * windows,)](x, weight, bias, add, out, t, h, w, wd, sh, sw, *maps, num_warps=4)


@torch.library.custom_op("wangp_obssplat::rvrt_project_attention", mutates_args=(), device_types="cuda")
def project_attention(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, add: torch.Tensor, wd: int, sh: int, sw: int
) -> torch.Tensor:
    """QKV linear and single-window softmax on the native feature grid (inference)."""
    b, t, h, w, c = x.shape
    n = wd * 64
    if (
        c != 128
        or wd not in (1, 2)
        or not (0 <= sh < 8 and 0 <= sw < 8)
        or weight.shape != (4, 96, 128)
        or bias.shape != (4, 96)
        or not (x.dtype == weight.dtype == bias.dtype == torch.bfloat16)
        or add.shape != ((1 + bool(sh)) * (1 + bool(sw)), 4, n, n)
        or add.dtype != torch.bfloat16
        or any(a.device != x.device for a in (weight, bias, add))
    ):
        raise ValueError("incompatible window projection or additive bias")
    out = x.new_empty(x.shape)
    with torch.cuda.device(x.device):
        _run_attention(
            x.contiguous(),
            weight.contiguous(),
            bias.contiguous(),
            add.contiguous(),
            out,
            wd,
            sh,
            sw,
            torch.cuda.get_device_capability(x.device),
        )
    return out


@project_attention.register_fake
def _(x, weight, bias, add, wd, sh, sw):
    return x.new_empty(x.shape)
