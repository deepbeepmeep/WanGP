"""
Copyright (c) 2024 by SageAttention team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import functools
import torch, math
import triton
import triton.language as tl
import torch.nn.functional as F

from shared.kernels.dispatch import triton_dtype_supported


@functools.cache
def _no_int8_dot(device):
    # Triton has no INT8 tensor-core product below sm_80 on NVIDIA GPUs (Turing)
    return torch.version.hip is None and torch.cuda.get_device_capability(device) < (8, 0)


@triton.jit
def _attn_fwd_inner(acc, l_i, old_m, q, q_scale, kv_len,
                    K_ptrs, K_bid_ptr, K_scale_ptr, V_ptrs, stride_kn, stride_vn, start_m,  
                    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,  
                    STAGE: tl.constexpr, offs_m: tl.constexpr, offs_n: tl.constexpr, FP16_DOT: tl.constexpr,
                    ):
    if STAGE == 1:
        lo, hi = 0, start_m * BLOCK_M
    elif STAGE == 2:
        lo, hi = start_m * BLOCK_M, tl.minimum((start_m + 1) * BLOCK_M, kv_len)
        lo = tl.multiple_of(lo, BLOCK_M)
        K_scale_ptr += lo // BLOCK_N
        K_ptrs += stride_kn * lo
        V_ptrs += stride_vn * lo
    elif STAGE == 3:
        lo, hi = 0, kv_len
    for start_n in range(lo, hi, BLOCK_N):
        kbid = tl.load(K_bid_ptr + start_n//BLOCK_N)
        if kbid:
            k_mask = offs_n[None, :] < (kv_len - start_n)   
            k = tl.load(K_ptrs, mask=k_mask, other=0)
            k_scale = tl.load(K_scale_ptr)
            if FP16_DOT:  # the INT8 values on FP16 tensor cores: exact (products below 2^14, sums of HEAD_DIM of them below 2^24 in FP32)
                qk = tl.dot(q, k.to(tl.float16), out_dtype=tl.float32) * q_scale * k_scale
            else:
                qk = tl.dot(q, k).to(tl.float32) * q_scale * k_scale
            qk = tl.where(offs_n[None, :] < kv_len - start_n, qk, -float("inf"))
            if STAGE == 2:
                qk = tl.where(offs_m[:, None] >= start_n + offs_n[None, :], qk, -float("inf"))
            new_m = tl.maximum(old_m, tl.max(qk, 1))
            safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
            p = tl.math.exp2(qk - safe_m[:, None])
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(old_m - safe_m)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]
            v = tl.load(V_ptrs, mask = offs_n[:, None] < (kv_len - start_n), other=0)
            p = p.to(tl.float16)                     
            acc += tl.dot(p, v, out_dtype=tl.float16)   
            old_m = new_m
        K_ptrs += BLOCK_N * stride_kn
        K_scale_ptr += 1
        V_ptrs += BLOCK_N * stride_vn
    return acc, l_i, old_m

@triton.jit(do_not_specialize=["H", "num_kv_groups"])  # head counts at runtime: one kernel for every Head Split group size
def _attn_fwd(Q, K, K_blkid, V, Q_scale, K_scale, Out,
              stride_qz, stride_qh, stride_qn,
              stride_kz, stride_kh, stride_kn,
              stride_vz, stride_vh, stride_vn,
              stride_oz, stride_oh, stride_on,
              stride_kbidq, stride_kbidk,
              qo_len, kv_len, H, num_kv_groups,
              HEAD_DIM: tl.constexpr,  
              BLOCK_M: tl.constexpr,  
              BLOCK_N: tl.constexpr,
              STAGE: tl.constexpr,
              BF16_BITS: tl.constexpr,
              FP16_DOT: tl.constexpr
              ):
    start_m = tl.program_id(0)
    off_z = tl.program_id(2).to(tl.int64)
    off_h = tl.program_id(1).to(tl.int64)
    q_scale_offset = (off_z * H + off_h) * tl.cdiv(qo_len, BLOCK_M)
    k_scale_offset = (off_z * (H // num_kv_groups) + off_h // num_kv_groups) * tl.cdiv(kv_len, BLOCK_N)  
    k_bid_offset = (off_z * (H // num_kv_groups) + off_h // num_kv_groups) * stride_kbidq
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    Q_ptrs = Q + (off_z * stride_qz + off_h * stride_qh) + offs_m[:, None] * stride_qn + offs_k[None, :]
    Q_scale_ptr = Q_scale + q_scale_offset + start_m
    K_ptrs = K + (off_z * stride_kz + (off_h // num_kv_groups) * stride_kh) + offs_n[None, :] * stride_kn + offs_k[:, None] 
    K_scale_ptr = K_scale + k_scale_offset
    K_bid_ptr = K_blkid + k_bid_offset + start_m * stride_kbidk 
    V_ptrs = V + (off_z * stride_vz + (off_h // num_kv_groups) * stride_vh) + offs_n[:, None] * stride_vn + offs_k[None, :]
    O_block_ptr = Out + (off_z * stride_oz + off_h * stride_oh) + offs_m[:, None] * stride_on + offs_k[None, :]
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    q = tl.load(Q_ptrs, mask=offs_m[:, None] < qo_len, other=0)
    if FP16_DOT:
        q = q.to(tl.float16)
    q_scale = tl.load(Q_scale_ptr)
    acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, q_scale, kv_len, K_ptrs, K_bid_ptr, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                                    start_m,
                                    BLOCK_M, HEAD_DIM, BLOCK_N,
                                    4 - STAGE, offs_m, offs_n, FP16_DOT
                                    )
    if STAGE != 1:
        acc, l_i, _ = _attn_fwd_inner(acc, l_i, m_i, q, q_scale, kv_len, K_ptrs, K_bid_ptr, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                                        start_m,
                                        BLOCK_M, HEAD_DIM, BLOCK_N,
                                        2, offs_m, offs_n, FP16_DOT
                                        )
    acc = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    if BF16_BITS:  # written as the bits of BF16, rounded to nearest even as the conversion instruction (NaN: 0x7FC0)
        bits = acc.to(tl.uint32, bitcast=True)
        out = tl.where(acc != acc, 0x7FC0, (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).to(tl.uint16).to(tl.int16, bitcast=True)
        tl.store(O_block_ptr, out, mask = (offs_m[:, None] < qo_len))
    else:
        tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask = (offs_m[:, None] < qo_len))


def forward(q, k, k_block_id, v, q_scale, k_scale, is_causal=False, tensor_layout="HND", output_dtype=torch.float16, out=None):
    BLOCK_M = 128
    BLOCK_N = 64
    stage = 3 if is_causal else 1
    bits = output_dtype == torch.bfloat16 and not triton_dtype_supported(q.device, output_dtype)  # Turing: the BF16 output written as its bits
    fp16_dot = _no_int8_dot(q.device)
    o = out if out is not None else torch.empty(q.shape, dtype=output_dtype, device=q.device)
    if bits:
        o = o.view(torch.int16)

    if tensor_layout == "HND":
        b, h_qo, qo_len, head_dim = q.shape
        _, h_kv, kv_len, _ = k.shape
        stride_bz_q, stride_h_q, stride_seq_q = q.stride(0), q.stride(1), q.stride(2)
        stride_bz_k, stride_h_k, stride_seq_k = k.stride(0), k.stride(1), k.stride(2)
        stride_bz_v, stride_h_v, stride_seq_v = v.stride(0), v.stride(1), v.stride(2)
        stride_bz_o, stride_h_o, stride_seq_o = o.stride(0), o.stride(1), o.stride(2)
    elif tensor_layout == "NHD":
        b, qo_len, h_qo, head_dim = q.shape
        _, kv_len, h_kv, _ = k.shape
        stride_bz_q, stride_h_q, stride_seq_q = q.stride(0), q.stride(2), q.stride(1)
        stride_bz_k, stride_h_k, stride_seq_k = k.stride(0), k.stride(2), k.stride(1)
        stride_bz_v, stride_h_v, stride_seq_v = v.stride(0), v.stride(2), v.stride(1)
        stride_bz_o, stride_h_o, stride_seq_o = o.stride(0), o.stride(2), o.stride(1)
    else:
        raise ValueError(f"tensor_layout {tensor_layout} not supported")
    
    if is_causal:
        assert qo_len == kv_len, "qo_len and kv_len must be equal for causal attention"

    HEAD_DIM_K = head_dim
    num_kv_groups = h_qo // h_kv

    grid = (triton.cdiv(qo_len, BLOCK_M), h_qo, b   )
    _attn_fwd[grid](
        q, k, k_block_id, v, q_scale, k_scale, o,  
        stride_bz_q, stride_h_q, stride_seq_q, 
        stride_bz_k, stride_h_k, stride_seq_k,  
        stride_bz_v, stride_h_v, stride_seq_v,  
        stride_bz_o, stride_h_o, stride_seq_o,
        k_block_id.stride(1), k_block_id.stride(2),
        qo_len, kv_len,
        h_qo, num_kv_groups,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=HEAD_DIM_K,  
        STAGE=stage, BF16_BITS=bits, FP16_DOT=fp16_dot,
        num_warps=4 if head_dim == 64 else 8,
        num_stages=4)
    return o.view(torch.bfloat16) if bits else o


# ---------------------------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt): this section, to the end of the file.
# Block-list attention (WanGP): each query tile of BLOCK_M rows attends its own list of key tiles of BLOCK_N rows, each tile with
# its count of valid keys (a prefix of the tile): block-sparse attention over a token layout whose blocks are padded to whole tiles.
# QUANT: Q / K in INT8 with a scale per row and head (quantize_rows, the softmax scale folded into Q's), V in FP16; else Q / K / V
# in BF16. Exact block sparsity: keys outside the lists or past a tile's count take no part in the softmax. FP32 accumulation.
# ---------------------------------------------------------------------------------------------------------------------------


from triton.language.extra import libdevice  # noqa: E402 (here: the Sparge kernels above keep their lines, their cache keys)

# compiled once per head dim and variant: every count, list length, tile base and scale stride (the rows of a call) is a runtime value, and
# the index pointers (slices of a layout) are not specialized on their alignment
_LIST_INTS = ["n_q", "max_list", "H", "num_kv_groups", "sm_scale", "stride_qsh", "stride_ksh", "stride_gn", "first", "step"]


@triton.jit(do_not_specialize=_LIST_INTS, do_not_specialize_on_alignment=_LIST_INTS + ["Lists", "Counts", "Starts"])
def _attn_lists_fwd(Q, K, V, Q_scale, K_scale, Lists, Counts, Lens, Out, Starts, Gate, Counter,
                    stride_qn, stride_qh, stride_kn, stride_kh, stride_vn, stride_vh, stride_on, stride_oh,
                    stride_qsh, stride_ksh, stride_gn, n_q, max_list, H, num_kv_groups, sm_scale, first, step,
                    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, QUANT: tl.constexpr,
                    BF16_BITS: tl.constexpr, FP16_DOT: tl.constexpr, COMPACT: tl.constexpr, GATED: tl.constexpr, COUNTED: tl.constexpr):
    tile = tl.program_id(0)
    off_h = tl.program_id(1).to(tl.int64)
    off_kv = off_h // num_kv_groups
    base = first + tl.load(Counter) * step if COUNTED else first  # the layout's first tile of this call (a CUDA graph loop's turn)
    row = (base + tile).to(tl.int64)
    offs_m = tile.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + off_h * stride_qh + offs_m[:, None] * stride_qn + offs_k[None, :], mask=offs_m[:, None] < n_q, other=0)
    if QUANT:
        q_scale = tl.load(Q_scale + off_h * stride_qsh + offs_m, mask=offs_m < n_q, other=0)
        if FP16_DOT:
            q = q.to(tl.float16)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    count = tl.load(Counts + row)
    for i in range(0, count):
        k_tile = tl.load(Lists + row * max_list + i).to(tl.int64)
        valid = tl.load(Lens + k_tile)
        rows = k_tile * BLOCK_N + offs_n
        keep = offs_n < valid
        k = tl.load(K + off_kv * stride_kh + rows[None, :] * stride_kn + offs_k[:, None], mask=keep[None, :], other=0)
        if QUANT:
            k_scale = tl.load(K_scale + off_kv * stride_ksh + rows, mask=keep, other=0)
            if FP16_DOT:  # the INT8 values on FP16 tensor cores: exact (products below 2^14, sums of HEAD_DIM of them below 2^24 in FP32)
                qk = tl.dot(q, k.to(tl.float16), out_dtype=tl.float32) * q_scale[:, None] * k_scale[None, :]
            else:
                qk = tl.dot(q, k).to(tl.float32) * q_scale[:, None] * k_scale[None, :]
        else:
            qk = tl.dot(q, k, out_dtype=tl.float32) * sm_scale
        qk = tl.where(keep[None, :], qk, -float("inf"))
        new_m = tl.maximum(m_i, tl.max(qk, 1))
        safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        p = tl.math.exp2(qk - safe_m[:, None])
        alpha = tl.math.exp2(m_i - safe_m)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + off_kv * stride_vh + rows[:, None] * stride_vn + offs_k[None, :], mask=keep[:, None], other=0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v.to(tl.float16), out_dtype=tl.float32)  # P (in [0, 1]) and V in FP16: 3 more bits than BF16
        m_i = new_m
    acc = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
    if COMPACT:  # the tile's real rows (a prefix of its BLOCK_M rows: Starts[row + 1] - Starts[row]) to their compact rows
        start = tl.load(Starts + row)
        local = tl.arange(0, BLOCK_M)
        out_rows = (start - tl.load(Starts + base)).to(tl.int64) + local
        stored = local < tl.load(Starts + row + 1) - start
        if GATED:  # times sigmoid(gate) of the row's head (IEEE division and expf, as torch.sigmoid), rounded once with the output
            gate = tl.load(Gate + out_rows * stride_gn + off_h, mask=stored, other=0).to(tl.float32)
            acc = acc * tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))[:, None]
    else:
        out_rows = offs_m
        stored = offs_m < n_q
    out_ptrs = Out + off_h * stride_oh + out_rows[:, None] * stride_on + offs_k[None, :]
    if BF16_BITS:  # written as the bits of BF16, rounded to nearest even as the conversion instruction (NaN: 0x7FC0)
        bits = acc.to(tl.uint32, bitcast=True)
        out = tl.where(acc != acc, 0x7FC0, (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).to(tl.uint16).to(tl.int16, bitcast=True)
        tl.store(out_ptrs, out, mask=stored[:, None])
    else:
        tl.store(out_ptrs, acc.to(Out.type.element_ty), mask=stored[:, None])


LIST_BLOCK_M, LIST_BLOCK_N = 128, 64
from shared.kernels.triton_tuner import LaunchTuner  # noqa: E402

# launch configurations tuned once per kernel variant and GPU (num_warps, num_stages / rows per program, num_warps), on scratch outputs over
# a bounded number of rows of a real call; the first is the static default (calls during a capture, calls too small to time)
_TUNER = LaunchTuner("wangp_list_attention", 2, "List Attention")
_LIST_CONFIGS = ((8, 3), (8, 2), (8, 4))  # 4 warps never won (RTX 5090, 720p and 1080p refiner calls); (8, 2) the low shared-memory choice
_QUANT_CONFIGS = ((16, 4), (32, 8), (32, 4))
_TUNE_TILES = 64  # query tiles of a list attention timed per candidate


def list_attention(out, q, k, v, lists, counts, lens, q_scale=None, k_scale=None, starts=None, gate=None, first=0, counter=None, step=0):
    """Block-list attention, NHD without batch: q [Nq, Hq, D] (INT8 with q_scale [Hq, Nq], else BF16), k / v [Nk, Hkv, D] (INT8 K with
    k_scale [Hkv, Nk] and FP16 V, else BF16), Nq a multiple of 128 and Nk of 64. Query tile t (rows 128 t ..) is the layout's tile
    b + t, b = first (+ counter[0] * step: a CUDA graph loop's turn): it attends the key tiles lists[b + t, :counts[b + t]] (int32), the
    first lens[tile] keys of each (int32 per key tile). out [Nq, Hq, D] BF16 / FP16; with starts (int32, the layout's first real row of each
    tile, its tiles' real rows a prefix of their 128), the real rows only, compact: out [starts[b + tiles] - starts[b], Hq, D], times
    sigmoid(gate) (gate [rows, Hq], the compact rows) when given, rounded once."""
    n_q, heads, dim = q.shape
    quant = q.dtype == torch.int8
    bits = out.dtype == torch.bfloat16 and not triton_dtype_supported(q.device, out.dtype)

    def launch(rows, target, config):
        o = target.view(torch.int16) if bits else target
        _attn_lists_fwd[(triton.cdiv(rows, LIST_BLOCK_M), heads)](
            q, k, v, q_scale if quant else q, k_scale if quant else k, lists, counts, lens, o, counts if starts is None else starts,
            q if gate is None else gate, counts if counter is None else counter,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1), o.stride(0), o.stride(1),
            q_scale.stride(0) if quant else 0, k_scale.stride(0) if quant else 0, 0 if gate is None else gate.stride(0), rows,
            lists.shape[1], heads, heads // k.shape[1], dim ** -0.5 * 1.44269504, first, step,
            HEAD_DIM=dim, BLOCK_M=LIST_BLOCK_M, BLOCK_N=LIST_BLOCK_N, QUANT=quant, BF16_BITS=bits,
            FP16_DOT=quant and _no_int8_dot(q.device), COMPACT=starts is not None, GATED=gate is not None, COUNTED=counter is not None,
            num_warps=config[0], num_stages=config[1])

    def scratch():  # the call's first query tiles into a scratch output (as many rows as those tiles: the compact output's bound)
        rows = min(n_q, _TUNE_TILES * LIST_BLOCK_M)
        target = torch.empty((rows, heads, dim), dtype=out.dtype, device=out.device)
        return lambda config: launch(rows, target, config)
    variant = f"{'i8' if quant else str(q.dtype)}|{out.dtype}|d{dim}"  # the epilogue's flags (compact, gated, counter) share the tuning: same resources
    config = _TUNER.config("list_attention", variant, q.device, _LIST_CONFIGS, scratch, n_q >= _TUNE_TILES * LIST_BLOCK_M // 2)
    launch(n_q, out, config)
    torch.autograd.graph.increment_version(out)
    return out


_QUANT_INTS = ["n", "heads", "scale", "stride_sh", "first", "step"]


@triton.jit(do_not_specialize=_QUANT_INTS, do_not_specialize_on_alignment=_QUANT_INTS + ["Dst"])
def _quantize_rows(X, Out, Scale, Dst, Counter, n, heads, stride_xn, stride_xh, stride_on, stride_oh, stride_sh, scale, first, step,
                   HEAD_DIM: tl.constexpr, ROWS: tl.constexpr, CENTRE: tl.constexpr, Mean, INDEXED: tl.constexpr, COUNTED: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HEAD_DIM)
    x = tl.load(X + head * stride_xh + rows[:, None] * stride_xn + cols[None, :], mask=rows[:, None] < n, other=0).to(tl.float32)
    if CENTRE:
        x = x - tl.load(Mean + head * HEAD_DIM + cols)[None, :]
    x = x * scale
    peak = tl.max(tl.abs(x), 1)
    row_scale = tl.where(peak > 0, peak / 127.0, 1.0)
    x = x / row_scale[:, None]
    x = (x + 0.5 * tl.where(x >= 0, 1.0, -1.0)).to(tl.int8)
    if INDEXED:  # row r to row Dst[base + r] of Out and Scale (base = first (+ counter * step))
        base = first + tl.load(Counter) * step if COUNTED else first
        target = tl.load(Dst + base + rows, mask=rows < n, other=0).to(tl.int64)
    else:
        target = rows
    tl.store(Out + head * stride_oh + target[:, None] * stride_on + cols[None, :], x, mask=rows[:, None] < n)
    tl.store(Scale + head * stride_sh + target, row_scale, mask=rows < n)


def quantize_rows(x, scale=1.0, mean=None, out=None, scales=None, dst=None, first=0, counter=None, step=0):
    """x [N, H, D] -> (INT8 [N, H, D], FP32 scales [H, N]): one scale per row and head, of (x - mean) * scale (mean [H, D] FP32 or None).
    With dst (int64 / int32), row r goes to row dst[base + r] of out [M, H, D] and scales [H, M] (base = first (+ counter[0] * step))."""
    n, heads, dim = x.shape
    if out is None:
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        scales = torch.empty((heads, n), dtype=torch.float32, device=x.device)

    def launch(count, target, target_scales, config):
        rows, warps = config
        _quantize_rows[(triton.cdiv(count, rows), heads)](x, target, target_scales, x if dst is None else dst, x if counter is None else counter, count, heads,
                                                          x.stride(0), x.stride(1), target.stride(0), target.stride(1), target_scales.stride(0), scale, first, step,
                                                          HEAD_DIM=dim, ROWS=rows, CENTRE=mean is not None, Mean=x if mean is None else mean,
                                                          INDEXED=dst is not None, COUNTED=counter is not None, num_warps=warps)

    def scratch():  # the call's first rows into scratch copies of the outputs (the destinations they index)
        count = min(n, 8192)
        target, target_scales = torch.empty_like(out), torch.empty_like(scales)
        return lambda config: launch(count, target, target_scales, config)
    variant = f"{x.dtype}|d{dim}"  # centring, destination rows and counter share the tuning: same resources
    launch(n, out, scales, _TUNER.config("quantize_rows", variant, x.device, _QUANT_CONFIGS, scratch, n >= 4096))
    if dst is not None:
        torch.autograd.graph.increment_version(out)
        torch.autograd.graph.increment_version(scales)
    return out, scales


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
