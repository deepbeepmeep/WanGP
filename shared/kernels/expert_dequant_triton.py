# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# The NVFP4 decoding follows the dequantisation of the comfyui-magi2-native fork (Apache License 2.0).
"""Routed expert weights dequantized to BF16 for shared.kernels.expert_dense_triton, read through a bank's pointer table (int64
[experts, tensors]: the addresses of each expert's tensors, a GPU copy or a batch streamed through MMGP's ring), for the expert formats
of the quantization helpers:
- NVFP4 by input rows (MAGI-2's device layout, shared.qtypes.nvfp4 Nvfp4ColumnExperts): codes [K, N / 2] (element 2j of a row in the
  high nibble), E4M3 block scales [K / 16, N], a float32 scale per matrix; each weight its E2M1 value times its block scale times the
  scale, the product rounded once to BF16 (the checkpoint's own dequantization);
- INT8 rows (shared.qtypes.int8_convrot Int8RowsExperts): rows times their float32 scale, the ConvRot rotation of groups of input columns
  undone in float32, rounded once to BF16.
Outputs: gate and up [experts, hidden, intermediate], down [experts, intermediate, hidden], as the dense pass reads them."""
import torch
import triton
import triton.language as tl

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
TILE = 1024


def _e4m3_values(device):
    code = torch.arange(127, device=device)
    e, m = code >> 3, (code & 7).float()
    return torch.where(e == 0, m / 8.0 * 2.0**-6, (1.0 + m / 8.0) * torch.exp2(e.float() - 7.0))


def nvfp4_columns_reference(codes, bscale, scale):
    """PyTorch path of the NVFP4 columns layout: codes [E, K, N/2] uint8, block scales [E, K/16, N] E4M3 bytes, scale [E] or [E, 1] fp32
    -> float32 [E, K, N] (the product before its rounding)."""
    E, K, half = codes.shape
    values = torch.tensor(_E2M1, dtype=torch.float32, device=codes.device)[torch.stack((codes >> 4, codes & 15), -1).flatten(-2).long()]
    total = _e4m3_values(codes.device)[bscale.long()] * scale.reshape(E, 1, 1)
    return (values.view(E, K // 16, 16, 2 * half) * total.unsqueeze(2)).view(E, K, 2 * half)


@triton.jit
def _e2m1_decode(c):
    e = (c >> 1) & 3
    m = (c & 1).to(tl.float32)
    v = tl.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * (1 << e).to(tl.float32) * 0.5)
    return tl.where((c & 8) != 0, -v, v)


@triton.jit(do_not_specialize=("STRIDE",))
def _nvfp4_columns_kernel(PTR, Experts, Out, STRIDE, MATRIX: tl.constexpr, HALF_N: tl.constexpr, K: tl.constexpr):
    # pointer table columns: codes of the 3 matrices, then their block scales, then their scales
    row = PTR + tl.load(Experts + tl.program_id(0)).to(tl.int64) * STRIDE
    q_ptr = tl.load(row + MATRIX).to(tl.pointer_type(tl.uint8))
    bs_ptr = tl.load(row + 3 + MATRIX).to(tl.pointer_type(tl.float8e4nv))
    scale = tl.load(tl.load(row + 6 + MATRIX).to(tl.pointer_type(tl.float32)))
    offs = tl.program_id(1).to(tl.int64) * 1024 + tl.arange(0, 1024)
    mask = offs < K * HALF_N
    b = tl.load(q_ptr + offs, mask=mask, other=0).to(tl.int32)
    j = offs % HALF_N
    bs_offs = (offs // HALF_N // 16) * (2 * HALF_N) + 2 * j
    s_hi = tl.load(bs_ptr + bs_offs, mask=mask, other=0.0).to(tl.float32)
    s_lo = tl.load(bs_ptr + bs_offs + 1, mask=mask, other=0.0).to(tl.float32)
    out = Out + tl.program_id(0).to(tl.int64) * (K * 2 * HALF_N)
    tl.store(out + 2 * offs, (_e2m1_decode(b >> 4) * (s_hi * scale)).to(tl.bfloat16), mask=mask)
    tl.store(out + 2 * offs + 1, (_e2m1_decode(b & 15) * (s_lo * scale)).to(tl.bfloat16), mask=mask)


def nvfp4_columns(pointers, experts, hidden, intermediate):
    """(gate, up, down) BF16 of the experts (int64 [n] on the device) of an NVFP4 columns bank."""
    n, device = experts.numel(), pointers.device
    outputs = []
    for matrix, (k, cols) in enumerate(((hidden, intermediate), (hidden, intermediate), (intermediate, hidden))):
        out = torch.empty((n, k, cols), dtype=torch.bfloat16, device=device)
        _nvfp4_columns_kernel[(n, triton.cdiv(k * cols // 2, TILE))](pointers, experts, out, pointers.shape[1], MATRIX=matrix, HALF_N=cols // 2, K=k)
        outputs.append(out)
    return outputs


@triton.jit
def _nvfp4_tiled_kernel(PTR, Experts, Out, STRIDE: tl.constexpr, FIELD: tl.constexpr, FIRST: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # One [32, 64] tile of the [output, input] matrix. Read one 128x4 scale tile in cuBLAS order,
    # writing the transposed BF16 weights directly in the dense expert kernel's layout.
    e = tl.program_id(0)
    ptr = PTR + tl.load(Experts + e).to(tl.int64) * STRIDE + FIELD
    codes = tl.load(ptr).to(tl.pointer_type(tl.uint8))
    blocks = tl.load(ptr + 1).to(tl.pointer_type(tl.float8e4nv))
    factor = tl.load(tl.load(ptr + 2).to(tl.pointer_type(tl.float32)))
    tile = tl.program_id(1)
    n = tile // (K // 64) * 32 + tl.arange(0, 32)
    k = tile % (K // 64) * 64 + tl.arange(0, 64)
    row = n + FIRST
    data = tl.load(codes + row[:, None] * (K // 2) + k[None, :] // 2).to(tl.int32)
    code = tl.where(k[None, :] % 2 == 0, data >> 4, data & 15)
    block_row = (row // 128) * (K // 64) * 512 + (row % 32) * 16 + (row % 128 // 32) * 4
    scale = tl.load(blocks + block_row[:, None] + (k[None, :] // 64) * 512 + k[None, :] % 64 // 16)
    weights = _e2m1_decode(code) * (scale.to(tl.float32) * factor)
    tl.store(Out + e * (N * K) + k[:, None] * N + n[None, :], tl.trans(weights).to(tl.bfloat16))


def nvfp4_tiled(pointers, experts, hidden, intermediate):
    """Read the selected experts only. Pointer fields per matrix are codes, tiled scales and global scale."""
    count = experts.numel()
    outputs = []
    for field, first, n, k in ((0, 0, intermediate, hidden), (0, intermediate, intermediate, hidden), (3, 0, hidden, intermediate)):
        out = torch.empty((count, k, n), dtype=torch.bfloat16, device=pointers.device)
        _nvfp4_tiled_kernel[(count, n // 32 * (k // 64))](pointers, experts, out, pointers.shape[1], field, first, n, k)
        outputs.append(out)
    return outputs


@triton.jit(do_not_specialize=("STRIDE",))
def _int8_rows_kernel(PTR, Experts, Out, STRIDE, MATRIX: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    # pointer table columns: w13, w2, their row scales
    row = PTR + tl.load(Experts + tl.program_id(0)).to(tl.int64) * STRIDE
    w_ptr = tl.load(row + MATRIX).to(tl.pointer_type(tl.int8))
    s_ptr = tl.load(row + 2 + MATRIX).to(tl.pointer_type(tl.float32))
    offs = tl.program_id(1).to(tl.int64) * 1024 + tl.arange(0, 1024)
    mask = offs < ROWS * COLS
    value = tl.load(w_ptr + offs, mask=mask, other=0).to(tl.float32) * tl.load(s_ptr + offs // COLS, mask=mask, other=0.0)
    tl.store(Out + tl.program_id(0).to(tl.int64) * (ROWS * COLS) + offs, value, mask=mask)


def int8_rows(pointers, experts, hidden, intermediate, rotation):
    """(gate, up, down) BF16 of the experts of an INT8 rows bank (w13: the gate rows, then the up rows)."""
    n, device = experts.numel(), pointers.device
    outputs = []
    for matrix, (rows, cols) in enumerate(((2 * intermediate, hidden), (hidden, intermediate))):
        weight = torch.empty((n, rows, cols), dtype=torch.float32, device=device)
        _int8_rows_kernel[(n, triton.cdiv(rows * cols, TILE))](pointers, experts, weight, pointers.shape[1], MATRIX=matrix, ROWS=rows, COLS=cols)
        if rotation:  # quantized as W @ H.T by groups of input columns: W = W' @ H (H symmetric and orthogonal)
            from shared.qtypes.int8_convrot import _regular_hadamard
            weight = torch.matmul(weight.view(n, rows, cols // rotation, rotation), _regular_hadamard(rotation, device, torch.float32)).view(n, rows, cols)
        if matrix == 0:
            outputs += [weight[:, :intermediate].transpose(1, 2).to(torch.bfloat16).contiguous(), weight[:, intermediate:].transpose(1, 2).to(torch.bfloat16).contiguous()]
        else:
            outputs.append(weight.transpose(1, 2).to(torch.bfloat16).contiguous())
        del weight
    return outputs


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
