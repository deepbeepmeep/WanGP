# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Rows of GGUF weights read in place by Triton kernels: the value of any column of a row is decoded from its block where a kernel needs it, so that kernels written for
dense weights read quantized ones with no dequantized copy (the checkpoint stays as it is mapped). F32, F16 and BF16 rows are read as they are; Q8_0, Q4_K, Q5_K and Q6_K
through their integer codes and the scale and offset of their sub-block, value = scale * code - offset in float32, the order of ggml's dequantization. The block layouts are
ggml's (MIT License)."""
import torch
import triton
import triton.language as tl

F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, BF16 = 0, 1, 8, 12, 13, 14, 30  # ggml types (literal in the kernels)
TYPES = (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K)
QUANTIZED = (Q8_0, Q4_K, Q5_K, Q6_K)
BLOCKS = {Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176), Q6_K: (256, 210)}  # values and bytes per block
UNITS = {Q8_0: 32, Q4_K: 32, Q5_K: 32, Q6_K: 16}  # columns of one scale


@triton.jit
def _half(pointer):
    return tl.load(pointer.to(tl.pointer_type(tl.float16))).to(tl.float32)


@triton.jit
def codes(row, column, TYPE: tl.constexpr):
    """int32 codes of the columns of rows (uint8 pointers to their first block, broadcast against column): -128..127 for Q8_0, 0..15 for Q4_K, 0..31 for Q5_K, -32..31 for Q6_K."""
    if TYPE == 8:
        return tl.load((row + (column // 32) * 34 + 2 + column % 32).to(tl.pointer_type(tl.int8))).to(tl.int32)
    elif TYPE == 14:  # 128 low nibbles, 64 bytes of 2 high bits, 16 int8 scales, the scale: a block is two halves of 128 columns, a byte serves columns 32 or 64 apart
        block = row + (column // 256) * 210
        within = column % 256
        half, quarter, lane = within // 128, (within % 128) // 32, within % 32
        low = (tl.load(block + half * 64 + (quarter % 2) * 32 + lane).to(tl.int32) >> ((quarter // 2) * 4)) & 15
        high = (tl.load(block + 128 + half * 32 + lane).to(tl.int32) >> (quarter * 2)) & 3
        return (low | (high << 4)) - 32
    else:  # Q4_K, Q5_K: 2 scale, 2 min scale, 12 bytes of 6-bit scales and mins, (Q5_K: 32 bytes of fifth bits), 128 bytes of nibbles: sub-blocks 2j and 2j + 1 share 32 bytes
        block = row + (column // 256) * (144 if TYPE == 12 else 176)
        within = column % 256
        sub, lane = within // 32, within % 32
        value = (tl.load(block + (16 if TYPE == 12 else 48) + (sub // 2) * 32 + lane).to(tl.int32) >> ((sub % 2) * 4)) & 15
        if TYPE == 13:
            value = value | (((tl.load(block + 16 + lane).to(tl.int32) >> sub) & 1) << 4)
        return value


@triton.jit
def scales(row, column, TYPE: tl.constexpr):
    """(scale, offset) float32 of the sub-block holding column: a value is scale * code - offset."""
    if TYPE == 8:
        block = row + (column // 32) * 34
        scale = _half(block)
        return scale, scale * 0.0
    elif TYPE == 14:
        block = row + (column // 256) * 210
        within = column % 256
        index = (within // 128) * 8 + (within % 32) // 16 + ((within % 128) // 32) * 2
        scale = _half(block + 208) * tl.load((block + 192 + index).to(tl.pointer_type(tl.int8))).to(tl.float32)
        return scale, scale * 0.0
    else:  # the 6-bit scale and min of sub-block j: bytes j and j + 4 for j < 4, else the low and high nibbles of byte j + 4 and the top bits of bytes j - 4 and j
        block = row + (column // 256) * (144 if TYPE == 12 else 176)
        sub = (column % 256) // 32
        first = sub < 4
        own = tl.load(block + 4 + sub).to(tl.int32)
        later = tl.load(block + 8 + sub).to(tl.int32)  # sub + 4, at most byte 11
        before = tl.load(block + 4 + tl.where(first, sub, sub - 4)).to(tl.int32)
        scale = tl.where(first, own & 63, (later & 15) | ((before >> 6) << 4))
        minimum = tl.where(first, later & 63, (later >> 4) | ((own >> 6) << 4))
        return _half(block) * scale.to(tl.float32), _half(block + 2) * minimum.to(tl.float32)


@triton.jit
def values(row, column, TYPE: tl.constexpr):
    """float32 values of the columns of rows (uint8 pointers to the start of each row, broadcast against column), as ggml's dequantization computes them."""
    if TYPE == 0:
        return tl.load(row.to(tl.pointer_type(tl.float32)) + column)
    elif TYPE == 1:
        return tl.load(row.to(tl.pointer_type(tl.float16)) + column).to(tl.float32)
    elif TYPE == 30:
        return tl.load(row.to(tl.pointer_type(tl.bfloat16)) + column).to(tl.float32)
    else:
        scale, offset = scales(row, column, TYPE)
        return scale * codes(row, column, TYPE).to(tl.float32) - offset


_DENSE = {torch.float32: F32, torch.float16: F16, torch.bfloat16: BF16}


def ggml_type(weight):
    """The ggml type of a weight (a GGUF tensor's blocks, or a dense float tensor)."""
    from shared.qtypes.gguf import GGUFWeightTensor
    return int(weight._tensor_type) if isinstance(weight, GGUFWeightTensor) else _DENSE.get(weight.dtype)


def supported(weight):
    """Whether the kernels read this weight's rows in place: a CUDA tensor of a type above."""
    return weight.is_cuda and ggml_type(weight) in TYPES


def row_bytes(type, columns):
    if type in BLOCKS:
        values_per_block, size = BLOCKS[type]
        return columns // values_per_block * size
    return columns * (4 if type == F32 else 2)


def row_source(weight):
    """(uint8 tensor [rows, row bytes] over the weight's own storage, ggml type, row bytes): what the kernels read, without a copy."""
    from shared.qtypes.gguf import GGUFWeightTensor
    type = ggml_type(weight)
    rows, columns = weight.shape
    raw = weight._data if isinstance(weight, GGUFWeightTensor) else weight
    size = row_bytes(type, columns)
    if not raw.is_contiguous() or raw.numel() * raw.element_size() != rows * size:
        raise ValueError(f"GGUF rows read in place need contiguous storage of {rows} rows of {size} bytes")
    return raw.view(torch.uint8).view(rows, size), type, size
