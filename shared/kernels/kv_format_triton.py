# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""KVFormat tile readers, inlined into the consuming kernel. Pointers are at a
row's first head. The head index may itself vary by row (rings). Return FP32
so the consumer can round to its own activation precision before rotation.
"""
import triton
import triton.language as tl
from .bf16_bits import to_float


@triton.jit
def raw(data, scales, minimum, head, valid, D: tl.constexpr, R: tl.constexpr):
    return to_float(tl.load(data + head * D + tl.arange(0, D)[None, :], valid, 0))


@triton.jit
def _scaled(values, scales, minimum, head, valid, D: tl.constexpr, R: tl.constexpr):
    group = head * (D // 32) + tl.arange(0, D // 32)[None, :]
    scale = tl.load(scales + group, valid, 0.).to(tl.float32)
    result = tl.reshape(values, (R, D // 32, 32)).to(tl.float32) * scale[:, :, None]
    if minimum is not None:
        result += tl.load(minimum + group, valid, 0.).to(tl.float32)[:, :, None]
    return tl.reshape(result, (R, D))


@triton.jit
def q8(data, scales, minimum, head, valid, D: tl.constexpr, R: tl.constexpr):
    values = tl.load(data + head * D + tl.arange(0, D)[None, :], valid, 0)
    return _scaled(values, scales, minimum, head, valid, D, R)


@triton.jit
def q4(data, scales, minimum, head, valid, D: tl.constexpr, R: tl.constexpr):
    # Load each byte once. Low and high nibbles give channels c and c+16.
    packed = tl.load(data + head * (D // 2) + tl.arange(0, D // 2)[None, :], valid, 0)
    offset: tl.constexpr = 8 if minimum is None else 0
    pair = tl.join((packed & 15).to(tl.int32) - offset, (packed >> 4).to(tl.int32) - offset)
    values = tl.permute(tl.reshape(pair, (R, D // 32, 16, 2)), 0, 1, 3, 2)
    return _scaled(values, scales, minimum, head, valid, D, R)


@triton.jit
def q6_0(data, scales, minimum, head, valid, D: tl.constexpr, R: tl.constexpr):
    c = tl.arange(0, D)[None, :]
    block = data + (head * (D // 32) + c // 32) * 24
    lo = tl.load(block + c % 16, valid, 0).to(tl.int32)
    hi = tl.load(block + 16 + (c // 16 % 2) * 4 + c % 4, valid, 0).to(tl.int32)
    values = ((lo >> (c // 16 % 2 * 4)) & 15) + (((hi >> (c // 4 % 4 * 2)) & 3) << 4) - 32
    return _scaled(values, scales, minimum, head, valid, D, R)


READERS = {"q8": q8, "q4_0": q4, "q4_1": q4, "q6_0": q6_0}
# Triton 3.2 rejects callable constexpr arguments at launch (even though the
# offline compiler accepts them). Keep one portable launch ABI on all GPUs.
READER_ID = {raw: 0, q4: 4, q6_0: 6, q8: 8}


@triton.jit
def load_tile(reader: tl.constexpr, data, scales, minimum, head, valid, D: tl.constexpr, R: tl.constexpr):
    if reader == 0:
        return raw(data, scales, minimum, head, valid, D, R)
    elif reader == 4:
        return q4(data, scales, minimum, head, valid, D, R)
    elif reader == 6:
        return q6_0(data, scales, minimum, head, valid, D, R)
    else:
        tl.static_assert(reader == 8)
        return q8(data, scales, minimum, head, valid, D, R)


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
