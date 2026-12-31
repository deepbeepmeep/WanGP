# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Three coordinates per token sharing one frequency basis, in any token order."""
import triton
import triton.language as tl


@triton.jit
def angle_offsets(IDS, seq, pair, valid, PAIRS: tl.constexpr):
    # Each coordinate names the first cos/sin pair of one axis in the dictionary.
    # A head can have an unrotated tail. Never read a fourth coordinate.
    width: tl.constexpr = PAIRS // 3
    axis = pair // width
    base = tl.load(IDS + seq[:, None] * 3 + axis[None, :], valid, 0)
    return (base + (pair % width)[None, :]) * 2


def unpack(rope):
    """Return a normal 5D table for stride handling, optional token offsets and the total rotated pair count."""
    if isinstance(rope, tuple):
        table, offsets = rope
        return table[None, :, None], offsets, 3 * table.shape[1]
    return rope, None, 0 if rope is None else rope.shape[3]
