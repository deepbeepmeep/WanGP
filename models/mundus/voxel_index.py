# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Exact 3x3x3 neighbour indices for sorted MoGe depth columns after pooling."""
import torch
import triton
import triton.language as tl

from shared.kernels.triton_compilation_log import install_triton_compilation_logger
from shared.kernels.triton_tuner import LaunchTuner

install_triton_compilation_logger()
_TUNER = LaunchTuner("wangp_moge_depth_columns", 1, "Depth Columns")
_RUNTIME = ["HEIGHT", "WIDTH", "COUNT", "STEPS"]


@triton.jit(do_not_specialize=_RUNTIME, do_not_specialize_on_alignment=_RUNTIME)
def _column_neighbors(COORDS, STARTS, OUT, HEIGHT, WIDTH, COUNT, STEPS, BLOCK: tl.constexpr):
    # Nine searches for 27 taps. Each search only visits the depth bins of one pixel.
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = group // 9
    tap = group % 9
    valid = row < COUNT
    y = tl.load(COORDS + row * 3, valid, 0) + tap // 3 - 1
    x = tl.load(COORDS + row * 3 + 1, valid, 0) + tap % 3 - 1
    z = tl.load(COORDS + row * 3 + 2, valid, 0)
    inside = valid & (y >= 0) & (y < HEIGHT) & (x >= 0) & (x < WIDTH)
    column = y * WIDTH + x
    lo = tl.load(STARTS + column, inside, 0)
    end = tl.load(STARTS + column + 1, inside, 0)
    hi = end
    for _ in range(STEPS):
        mid = (lo + hi) // 2
        value = tl.load(COORDS + mid * 3 + 2, mid < end, 0)
        advance = (lo < hi) & (value < z - 1)
        lo = tl.where(advance, mid + 1, lo)
        hi = tl.where(advance, hi, mid)
    for k in tl.static_range(3):
        value = tl.load(COORDS + lo * 3 + 2, lo < end, 0)
        match = (lo < end) & (value == z - 1 + k)
        tl.store(OUT + group * 3 + k, tl.where(match, lo, -1), valid)
        lo += match.to(tl.int32)


def neighbors(coords, height, width, level):
    # torch.unique on the packed cell key in pool() guarantees row, column, depth order.
    columns = coords[:, 0] * width + coords[:, 1]
    starts = torch.searchsorted(columns, torch.arange(height * width + 1, device=coords.device, dtype=torch.int32), out_int32=True)
    count = len(coords)
    out = coords.new_empty((count, 27))
    # A pixel represents at most 4**level original sites.
    steps = 2 * level + 1

    def launch(target, rows, config):
        block, warps = config
        _column_neighbors[(triton.cdiv(rows * 9, block),)](coords, starts, target, height, width, rows, steps, block, num_warps=warps)

    def scratch():
        copy = torch.empty_like(out[:32768])
        return lambda config: launch(copy, len(copy), config)

    config = _TUNER.config("column_neighbors", "i32", coords.device, ((256, 4), (128, 4), (512, 8)), scratch, count >= 32768)
    launch(out, count, config)
    return out
