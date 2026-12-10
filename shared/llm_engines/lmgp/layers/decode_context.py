# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The values of one sequence's decoding pass reach the buffers its CUDA graphs read in one launch of a kernel, from mapped RAM that the host writes without a driver call, rather than in one copy each."""
import triton
import triton.language as tl


@triton.jit
def _decode_context(source, input_ids, positions, slot_mapping, context_lens, overlay_mapping, overlay_base, ring_start):
    tl.store(input_ids, tl.load(source))
    tl.store(positions, tl.load(source + 1))
    tl.store(slot_mapping, tl.load(source + 2).to(tl.int32))
    tl.store(context_lens, tl.load(source + 3).to(tl.int32))
    tl.store(overlay_mapping, tl.load(source + 4).to(tl.int32))
    tl.store(overlay_base, tl.load(source + 5).to(tl.int32))
    tl.store(ring_start, tl.load(source + 6).to(tl.int32))


def load_decode_context(source, input_ids, positions, slot_mapping, context_lens, overlay_mapping, overlay_base, ring_start):
    """source: int64 [7] of mapped RAM, a CUDA view. Each value goes to the first row of its buffer."""
    assert source.is_cuda and input_ids.is_cuda and positions.is_cuda and slot_mapping.is_cuda and context_lens.is_cuda and overlay_mapping.is_cuda and overlay_base.is_cuda and ring_start.is_cuda
    _decode_context[(1,)](source, input_ids, positions, slot_mapping, context_lens, overlay_mapping, overlay_base, ring_start, num_warps=1)


@triton.jit
def _verify_context(source, drafts, input_ids, positions, slot_mapping, cu_seqlens_k, overlay_mapping, overlay_base, ring_start, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.arange(0, BLOCK)
    valid = rows < ROWS
    drafted = valid & (rows > 0)
    on_device = tl.load(source + 6) != 0
    ids = tl.where(on_device, tl.load(drafts + rows - 1, mask=drafted, other=0), tl.load(source + 15 + rows, mask=drafted, other=0))
    tl.store(input_ids + rows, tl.where(rows == 0, tl.load(source), ids), mask=valid)
    tl.store(positions + rows, tl.load(source + 1) + rows, mask=valid)
    tl.store(slot_mapping + rows, (tl.load(source + 2) + rows).to(tl.int32), mask=valid)
    tl.store(cu_seqlens_k + 1, tl.load(source + 3).to(tl.int32))
    if tl.load(source + 7) != 0:
        tl.store(overlay_mapping + rows, tl.load(source + 32 + rows, mask=valid, other=0).to(tl.int32), mask=valid)
        tl.store(overlay_base, tl.load(source + 4).to(tl.int32))
        tl.store(ring_start, tl.load(source + 5).to(tl.int32))


def load_verify_context(source, drafts, input_ids, positions, slot_mapping, cu_seqlens_k, overlay_mapping, overlay_base, ring_start):
    """The context of a verification window of one sequence, from mapped RAM (int64 words, a CUDA view) in one launch: source[0] the last token, [1] the first position,
    [2] the first KV slot, [3] the KV length after the window, [6] whether the drafts come from drafts (a device buffer) or from source[16:], [7] whether the overlay rows
    source[32:], base source[4] and ring start source[5] are written (else those buffers keep their values). The window's rows are the size of input_ids."""
    rows = input_ids.numel()
    _verify_context[(1,)](source, drafts, input_ids, positions, slot_mapping, cu_seqlens_k, overlay_mapping, overlay_base, ring_start, rows, triton.next_power_of_2(rows), num_warps=1)


# Register after definitions to preserve Triton's line-number-sensitive cache keys.
from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
