# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The GPU acceptance of a drafted block under greedy decoding, without repetition penalty, in two kernels (dflash_sampling computes it with whole-vocabulary PyTorch
operations: some sixty kernels a block).

The first applies the sampler's rules to each block of a row's scores (dflash_sampling.apply_rules: the same operations, the same rounding to the logits' type) and
keeps the block's best score and its first token; the second takes each row's first best token, then accepts the drafts that are the target's choice and packs the
result as dflash_sampling.accept_block does. Same outputs: the first maximum of a row, as torch.argmax.
"""
import torch
import triton
import triton.language as tl

BLOCK = 4096
MAX_ROWS = 16  # the rows of a verified block at most (its drafts + 1)
_INF = tl.constexpr(float("inf"))


@triton.jit(do_not_specialize=("vocab", "drafts_count"))
def _rules_max(LOGITS, DRAFTS, BIAS, SUPPRESSED, THINKING_STOPS, THINKING, VALUES, IDS, vocab, drafts_count, BLOCK_SIZE: tl.constexpr, MAX_DRAFTS: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    tokens = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inside = tokens < vocab
    scores = tl.load(LOGITS + row * vocab + tokens, mask=inside, other=0.0)
    scores = (scores.to(tl.float32) + tl.load(BIAS + tokens, mask=inside, other=0.0).to(tl.float32)).to(scores.dtype)
    value = tl.where(tl.load(SUPPRESSED + tokens, mask=inside, other=0) != 0, -_INF, scores.to(tl.float32))
    close, remaining, active = tl.load(THINKING), tl.load(THINKING + 1), tl.load(THINKING + 2)
    closed = row < 0
    for index in tl.static_range(MAX_DRAFTS):
        if index < drafts_count:
            closed = closed | ((tl.load(DRAFTS + index) == close) & (index < row))
    in_thinking = (active != 0) & (closed == 0)
    value = tl.where(in_thinking & (tl.load(THINKING_STOPS + tokens, mask=inside, other=0) != 0), -_INF, value)
    value = tl.where(in_thinking & (row >= remaining), tl.where(tokens == close, 0.0, -_INF), value)
    value = tl.where(inside, value, -_INF)
    place = row * tl.num_programs(1) + block
    tl.store(VALUES + place, tl.max(value, 0))
    tl.store(IDS + place, block * BLOCK_SIZE + tl.argmax(value, 0))  # the block's first maximum


@triton.jit(do_not_specialize=("blocks", "drafts_count"))
def _accept(VALUES, IDS, DRAFTS, STOPS, LENGTH, PACKED, blocks, drafts_count, BLOCKS: tl.constexpr, ROWS: tl.constexpr):
    rows, columns = tl.arange(0, ROWS), tl.arange(0, BLOCKS)
    values = tl.load(VALUES + rows[:, None] * blocks + columns[None, :], mask=(rows[:, None] <= drafts_count) & (columns[None, :] < blocks), other=-_INF)
    targets = tl.load(IDS + rows * blocks + tl.argmax(values, 1), mask=rows <= drafts_count, other=0).to(tl.int64)  # of the first block holding the row's maximum
    drafted = rows < drafts_count
    drafts = tl.load(DRAFTS + rows, mask=drafted, other=0).to(tl.int64)
    valid = tl.load(LENGTH).to(tl.int64)
    count64 = rows.to(tl.int64) * 0 + drafts_count
    positions = rows.to(tl.int64)
    accepted = (targets == drafts) & (positions < valid) & drafted
    first = tl.min(tl.where(accepted | (drafted == 0), count64, positions), 0)
    stops = tl.load(STOPS + drafts, mask=drafted, other=0) != 0
    stop_at = tl.min(tl.where(stops & (positions < first) & drafted, positions, count64), 0)
    accepted_count = tl.minimum(first, stop_at + 1)
    replacement = tl.sum(tl.where(positions == first, targets, 0), 0)
    tl.store(PACKED, tl.minimum(first + 1, stop_at + 1))
    tl.store(PACKED + 1, accepted_count)
    tl.store(PACKED + 2, accepted_count + ((first < valid) & (stop_at >= first)).to(tl.int64))
    tl.store(PACKED + 3, accepted_count * 0)  # no ambiguous row: greedy never falls back to the reference sampler
    tl.store(PACKED + 4, valid)
    tl.store(PACKED + 5 + rows, tl.where((positions == first) | (drafted == 0), replacement, drafts), mask=rows <= drafts_count)


def supported(logits, drafts) -> bool:
    return logits.is_cuda and logits.dtype in (torch.float32, torch.bfloat16, torch.float16) and drafts.numel() < MAX_ROWS and drafts.dtype in (torch.int32, torch.int64)


def accept(logits, drafts, bias, suppressed, thinking_stops, thinking, length, stops):
    """dflash_sampling.apply_rules (penalty 1) then accept_block(greedy=True): logits [drafts + 1, vocab], drafts [n], bias [vocab] in the logits' type, suppressed,
    thinking_stops and stops bool [vocab], thinking int64 [3], length int64 []. Returns the packed int64 [5 + n + 1] (count, accepted, visited, fallback, valid
    length, tokens)."""
    rows, vocab = logits.shape
    blocks = triton.cdiv(vocab, BLOCK)
    values = torch.empty((rows, blocks), dtype=torch.float32, device=logits.device)
    ids = torch.empty((rows, blocks), dtype=torch.int32, device=logits.device)
    _rules_max[(rows, blocks)](logits, drafts, bias, suppressed, thinking_stops, thinking, values, ids, vocab, drafts.numel(), BLOCK, MAX_ROWS, num_warps=4)
    packed = torch.empty(5 + rows, dtype=torch.int64, device=logits.device)
    _accept[(1,)](values, ids, drafts, stops, length, packed, blocks, drafts.numel(), triton.next_power_of_2(blocks), MAX_ROWS, num_warps=4)
    return packed


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
