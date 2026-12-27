# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The sampled acceptance of a drafted block on the LM decoding parts (shared.kernels.lm_parts: the reference engine's speculative sampling, two kernels), for a
drafter whose own pass drew the drafts and kept the distributions they were drawn from (block_draft_parts with a sampling configuration).

WanGP's logit rules (dflash_sampling.apply_rules: repetition penalty over the history and the drafts before a row, bias, suppressed tokens, the thinking rules) are
applied first, in place on the float32 verification rows, by one kernel; the parts' kernels then truncate each row (top-k of at most 20, min-p, top-p, temperature),
accept draft i when u q_i(draft) < p_i(draft), and draw the token that follows the accepted prefix from the residual of the refused row (or from the row after the
last). Every emitted token is distributed as its row's target distribution, whatever the drafter proposed: a draft the rules forbid has p = 0 and is refused.
The draws are counter-based: keyed by the configuration's seed and the token's position.

The result is the runner's packed block (speculative_sampling.sample_verified_block): count, accepted, visited, fallback, valid length, tokens.

Any model takes this acceptance where the library runs (kernels_supported: no layer kernel is needed, only its verification logits, of any float type and of any
vocabulary the kernels read): the drafts' distributions then come as the dense rows its drafter gives (q [drafts, vocabulary], at most 20 tokens of a row above 0), which
one launch packs into the acceptance's records; a row with more asks for the reference sampler (the block's fallback word)."""
import random

import torch
import triton
import triton.language as tl

from shared.kernels import lm_parts

BLOCK = 1024
MAX_DRAFTS = 15  # the parts' acceptance takes up to 15 drafts (16 rows)
SUPPORT, RECORD = 20, 176  # a draft distribution of the parts (kernels/head/head.h DraftDistribution): int32 count, 20 int32 ids, 20 float32 probabilities, 16-byte aligned
_INF = tl.constexpr(float("inf"))


@triton.jit(do_not_specialize=("vocab", "drafts_count", "penalty", "inv_penalty"))
def _rules_rows(LOGITS, SCORES, DRAFTS, HISTORY, EXEMPT, BIAS, SUPPRESSED, THINKING_STOPS, THINKING, vocab, drafts_count, penalty, inv_penalty, PENALIZE: tl.constexpr, HAS_EXEMPT: tl.constexpr,
                BLOCK_SIZE: tl.constexpr, MAX_ROWS: tl.constexpr):
    """dflash_sampling.apply_rules on rows of any float type, written as float32 (SCORES; LOGITS itself for float32 rows: in place): a block of a row per program."""
    row, block = tl.program_id(0), tl.program_id(1)
    tokens = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inside = tokens < vocab
    scores = tl.load(LOGITS + row * vocab + tokens, mask=inside, other=0.0).to(tl.float32)
    if PENALIZE:  # tokens of the history or drafted before this row, outside the exempt ones
        seen = tl.load(HISTORY + tokens, mask=inside, other=0) != 0
        for index in tl.static_range(MAX_ROWS):
            if index < drafts_count:
                seen = seen | ((tokens == tl.load(DRAFTS + index)) & (index < row))
        if HAS_EXEMPT:
            seen = seen & (tl.load(EXEMPT + tokens, mask=inside, other=0) == 0)
        scores = tl.where(seen, tl.where(scores < 0, scores * penalty, scores * inv_penalty), scores)
    scores = scores + tl.load(BIAS + tokens, mask=inside, other=0.0).to(tl.float32)
    scores = tl.where(tl.load(SUPPRESSED + tokens, mask=inside, other=0) != 0, -_INF, scores)
    close, remaining, active = tl.load(THINKING), tl.load(THINKING + 1), tl.load(THINKING + 2)
    closed = row < 0
    for index in tl.static_range(MAX_ROWS):
        if index < drafts_count:
            closed = closed | ((tl.load(DRAFTS + index) == close) & (index < row))
    in_thinking = (active != 0) & (closed == 0)
    scores = tl.where(in_thinking & (tl.load(THINKING_STOPS + tokens, mask=inside, other=0) != 0), -_INF, scores)
    scores = tl.where(in_thinking & (row >= remaining), tl.where(tokens == close, 0.0, -_INF), scores)
    tl.store(SCORES + row * vocab + tokens, scores, mask=inside)


@triton.jit(do_not_specialize=("drafts_count",))
def _pack(LICENSED, ACCEPTED, STOPS, LENGTH, PACKED, drafts_count, ROWS: tl.constexpr):
    """The runner's packed block from the parts' result: the emitted tokens stop at the first accepted draft that is a stop token."""
    rows = tl.arange(0, ROWS)
    emitted = rows <= drafts_count
    tokens = tl.load(LICENSED + rows, mask=emitted, other=0).to(tl.int64)
    positions = rows.to(tl.int64)
    first = tl.load(ACCEPTED).to(tl.int64)
    valid = tl.load(LENGTH).to(tl.int64)
    count64 = positions * 0 + drafts_count
    stops = tl.load(STOPS + tokens, mask=emitted, other=0) != 0
    stop_at = tl.min(tl.where(stops & (positions < first), positions, count64), 0)
    accepted_count = tl.minimum(first, stop_at + 1)
    tl.store(PACKED, tl.minimum(first + 1, stop_at + 1))
    tl.store(PACKED + 1, accepted_count)
    tl.store(PACKED + 2, accepted_count + ((first < valid) & (stop_at >= first)).to(tl.int64))
    tl.store(PACKED + 3, accepted_count * 0)  # the parts' sampler takes every row
    tl.store(PACKED + 4, valid)
    tl.store(PACKED + 5 + rows, tokens, mask=emitted)


class DeviceDrafts:
    """The distributions a drafter's own pass drew its drafts from, kept on the device as the parts' acceptance reads them (a prefix of the drafts is a prefix of them)."""
    def __init__(self, distributions, kind):
        self.distributions, self.kind = distributions, kind

    def __getitem__(self, index):
        return self


def supported(model, seq):
    """The sampler's laws the parts' kernels take, for a model that runs on them (its verification logits are float32 rows of the whole vocabulary): a top-k of 2 to 20
    with a temperature."""
    return (getattr(model, "_lm_engine_parts", False) and "sampled" in lm_parts.PARTS and seq.top_k is not None and 2 <= seq.top_k <= 20 and seq.temperature is not None and seq.temperature > 0)


def sampling_seed(runner, seq):
    """The seed of a sequence's draws on the device: the runner's seeded generator gives it, else chance; kept with the sequence."""
    seed = getattr(seq, "_device_sampling_seed", None)
    if seed is None:
        generator = getattr(runner, "_sampling_generator", None)
        seed = seq._device_sampling_seed = random.getrandbits(62) if generator is None else int(torch.empty((), dtype=torch.int64, device=generator.device).random_(generator=generator))
    return seed


def config_values(seq):
    """(temperature, top_k, top_p, min_p) of a sequence as the parts' configuration takes them."""
    return float(seq.temperature), int(seq.top_k), float(seq.top_p) if seq.top_p is not None and 0 < seq.top_p < 1 else 1.0, float(seq.min_p) if seq.min_p is not None and seq.min_p > 0 else 0.0


def kernels_supported(seq, logits):
    """The acceptance of the LM decoding parts for a model that runs on none of their layer kernels: the library on this device, float logit rows of a vocabulary it reads,
    the sampler's laws it takes."""
    parts = lm_parts.library(logits.device) if "sampled" in lm_parts.PARTS and logits.is_cuda else None
    return (parts is not None and logits.dtype in (torch.float32, torch.bfloat16, torch.float16) and 256 < logits.shape[-1] <= parts.VOCAB and seq.top_k is not None and 2 <= seq.top_k <= SUPPORT
            and seq.temperature is not None and seq.temperature > 0)


def buffers(logits, drafts, dense=False):
    """The device state of an acceptance of this shape (kept with its graph). dense: the drafts' distributions come as dense rows, packed here."""
    parts, device, rows = lm_parts.library(logits.device), logits.device, drafts.numel() + 1
    scalar = lambda: torch.zeros(1, dtype=torch.int32, device=device)
    if parts.dflash_sizes()[1] != RECORD:
        raise RuntimeError("The LM decoding parts' draft distribution has another layout than device_acceptance packs")
    packing = dict(records=torch.zeros((rows - 1) * RECORD, dtype=torch.uint8, device=device), kind=torch.ones(1, dtype=torch.int32, device=device),
                   scores=logits if logits.dtype == torch.float32 else torch.empty(logits.shape, dtype=torch.float32, device=device)) if dense else {}
    return dict(**packing, config=torch.zeros(parts.dflash_sizes()[2], dtype=torch.uint8, device=device), config_key=None, drafts32=torch.zeros(rows - 1, dtype=torch.int32, device=device), extent=scalar(),
                position=scalar(), anchor=scalar(), licensed_count=scalar(), accepted=scalar(), licensed=torch.zeros(rows, dtype=torch.int32, device=device),
                workspace=parts.speculative_accept_workspace(MAX_DRAFTS, device, logits.shape[-1]), packed=torch.zeros(5 + rows, dtype=torch.int64, device=device))


def prepare(runner, seq, state, drafts):
    """Before a replay: the configuration of the sequence (written when it changes), the position that keys the round's draws, the drafts' distributions."""
    key = (*config_values(seq), sampling_seed(runner, seq))
    if state["config_key"] != key:
        state["config"].copy_(lm_parts.library(state["config"].device).sampling_config(*key, state["config"].device))
        state["config_key"] = key
    state["position"].fill_(len(seq.token_ids))
    if drafts is not None:
        state["drafts_source"] = drafts  # (kept alive: the graph reads its tensors)


def accept(state, drafts, penalty, exempt):
    """The graph's body: rules in place on state["logits"], the parts' acceptance against the drafts' distributions, the packed block."""
    logits, parts = state["logits"], lm_parts.library(state["logits"].device)
    rows, vocab = logits.shape
    state["drafts32"].copy_(state["drafts"])
    # Bound native memory accesses only. Pack the original length so the host rejects inconsistent blocks.
    state["extent"].copy_(state["length"].reshape(1).clamp(0, rows - 1))
    _rules_rows[(rows, triton.cdiv(vocab, BLOCK))](logits, logits, state["drafts32"], state["history"], state["history"] if exempt is None else exempt, state["bias"], state["suppressed"], state["thinking_stops"],
                                                  state["thinking"], vocab, rows - 1, float(penalty), 1.0 / float(penalty), penalty != 1, exempt is not None, BLOCK, MAX_DRAFTS + 1, num_warps=4)
    torch.autograd.graph.increment_version(logits)
    parts.speculative_accept(logits, state["drafts32"], state["extent"], state["config"], state["position"], state["anchor"], state["licensed"], state["licensed_count"], state["accepted"],
                             state["workspace"], drafts.distributions, drafts.kind)
    _pack[(1,)](state["licensed"], state["accepted"], state["stops"], state["length"], state["packed"], rows - 1, MAX_DRAFTS + 1, num_warps=1)
    return state["packed"]


@triton.jit(do_not_specialize=("vocab",))
def _pack_q(Q, RECORDS, vocab, BLOCK_SIZE: tl.constexpr, CAPACITY: tl.constexpr, WORDS: tl.constexpr):
    """A drafter's dense distribution of a draft (a row of Q, float32 [vocab], its tokens above 0) into the acceptance's record, a block of the row per program: a
    block that holds tokens takes their places from the record's count (zeroed before), and writes their ids and probabilities there. Their order in the record
    follows the programs (the acceptance looks tokens up by id: its result does not depend on it); a count above CAPACITY marks a row that does not fit (_fallback)."""
    row, block = tl.program_id(0), tl.program_id(1)
    record = RECORDS.to(tl.pointer_type(tl.int32)) + row * WORDS
    tokens = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    values = tl.load(Q + row * vocab + tokens, mask=tokens < vocab, other=0.0)
    kept = values > 0
    count = tl.sum(kept.to(tl.int32), axis=0)
    if count > 0:
        slots = tl.atomic_add(record, count) + tl.cumsum(kept.to(tl.int32), axis=0) - 1
        stored = kept & (slots < CAPACITY)
        tl.store(record + 1 + slots, tokens, mask=stored)
        tl.store((record + 1 + CAPACITY).to(tl.pointer_type(tl.float32)) + slots, values, mask=stored)


@triton.jit(do_not_specialize=("drafts_count",))
def _fallback(RECORDS, PACKED, drafts_count, CAPACITY: tl.constexpr, WORDS: tl.constexpr, ROWS: tl.constexpr):
    """The block's fallback word: a draft whose distribution holds more tokens than a record."""
    rows = tl.arange(0, ROWS)
    counts = tl.load(RECORDS.to(tl.pointer_type(tl.int32)) + rows * WORDS, mask=rows < drafts_count, other=0)
    tl.store(PACKED + 3, (tl.max(counts, axis=0) > CAPACITY).to(tl.int64))


def accept_dense(state, penalty, exempt):
    """The graph's body for a model outside the parts' layer kernels: rules from state["logits"] (any float type) into float32 scores, state["q"] (float32 [drafts, vocab])
    packed into the acceptance's records, the parts' acceptance, the packed block with its fallback word."""
    logits, scores, parts = state["logits"], state["scores"], lm_parts.library(state["logits"].device)
    rows, vocab = logits.shape
    state["drafts32"].copy_(state["drafts"])
    state["extent"].copy_(state["length"].reshape(1).clamp(0, rows - 1))
    _rules_rows[(rows, triton.cdiv(vocab, BLOCK))](logits, scores, state["drafts32"], state["history"], state["history"] if exempt is None else exempt, state["bias"], state["suppressed"],
                                                  state["thinking_stops"], state["thinking"], vocab, rows - 1, float(penalty), 1.0 / float(penalty), penalty != 1, exempt is not None, BLOCK, MAX_DRAFTS + 1, num_warps=4)
    torch.autograd.graph.increment_version(scores)
    state["records"].zero_()
    _pack_q[(rows - 1, triton.cdiv(vocab, BLOCK))](state["q"], state["records"], vocab, BLOCK, SUPPORT, RECORD // 4, num_warps=4)
    parts.speculative_accept(scores, state["drafts32"], state["extent"], state["config"], state["position"], state["anchor"], state["licensed"], state["licensed_count"], state["accepted"],
                             state["workspace"], state["records"], state["kind"])
    _pack[(1,)](state["licensed"], state["accepted"], state["stops"], state["length"], state["packed"], rows - 1, MAX_DRAFTS + 1, num_warps=1)
    _fallback[(1,)](state["records"], state["packed"], rows - 1, SUPPORT, RECORD // 4, MAX_DRAFTS + 1, num_warps=1)
    return state["packed"]


def penalize(state, penalty, exempt):
    """The repetition penalty alone on the float32 rows of state["logits"], in place (the history and the drafts before a row, as dflash_sampling.apply_rules does first):
    what greedy_acceptance then reads, for a greedy block with a penalty."""
    logits = state["logits"]
    rows, vocab = logits.shape
    state["drafts32"].copy_(state["drafts"])
    _rules_rows[(rows, triton.cdiv(vocab, BLOCK))](logits, logits, state["drafts32"], state["history"], state["history"] if exempt is None else exempt, state["zero_bias"], state["no_tokens"], state["no_tokens"],
                                                  state["no_thinking"], vocab, rows - 1, float(penalty), 1.0 / float(penalty), True, exempt is not None, BLOCK, MAX_DRAFTS + 1, num_warps=4)
    torch.autograd.graph.increment_version(logits)


def sample_token(runner, seq, logits):
    """The next token of a sequence decoded without drafts, from its logits row [1, vocab] (any float type): WanGP's rules (repetition penalty over the history, bias,
    suppressed tokens, the thinking rules: those of a verification's first row), then the parts' sampler - three launches and one read, where the PyTorch sampler copies
    and sorts the vocabulary. The draw is keyed by the sequence's seed and its length, as the acceptance's. The caller checked kernels_supported and that the sequence's
    rules are the batch rules (speculative_sampling.can_batch_acceptance)."""
    parts, device, vocab = lm_parts.library(logits.device), logits.device, logits.shape[-1]
    processor = seq.logits_processor
    rules = processor._speculative_batch_rules() if processor is not None else {"suppressed": (), "thinking_stops": (), "thinking": (-1, 0, 0)}
    penalty = float(seq.repetition_penalty or 1.)
    cache = runner._sync_repetition_token_cache(seq) if penalty != 1 else None
    if cache is not None and cache["span"] != (False, False, False):
        penalty = 1.  # inside code, quotes or backticks: copied text, not repetition
    exempt = seq.repetition_exempt_ids if penalty != 1 else None
    key = (vocab, logits.dtype, exempt, tuple(rules["suppressed"]), tuple(rules["thinking_stops"]))
    states = runner.__dict__.setdefault("_device_sample_states", {})
    state = states.get(key)
    if state is None:
        if len(states) >= 4:
            states.pop(next(iter(states)))

        def mask(ids):
            value = torch.zeros(vocab, dtype=torch.bool, device=device)
            valid = [int(i) for i in ids if 0 <= int(i) < vocab]
            if valid:
                value.index_fill_(0, torch.tensor(valid, device=device), True)
            return value
        state = states[key] = dict(scores=torch.empty(1, vocab, dtype=torch.float32, device=device), history=mask(()), seen=(None, 0), bias=torch.zeros(vocab, dtype=logits.dtype, device=device),
                                   suppressed=mask(rules["suppressed"]), thinking_stops=mask(rules["thinking_stops"]), thinking=torch.zeros(3, dtype=torch.int64, device=device),
                                   exempt=None if exempt is None else mask(exempt), drafts=torch.zeros(1, dtype=torch.int32, device=device), config=torch.zeros(parts.dflash_sizes()[2], dtype=torch.uint8, device=device),
                                   config_key=None, position=torch.zeros(1, dtype=torch.int32, device=device), out=torch.zeros(1, dtype=torch.int32, device=device),
                                   workspace=parts.sampling_workspace(1, device, vocab))
    if penalty != 1:  # the history's mask follows the sequence: its new tokens only, from one call to the next
        history, (owner, count) = cache["token_ids"], state["seen"]
        if owner != seq.seq_id or count > len(history):
            state["history"].zero_()
            count = 0
        if len(history) > count:
            state["history"].index_fill_(0, torch.tensor(history[count:], dtype=torch.int64, device="cpu").to(device, non_blocking=True), True)
        state["seen"] = (seq.seq_id, len(history))
    bias = runner._get_logits_bias(seq, logits)
    state["bias"].zero_() if bias is None else state["bias"].copy_(bias.reshape(-1))
    for index, value in enumerate(rules["thinking"]):
        state["thinking"][index].fill_(value)
    config = (*config_values(seq), sampling_seed(runner, seq))
    if state["config_key"] != config:
        state["config"].copy_(parts.sampling_config(*config, device))
        state["config_key"] = config
    state["position"].fill_(len(seq.token_ids))
    rows = logits.reshape(1, vocab)
    _rules_rows[(1, triton.cdiv(vocab, BLOCK))](rows, state["scores"], state["drafts"], state["history"], state["history"] if state["exempt"] is None else state["exempt"], state["bias"], state["suppressed"],
                                               state["thinking_stops"], state["thinking"], vocab, 0, float(penalty), 1.0 / float(penalty), penalty != 1, state["exempt"] is not None, BLOCK, MAX_DRAFTS + 1, num_warps=4)
    parts.sample(state["scores"], state["config"], state["position"], parts.PURPOSE_DECODE, state["out"], state["workspace"])
    return int(state["out"].item())


from shared.kernels.triton_compilation_log import install_triton_compilation_logger  # noqa: E402

install_triton_compilation_logger()
