# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""The acceptance of a wide copy window (draft_sources.WIDE_ROWS): its drafts are copied from the text, each certain (a point law), and verified on the window's logits by
parts of CHUNK rows, with no acceptance graph of its size (the graphs of speculative_sampling keep a copy of the logits and a dense table of the drafts' laws, each
[rows, vocabulary] in float32: 127 MB apiece at 128 rows).
  - greedy: the drafts that are the target's choice under the sequence's rules;
  - sampled: a copied draft is accepted with the target's probability of it, and the first one refused is replaced by a draw from the target's law without that token
    (the residual of a point law): the output's law stays the target's. The target's laws are those of dflash_sampling.target_probabilities; a row it marks unsafe
    (an ambiguous nucleus) sends the block to the reference sampler, as the graphs do."""
import torch

from .dflash_sampling import apply_rules, target_probabilities
from .draft_sources import PointDrafts

CHUNK = 16  # rows at a time: their scores and laws are [CHUNK, vocabulary] in float32


def accept_point_drafts(logits, drafts, rules, stops, sampling=None, uniforms=None, noise=None):
    """int64 [4 + drafts + 1] on the device: the tokens emitted, the drafts accepted, the drafts reached, whether the reference sampler decides, then the block's tokens
    (the emitted ones first). logits [drafts + 1, vocabulary] (row i: after i drafts), left as they are; rules: apply_rules' arguments after the drafts (history, bias,
    suppressed, thinking_stops, thinking, penalty, exempt); stops: bool [vocabulary]. sampling: None (greedy) or (top_k, top_p, min_p, temperature) with uniforms [drafts]
    and noise [vocabulary] (exponential draws)."""
    n, device = drafts.numel(), drafts.device
    positions = torch.arange(n, device=device)
    chosen, chances, unsafe = [], [], []  # by row: the token chosen there if the drafts before it held, the target's probability of its draft, an ambiguous law
    for start in range(0, n + 1, CHUNK):
        scores, ids = apply_rules(logits[start:start + CHUNK], drafts, *rules, start=start), drafts[start:start + CHUNK]
        if sampling is None:
            chosen.append(scores.argmax(dim=-1))
            continue
        laws, risky = target_probabilities(scores, *sampling)
        scores = None
        chances.append(laws[:ids.numel()].gather(1, ids[:, None])[:, 0])
        laws[:ids.numel()].scatter_(1, ids[:, None], 0.0)  # a refused draft's residual; the row after the last draft keeps its whole law (the bonus token)
        chosen.append((laws / noise).argmax(dim=-1))  # (one noise for every row: the block uses the draw of one row only)
        unsafe.append(risky)
    chosen = torch.cat(chosen)
    if sampling is None:
        first, fallback = torch.where(chosen[:-1] == drafts, n, positions).amin(), torch.zeros((), dtype=torch.int64, device=device)
    else:  # (whether the reference sampler decides depends on no draw: every row the block may reach)
        first, fallback = torch.where(uniforms < torch.cat(chances), n, positions).amin(), torch.cat(unsafe).any().long()
    replacement = chosen.index_select(0, first.reshape(1))
    stop_at = torch.where(stops[drafts] & (positions < first), positions, n).amin()  # a stop token among the accepted drafts ends the block after it
    accepted = torch.minimum(first, stop_at + 1)
    tokens = torch.cat((drafts, replacement)).scatter(0, first.reshape(1), replacement)
    count = torch.minimum(first + 1, stop_at + 1)
    visited = accepted + ((first < n) & (stop_at >= first)).long()
    return torch.cat((torch.stack((count, accepted, visited, fallback)), tokens))


def _mask(ids, vocab, device):
    mask = torch.zeros(vocab, dtype=torch.bool, device=device)
    valid = [int(i) for i in ids if 0 <= int(i) < vocab]
    if valid:
        mask.index_fill_(0, torch.tensor(valid, device=device), True)
    return mask


def accept_copies(runner, seq, logits, drafts, sample_params):
    """(emitted tokens, accepted drafts) of a wide copy window of runner (ModelRunner): logits [drafts + 1, vocabulary], drafts int64 on the device. The sequence's rules
    as speculative_sampling.sample_verified_block takes them; its statistics and logits processor updated."""
    vocab, device = logits.shape[-1], logits.device
    processor = seq.logits_processor
    rules = processor._speculative_batch_rules() if processor is not None else {"suppressed": (), "thinking_stops": (), "thinking": (-1, 0, 0)}
    stop_ids = set(getattr(seq, "speculative_stop_token_ids", ()))
    if not seq.ignore_eos:
        stop_ids.add(runner.config.eos)
    penalty = float(seq.repetition_penalty or 1.)
    if penalty != 1 and runner._sync_repetition_token_cache(seq)["span"] != (False, False, False):
        penalty = 1.  # inside code, quotes or backticks: copied text, not repetition
    history = _mask(runner._sync_repetition_token_cache(seq)["token_ids"] if penalty != 1 else (), vocab, device)
    bias = runner._get_logits_bias(seq, logits)
    bias = torch.zeros(vocab, dtype=logits.dtype, device=device) if bias is None else bias.reshape(-1)
    exempt = _mask(seq.repetition_exempt_ids, vocab, device) if penalty != 1 and seq.repetition_exempt_ids is not None else None
    arguments = (history, bias, _mask(rules["suppressed"], vocab, device), _mask(rules["thinking_stops"], vocab, device),
                 torch.tensor(rules["thinking"], dtype=torch.int64, device=device), penalty, exempt)
    sampling = uniforms = noise = None
    if seq.top_k != 1:
        sampling = (None if seq.top_k is None else min(seq.top_k, vocab), seq.top_p, seq.min_p, seq.temperature)
        uniforms = torch.rand(drafts.numel(), device=device, generator=runner._sampling_generator)
        noise = torch.empty(vocab, dtype=torch.float32, device=device).exponential_(1, generator=runner._sampling_generator).clamp_min_(1e-10)
    from .speculative_sampling import _block_error, _recover_block
    values = accept_point_drafts(logits, drafts, arguments, _mask(stop_ids, vocab, device), sampling, uniforms, noise).tolist()
    n = drafts.numel()
    values.insert(4, n)  # A copy window always verifies the full draft.
    error = _block_error(values, n, vocab, runner.speculative_stats)
    if error:
        return _recover_block(runner, seq, logits, sample_params, error, "copy", values[:5], n)
    count, accepted, visited, fallback, _, *tokens = values
    if fallback:
        runner._copy_acceptance_fallbacks = getattr(runner, "_copy_acceptance_fallbacks", 0) + 1
        return runner._sample_verified_block_reference(seq, logits, drafts, None if sampling is None else PointDrafts(drafts, vocab), sample_params)
    emitted, stats = tokens[:count], runner.speculative_stats
    for i in range(visited):
        stats["drafted_by_position"][i] += 1
    for i in range(accepted):
        stats["accepted_by_position"][i] += 1
    stats["drafted"] += visited
    stats["accepted"] += accepted
    if seq.logits_processor_update_state is not None:
        for token in emitted:
            seq.logits_processor_update_state(token)
    return emitted, accepted
