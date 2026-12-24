"""Parallel drafters using the established target verification/rejection sampler."""
import os

import torch

from mmgp import cuda_graphs

from .draft_sources import WIDE_MATCH, PointDrafts
from .model_runner import ModelRunner
from ..models import block_draft_parts
from shared.kernels import lm_parts
from ..utils.context import reset_context, set_context


DRAFT_SAMPLE_ROWS = 64  # a sampled draft's law over the head's best rows: the filtered target law rarely holds more at 0.6 / 0.9
AHEAD = "ahead" in lm_parts.PARTS  # (of a drafter on the LM decoding parts) the drafter's passes after a verification launched before the host reads its acceptance (_launch_ahead)
COPY = "copy" not in os.environ.get("WGP_LMGP_DISABLE", "").split(",")  # where the text repeats: the drafter's long chain (_text_repeats), drafts copied from the text out of its sight (_copied_drafts), for the models measured with them (those on the LM decoding parts: Qwen4-35B-A3B); the switch is the comparison
COPY_MATCH = 6  # tokens of the text that must repeat (recorded Deepy sessions: what followed them then follows again 83 % of the time from 6 tokens, 93 % from 12, 98 % from 24; 57 % for 3 to 5)
COPY_SIGHT = 64  # a repeated text this close to the edge of the drafter's attention window counts as out of its sight (the block it drafts and the match reach back)


class BlockDraftRunner(ModelRunner):
    _ahead_words = _ahead_gpu = _ahead_done = None  # the acceptance result in mapped RAM: the host's view, the device's, the event after its copy
    _ahead_side = _commit_stream = None  # a side stream for the commit of the target's states while the passes launched ahead run

    def _launch_ahead(self, seq, packed):
        """After the acceptance graph (speculative_sampling.sample_verified_block): the drafter's passes that only need what the device holds - the context rows of the
        emitted tokens and the next block - are launched before the host reads the result, which a copy into mapped RAM and an event give it while they run. Returns the
        result's values, or None when the round keeps its usual order (the drafter not on the LM decoding parts). The usual calls that follow find their work done
        (block_draft_parts.confirm); a block the reference sampler decides again, or a sequence that ends, simply does not use it."""
        drafter = self.model.mtp
        self._commit_stream = None
        if not (AHEAD and getattr(drafter, "_parts_on", False)) or self.model._draft_features is None:
            return None
        if self._ahead_words is None:
            from mmgp import mapped
            host, gpu = mapped.empty(8 * 32, packed.device, "lm")
            self._ahead_words, self._ahead_gpu, self._ahead_done = host.view(torch.int64).numpy(), gpu.view(torch.int64), torch.cuda.Event()
        size = packed.numel()
        self._ahead_gpu[:size].copy_(packed)
        self._ahead_done.record()
        launched = block_draft_parts.launch_ahead(drafter, self.model._draft_features, packed)
        if launched and "side" in lm_parts.PARTS:  # the commit of the target's states beside the drafter's passes just launched
            if self._ahead_side is None:
                self._ahead_side = torch.cuda.Stream(packed.device)
            self._commit_stream = self._ahead_side
        self._ahead_done.synchronize()
        values = self._ahead_words[:size].tolist()
        if launched and not values[3]:
            block_draft_parts.confirm(drafter, values[0], values[4 + values[0]])
        return values

    def _device_sampling(self, seq):
        """Whether the drafter's own pass draws this sequence's drafts and the LM decoding parts verify them (device_acceptance): a sampled sequence, a drafter on the parts."""
        if not (getattr(self.model.mtp, "_parts_on", False) and seq.top_k != 1 and self._can_batch_dflash_acceptance(seq)):
            return False
        from . import device_acceptance  # (imports Triton: the acceptance above holds only where the runner samples with it)
        return device_acceptance.supported(self.model, seq)

    def _can_batch_dflash_acceptance(self, seq):
        from .speculative_sampling import can_batch_acceptance
        return (self.model.mtp.method in ("dflash2", "dspine")
                and not getattr(self, "_disable_dflash_gpu_acceptance", False)
                and can_batch_acceptance(self, seq))

    def _store_speculative_pending(self, seq, target_logits, hidden_states, positions):
        super()._store_speculative_pending(seq, target_logits, hidden_states, positions)
        self._speculative_pending[seq.seq_id]["features"] = self.model._draft_features[:, -1:].clone()

    def _prime_mtp_context(self, seq):
        self.model.mtp.reset_sequence_state()
        self._prepare_target_speculative_state()
        tokens, count = seq.token_ids, seq.num_tokens
        from mmgp import runtime
        # every expert in VRAM: the chunk of the same read without drafts, so that both modes cut the prompt at the same tokens and read the same sums. With experts out of
        # VRAM (or not placed yet: the first read of a load) the fixed chunk, whose passes push none out (16 GB card, the model's choice there: the reads after a 30K context 20 % slower)
        chunk = (int(getattr(self.model, "_prefill_chunk_tokens", 0)) if runtime.streamed_experts(self.model) else self._prefill_chunk(count)) or 1024
        try:
            for start in range(0, count, chunk):
                end = min(count, start + chunk)
                seq.token_ids, seq.num_tokens, seq.num_cached_tokens = tokens[:end], end, start
                ids, positions, embeds = self.prepare_prefill([seq])
                hidden = self._prompt_graph_pass(ids, embeds)  # (a short pass replayed as a graph, or None)
                if hidden is None:
                    hidden = self.model(input_ids=ids, positions=positions, inputs_embeds=embeds)
                keep = end - start - int(end == count)
                self.model.mtp.append_context(self.model._draft_features[:, :keep], positions[..., :keep])
                reset_context()
            self._store_speculative_pending(seq, self.model.compute_logits(hidden[:, -1:])[0], hidden, positions)
            seq.clear_prompt_data()
            self.speculative_stats["target_passes"] += 1
        finally:
            seq.token_ids, seq.num_tokens = tokens, count
            reset_context()

    @torch.inference_mode()
    def prefill_mtp_suffix(self, seqs, previous_token_count):
        self.ensure_runtime_ready()
        seq = seqs[0]
        pending = self._speculative_pending.pop(seq.seq_id, None)
        seq.num_cached_tokens = previous_token_count if pending is not None else previous_token_count - 1
        if pending is not None:
            self.model.mtp.append_context(pending["features"], pending["positions"])
        ids, positions, embeds = self.prepare_prefill([seq])
        hidden = self._prompt_graph_pass(ids, embeds)  # (a short pass replayed as a graph, or None)
        if hidden is None:
            hidden = self.model(input_ids=ids, positions=positions, inputs_embeds=embeds)
        self.model.mtp.append_context(self.model._draft_features[:, :-1], positions[..., :-1])
        self._store_speculative_pending(seq, self.model.compute_logits(hidden)[0], hidden, positions)
        seq.clear_prompt_data()
        reset_context()
        self.speculative_stats["target_passes"] += 1

    def _emit_pending_mtp_token(self, seq, sample_params):
        pending = self._speculative_pending.pop(seq.seq_id)
        token = self._sample_speculative_target(seq, pending["target_logits"], sample_params, [])
        self.model.mtp.append_context(pending["features"], pending["positions"])
        self._speculative_drafts[seq.seq_id] = {"anchor": torch.full((), token, dtype=torch.long, device=pending["features"].device)}
        self.speculative_stats["emitted_tokens"] += 1
        return [[token]]

    def _advance_mtp(self, seq, token_ids, positions, hidden_states, start=None):
        self.model.mtp.append_context(self.model._draft_features[:, :len(token_ids)], positions)
        self._speculative_drafts[seq.seq_id] = {"anchor": torch.full((), token_ids[-1], dtype=torch.long, device=hidden_states.device)}

    def _text_repeats(self, seq):
        """The sequence's last COPY_MATCH tokens or more occurred before (draft_sources.SuffixDrafter over the prompt and the output): a text written again, an edited
        document, a quotation. Such a round takes the drafter's long chain whatever its recent acceptance: the usual chain kept a real session at 3.2 tokens a pass on
        repeated text where the drafts beyond it were accepted nine times out of ten."""
        return COPY and getattr(self.model, "_lm_engine_parts", False) and self._suffix_proposal(seq, 1)[1] >= COPY_MATCH

    def _copied_drafts(self, seq):
        """Where the text repeats out of the drafter's sight (the earlier occurrence lies beyond its attention window: it cannot read what followed), the tokens that
        followed then are this round's drafts instead of the drafter's: as many as their measured acceptance pays for against the drafter's windows
        (WindowCosts.lookup_rows), None otherwise. Within its sight the drafter does better than a copy: it also follows the changes made to the text (a word replaced,
        a list renumbered: 7.5 tokens a pass against 5.6 to 6.8 for copies). Verified as any drafts (a sampled sequence accepts a copied draft with the target's
        probability of it: PointDrafts): the output's law does not depend on them.
        Where the model offers wide copy windows (_wide_limit: the drafts one may take now), a copy whose drafts all held at the drafter's widest goes on wider
        (WindowCosts.lookup_rows), and a match of WIDE_MATCH tokens is copied within the drafter's sight too: a text written again word for word."""
        limit, sight, wide = getattr(self, "_window_limit", 0), getattr(self.model.mtp, "_window", None), getattr(self, "_wide_limit", 0)
        if not COPY or limit < 1 or sight is None or not getattr(self.model, "_lm_engine_parts", False):
            return None
        tokens, match = self._suffix_proposal(seq, max(limit, wide))
        wide = wide if wide and match >= COPY_MATCH and self._wide_ready() else 0
        copies = self._suffix_state[1].distance > sight - COPY_SIGHT or wide and match >= WIDE_MATCH  # the drafter cannot read what followed, or the text is written again word for word
        rows = self._draft_costs().lookup_rows(min(len(tokens), limit), match, min(len(tokens), wide)) if match >= COPY_MATCH and copies else 0
        if not rows:
            return None
        device = self._get_runtime_device()
        drafts = torch.tensor(tokens[:rows - 1], dtype=torch.long, device=device)
        lengths = self.__dict__.setdefault("_draft_full_lengths", {})
        if drafts.numel() not in lengths:
            lengths[drafts.numel()] = torch.full((), drafts.numel(), dtype=torch.int64, device=device)
        self._draft_valid_length, self._window_lookup = lengths[drafts.numel()], match
        return drafts, self.model.mtp.get_cache_length(), PointDrafts(drafts, int(self.config.hf_config.vocab_size)) if seq.top_k != 1 else None

    def _build_mtp_drafts(self, seq, sample_params, draft_count, start_position, profile=None):
        drafter = self.model.mtp
        self._window_lookup, self._window_confidences = 0, ()  # the window statistics of the native chain: no repeated-text lookup, no per-draft confidences
        self._draft_confidences = None  # the GPU chain's probabilities of its drafts, when the drafter asks for them (ConfidentDrafts)
        copied = self._copied_drafts(seq)
        if copied is not None:
            return copied
        if getattr(drafter, "_parts_on", False):  # the law its own pass draws the drafts with (none: its best candidates)
            from . import device_acceptance
            from ..models import block_draft_parts
            block_draft_parts.set_sampling(drafter, (*device_acceptance.config_values(seq), device_acceptance.sampling_seed(self, seq)) if self._device_sampling(seq) else None)
        hidden, unary = drafter.propose(seq.last_token, start_position, self.model.token_embd, self.model.draft_output)
        if drafter.method == "dflash2":
            return self._build_dflash_drafts(seq, sample_params, draft_count, hidden, unary, profile)
        if drafter.method == "dspine":
            return self._build_dspine_drafts(seq, sample_params, draft_count, hidden, unary)
        from .speculative_sampling import can_batch_acceptance
        processor = self._speculative_logits_processor(seq, True)
        if (hidden.is_cuda and can_batch_acceptance(self, seq) and not getattr(self, "_disable_dspark_gpu_draft", False)
                and (processor is None or getattr(processor, "_is_token_mask", False))
                and (not seq.predictive_penalty or seq.repetition_penalty in (None, 1.0))):
            return self._build_dspark_gpu_chain(seq, draft_count, hidden, unary)
        tokens, distributions = [], [] if seq.top_k != 1 else None
        previous = seq.last_token
        penalty = 1.0 if sample_params[-1] is None else float(sample_params[-1][0].item())
        confidence_threshold = float(self.model._prompt_enhancer_speculative_confidence)
        state = None
        for index in range(draft_count):
            logits, confidence, state = drafter.proposal_step(index, hidden[index], unary[index], previous, state)
            # Confidence scheduling only shortens a proposed block; verification
            # always applies the target distribution and existing rejection rule.
            if confidence is not None and index > 0 and confidence_threshold > 0 and confidence.item() < confidence_threshold:
                break
            logits = self._apply_speculative_logit_rules(seq, logits, penalty, tokens, predictive=True)
            if distributions is not None:
                probs = self._speculative_distribution(seq, logits, sample_params, tokens, predictive=True, profile=profile, profile_role=f"draft{index}", rules_applied=True)
                token = self._sample_distribution(probs)
                distributions.append(probs)
            else:
                token = int(logits.argmax().item())
            tokens.append(token)
            previous = token
        return tokens, drafter.get_cache_length(), distributions

    def _dspark_gpu_chain(self, seq, hidden, unary, anchor, bias, noise, threshold, confident=False):
        from .dflash_sampling import target_probabilities
        tokens, probabilities, valid_prefix, confidences = [], [], [], []
        previous = anchor
        active = torch.ones((), dtype=torch.bool, device=hidden.device)
        top_k = None if seq.top_k is None else min(seq.top_k, unary.shape[-1])
        state = None  # of a recurrent head (Inkling 2), carried along the chain
        if getattr(self.model.mtp, "candidates", False):
            return self._dspark_candidate_chain(seq, hidden, anchor, bias, noise, confident)
        for index in range(noise.shape[0]):
            scores, confidence, state = self.model.mtp.proposal_step(index, hidden[index], unary[index], previous, state)
            scores = scores + bias
            valid = torch.isfinite(scores).any()
            if index and threshold > 0 and confidence is not None:
                # Match the reference confidence.item() comparison with a Python
                # float, including thresholds just above a representable score.
                valid = valid & (confidence.double().reshape(()) >= threshold)
            active = active & valid
            valid_prefix.append(active)
            if seq.top_k != 1:
                # Sample exactly from the filtered q that acceptance uses (exponential race).
                probs = target_probabilities(scores[None], top_k, seq.top_p, seq.min_p, seq.temperature)[0][0]
                previous = (probs / noise[index]).argmax()
                probabilities.append(probs)
            else:
                previous = scores.argmax()  # lowest token ID among ties, as the reference argmax
            if confident:  # the drafted token's probability under the head at the run's temperature (ConfidentDrafts' bins)
                scaled = scores.float() / (seq.temperature if seq.top_k != 1 and seq.temperature else 1.0)
                confidences.append(torch.exp(scaled.gather(0, previous.reshape(1))[0] - torch.logsumexp(scaled, 0)))
            tokens.append(previous)
        return torch.stack(tokens), probabilities, torch.stack(valid_prefix).sum(), torch.stack(confidences) if confident else None

    def _dspark_candidate_chain(self, seq, hidden, anchor, bias, noise, confident):
        """_dspark_gpu_chain for a head that scores candidate rows (Inkling2Draft.candidate_step; its drafts carry no confidence of their own,
        so no threshold): the filtering, the draw and the confidence over those rows only, the other tokens being at the floor logit (no
        probability): the same q, scattered over the vocabulary for acceptance, without a pass over the whole vocabulary at each draft."""
        tokens, probabilities, valid_prefix, confidences = [], [], [], []
        previous, state, vocabulary = anchor, None, noise.shape[-1]
        active = torch.ones((), dtype=torch.bool, device=hidden.device)
        for index in range(noise.shape[0]):
            scores, rows, state = self.model.mtp.candidate_step(index, hidden[index], previous, state)
            ids = rows.clamp(max=vocabulary - 1)  # padding rows (at the floor) read a real token's bias and get no probability
            scores = scores + bias.index_select(0, ids)
            active = active & torch.isfinite(scores).any()
            valid_prefix.append(active)
            if seq.top_k != 1:
                # q over the head's best rows (sorted by topk: top-p and min-p by a running sum, no sort of the candidates). Any q keeps the
                # verification exact (rejection sampling); a q close to the target's filtered law keeps the acceptance.
                values, order = (scores / (seq.temperature or 1.0)).topk(min(DRAFT_SAMPLE_ROWS, scores.numel(), seq.top_k or DRAFT_SAMPLE_ROWS))
                probs = torch.softmax(values, 0)
                keep = torch.ones_like(probs, dtype=torch.bool)
                if seq.top_p is not None and 0 < seq.top_p < 1:
                    keep = keep & (probs.cumsum(0) - probs < seq.top_p)
                if seq.min_p:
                    keep = keep & (probs >= seq.min_p * probs[0])
                probs = torch.where(keep, probs, 0.0)
                probs = probs / probs.sum()
                chosen = ids.gather(0, order)
                pick = order.gather(0, (probs / noise[index].index_select(0, chosen)).argmax().reshape(1))  # exponential race
                probabilities.append(torch.zeros(vocabulary, dtype=probs.dtype, device=probs.device).scatter_add_(0, chosen, probs))
            else:
                pick = rows.masked_fill(scores != scores.max(), vocabulary).argmin().reshape(1)  # lowest token ID among ties, as the reference argmax
            # indexes kept on the device: a tensor index would read it back, which a graph capture refuses
            previous = rows.gather(0, pick)[0]
            if confident:  # the drafted token's probability under the head at the run's temperature (ConfidentDrafts' bins)
                scaled = scores.float() / (seq.temperature if seq.top_k != 1 and seq.temperature else 1.0)
                confidences.append(torch.exp(scaled.gather(0, pick)[0] - torch.logsumexp(scaled, 0)))
            tokens.append(previous)
        return torch.stack(tokens), probabilities, torch.stack(valid_prefix).sum(), torch.stack(confidences) if confident else None

    def _build_dspark_gpu_chain(self, seq, draft_count, hidden, unary):
        # One graph for the dependent Markov chain. Confidence exits shorten the
        # valid prefix instead of synchronizing after every draft; inactive
        # suffix drafts are discarded before acceptance.
        threshold = float(self.model._prompt_enhancer_speculative_confidence)
        confident = bool(getattr(self.model.mtp, "confident_drafts", False))
        key = (draft_count, threshold, seq.top_k, seq.top_p, seq.min_p, seq.temperature, confident)
        graphs = getattr(self, "_dspark_sampling_graphs", None)
        if graphs is None:
            graphs = self._dspark_sampling_graphs = {}
        bias = self._get_logits_bias(seq, unary)
        processor = self._speculative_logits_processor(seq, True)
        if processor is not None:
            rule_bias = torch.zeros_like(unary[:1])
            if bias is not None:
                rule_bias.copy_(bias)
            bias = processor(None, rule_bias)[0]
        state = graphs.get(key)
        if state is None:
            if len(graphs) >= 8:
                graphs.pop(next(iter(graphs)))
            from mmgp import allocator
            with allocator.pool_allocations(self._state_pool):  # the chain's inputs go with the sequence state: out of VRAM while the runtime is suspended
                inputs = hidden[:draft_count].clone()
                logits = unary[:draft_count].clone()
                anchor = torch.tensor(seq.last_token, dtype=torch.long, device=hidden.device)
                fixed_bias = torch.zeros_like(unary[0])
                noise = torch.ones((draft_count, unary.shape[-1]), dtype=torch.float32, device=hidden.device)
            if bias is not None:
                fixed_bias.copy_(bias.reshape(-1))
            self._dspark_gpu_chain(seq, inputs, logits, anchor, fixed_bias, noise, threshold, confident)
            graph = cuda_graphs.Graph(self)
            if getattr(self, "_dspark_chain_pool", None) is None:
                self._dspark_chain_pool = torch.cuda.graph_pool_handle()  # one pool for the chains of every draft count: they never run together
            with torch.cuda.graph(graph, pool=self._dspark_chain_pool, stream=cuda_graphs.capture_stream(torch.cuda.current_device()), capture_error_mode="thread_local"):
                tokens, probabilities, length, confidences = self._dspark_gpu_chain(seq, inputs, logits, anchor, fixed_bias, noise, threshold, confident)
            state = (graph, inputs, logits, anchor, fixed_bias, noise, tokens, probabilities, length, confidences)
            graphs[key] = state
            self._chain_captured = True
        graph, inputs, logits, anchor, fixed_bias, noise, tokens, probabilities, length, confidences = state
        inputs.copy_(hidden[:draft_count])
        logits.copy_(unary[:draft_count])
        anchor.fill_(seq.last_token)
        fixed_bias.zero_() if bias is None else fixed_bias.copy_(bias.reshape(-1))
        if seq.top_k != 1:
            noise.exponential_(1, generator=self._sampling_generator).clamp_min_(1e-10)
        graph.replay()
        self._draft_valid_length, self._draft_confidences = length, confidences
        return tokens, self.model.mtp.get_cache_length(), probabilities if seq.top_k != 1 else None

    def _compact_draft_distribution(self, seq, scores, temperature):
        """Filter only the candidate support, including top-k boundary ties."""
        scores = scores.float().div(temperature)
        top_k = int(seq.top_k) if seq.top_k is not None else 0
        if 0 < top_k < scores.numel():
            threshold = scores.topk(top_k).values[-1]
            scores = scores.masked_fill(scores < threshold, -torch.inf)
        top_p = float(seq.top_p) if seq.top_p is not None and 0 < seq.top_p < 1 else None
        min_p = float(seq.min_p) if seq.min_p is not None and seq.min_p > 0 else None
        return self._filter_speculative_distribution(scores, scores, None, top_p, min_p)

    def _build_dflash_drafts(self, seq, sample_params, draft_count, hidden, unary, profile):
        drafter = self.model.mtp
        if self._device_sampling(seq):  # drawn by the drafter's own pass with their distributions (a draft the sequence's rules forbid is refused by the acceptance: no rule here)
            selected = drafter.selected_drafts()
            if selected is not None:
                lengths = self.__dict__.setdefault("_draft_full_lengths", {})
                if draft_count not in lengths:
                    lengths[draft_count] = torch.full((), draft_count, dtype=torch.int64, device=hidden.device)
                self._draft_valid_length = lengths[draft_count]
                return selected[:draft_count], drafter.get_cache_length(), drafter.device_drafts()
        tokens, distributions = [], [] if seq.top_k != 1 else None
        previous = seq.last_token
        penalty = 1.0 if sample_params[-1] is None else float(sample_params[-1][0].item())
        processor = self._speculative_logits_processor(seq, True) if hidden.is_cuda else None
        if (hidden.is_cuda and (processor is None or getattr(processor, "_is_token_mask", False))
                and (not seq.predictive_penalty or penalty == 1.0)):
            return self._build_dflash_gpu_chain(seq, draft_count, hidden, unary)
        for index in range(draft_count):
            scores, candidates = drafter.proposal_candidates(hidden[index], (unary.values[index], unary.indices[index]), previous)
            # Process the full logits only for the existing arbitrary grammar,
            # bias and repetition interfaces. Sampling stays on the 16 entries.
            logits = torch.full((drafter.config.vocab_size,), -torch.inf, dtype=scores.dtype, device=scores.device)
            logits.scatter_(0, candidates, scores)
            logits = self._apply_speculative_logit_rules(seq, logits, penalty, tokens, predictive=True)
            scores = logits[candidates]
            if torch.isneginf(scores).all().item():
                break
            if distributions is not None:
                probabilities = self._compact_draft_distribution(seq, scores, sample_params[0][0])
                selected = self._sample_distribution_tensor(probabilities)
                token = int(candidates.gather(0, selected.reshape(1)).item())
                # Verification needs q over the target vocabulary for p-q.
                # Only this final scatter is dense; sorting and RNG are compact.
                full = torch.zeros_like(logits)
                full.scatter_(0, candidates, probabilities)
                distributions.append(full)
            else:
                # Match full-vocabulary argmax's lowest-token-ID tie break.
                winners = candidates.masked_fill(scores != scores.max(), logits.numel())
                token = int(winners.min().item())
            tokens.append(token)
            previous = token
        return tokens, drafter.get_cache_length(), distributions

    def _dflash_gpu_chain(self, seq, hidden, values, ids, anchor, bias, noise):
        tokens, probabilities, valid_prefix = [], [], []
        previous = anchor
        active = torch.ones((), dtype=torch.bool, device=hidden.device)
        vocab = bias.shape[-1]
        for index in range(noise.shape[0]):
            scores, candidates = self.model.mtp.proposal_candidates(hidden[index], (values[index], ids[index]), previous)
            scores = scores + bias[candidates]
            valid = ~torch.isneginf(scores).all()
            active = active & valid
            valid_prefix.append(active)
            # Inactive suffix slots are discarded before target verification.
            # Keep their arithmetic defined while executing a fixed graph.
            scores = torch.where(valid, scores, torch.zeros_like(scores))
            if seq.top_k != 1:
                probs = self._compact_draft_distribution(seq, scores, seq.temperature)
                previous = candidates.gather(0, (probs / noise[index]).argmax().reshape(1))[0]
                full = torch.zeros(vocab, dtype=probs.dtype, device=probs.device)
                full.scatter_(0, candidates, probs)
                probabilities.append(full)
            else:
                previous = candidates.masked_fill(scores != scores.max(), vocab).min()
            tokens.append(previous)
        return torch.stack(tokens), probabilities, torch.stack(valid_prefix).sum()

    def _build_dflash_gpu_chain(self, seq, draft_count, hidden, unary):
        # Evaluate known suppression/thinking masks once for this proposal.
        # Without history penalties or arbitrary Python grammar, the complete
        # dependent candidate chain can run on the GPU. Other processors retain
        # the general sparse path above.
        key = (draft_count, seq.top_k, seq.top_p, seq.min_p, seq.temperature)
        graphs = getattr(self, "_dflash_sampling_graphs", None)
        if graphs is None:
            graphs = self._dflash_sampling_graphs = {}
        state = graphs.get(key)
        values, ids = unary  # the draft rows' best tokens: (head scores, token ids)
        vocab = self.model.mtp.config.vocab_size
        bias = self._get_logits_bias(seq, values)
        processor = self._speculative_logits_processor(seq, True)
        if processor is not None:
            rule_bias = torch.zeros((1, vocab), dtype=values.dtype, device=values.device)
            if bias is not None:
                rule_bias.copy_(bias)
            # Preserve processor-after-bias precedence, including a thinking
            # budget forcing its sole close token over an earlier suppression.
            bias = processor(None, rule_bias)[0]
        if bias is None and seq.top_k == 1 and self._can_batch_dflash_acceptance(seq):
            selected = self.model.mtp.selected_drafts()  # the drafter's pass chose them itself (no logit rule to apply, greedy)
            if selected is not None:
                lengths = self.__dict__.setdefault("_draft_full_lengths", {})
                if draft_count not in lengths:
                    lengths[draft_count] = torch.full((), draft_count, dtype=torch.int64, device=hidden.device)
                self._draft_valid_length = lengths[draft_count]
                return selected[:draft_count], self.model.mtp.get_cache_length(), None
        if state is None:
            if len(graphs) >= 8:
                graphs.pop(next(iter(graphs)))
            inputs = hidden[:draft_count].clone()
            scores, candidates = values[:draft_count].clone(), ids[:draft_count].clone()
            anchor = torch.tensor(seq.last_token, dtype=torch.long, device=hidden.device)
            fixed_bias = torch.zeros(vocab, dtype=values.dtype, device=values.device)
            if bias is not None:
                fixed_bias.copy_(bias.reshape(-1))
            noise = torch.ones((draft_count, self.model.mtp.candidate_selector.top_k), dtype=torch.float32, device=hidden.device)
            self._dflash_gpu_chain(seq, inputs, scores, candidates, anchor, fixed_bias, noise)
            graph = cuda_graphs.Graph(self)
            with torch.cuda.graph(graph, stream=cuda_graphs.capture_stream(torch.cuda.current_device()), capture_error_mode="thread_local"):
                tokens, probabilities, length = self._dflash_gpu_chain(seq, inputs, scores, candidates, anchor, fixed_bias, noise)
            state = (graph, inputs, scores, candidates, anchor, fixed_bias, noise, tokens, probabilities, length)
            graphs[key] = state
        graph, inputs, scores, candidates, anchor, fixed_bias, noise, tokens, probabilities, length = state
        inputs.copy_(hidden[:draft_count])
        scores.copy_(values[:draft_count])
        candidates.copy_(ids[:draft_count])
        anchor.fill_(seq.last_token)
        if bias is None:
            fixed_bias.zero_()
        else:
            fixed_bias.copy_(bias.reshape(-1))
        if seq.top_k != 1:
            noise.exponential_(1, generator=self._sampling_generator).clamp_min_(1e-10)
        graph.replay()
        if self._can_batch_dflash_acceptance(seq):
            self._draft_valid_length = length
            return tokens, self.model.mtp.get_cache_length(), probabilities if seq.top_k != 1 else None
        self._draft_valid_length = None
        count = int(length.item())
        return tokens[:count], self.model.mtp.get_cache_length(), probabilities[:count] if seq.top_k != 1 else None

    def _build_dspine_drafts(self, seq, sample_params, draft_count, table, candidates):
        """DSpine's serial chain over its refinement table: row i reads the table line of the lane chosen on row i-1 (the anchor's on row 0)."""
        penalty = 1.0 if sample_params[-1] is None else float(sample_params[-1][0].item())
        processor = self._speculative_logits_processor(seq, True)
        if (processor is None or getattr(processor, "_is_token_mask", False)) and (not seq.predictive_penalty or penalty == 1.0):
            return self._build_dspine_gpu_chain(seq, draft_count, table, candidates)
        vocabulary = self.model.mtp.config.vocab_size
        tokens, distributions, lane = [], [] if seq.top_k != 1 else None, 0
        for index in range(draft_count):
            logits = torch.full((vocabulary,), -torch.inf, dtype=table.dtype, device=table.device)
            logits.scatter_(0, candidates[index], table[index, lane])
            logits = self._apply_speculative_logit_rules(seq, logits, penalty, tokens, predictive=True)
            scores = logits[candidates[index]]
            if torch.isneginf(scores).all().item():
                break
            if distributions is not None:
                probabilities = self._compact_draft_distribution(seq, scores, sample_params[0][0])
                lane = int(self._sample_distribution_tensor(probabilities).item())
                full = torch.zeros_like(logits)
                full.scatter_(0, candidates[index], probabilities)
                distributions.append(full)
            else:
                lane = int(scores.argmax().item())  # candidates ascend: the lowest token ID among ties
            tokens.append(int(candidates[index, lane].item()))
        return tokens, self.model.mtp.get_cache_length(), distributions

    def _dspine_gpu_chain(self, seq, table, candidates, bias, noise):
        tokens, probabilities, valid_prefix = [], [], []
        lane = torch.zeros((), dtype=torch.long, device=table.device)
        active = torch.ones((), dtype=torch.bool, device=table.device)
        for index in range(noise.shape[0]):
            scores = table[index].index_select(0, lane.reshape(1))[0] + bias[candidates[index]]
            valid = ~torch.isneginf(scores).all()
            active = active & valid
            valid_prefix.append(active)
            scores = torch.where(valid, scores, torch.zeros_like(scores))  # inactive suffix slots are discarded before verification
            if seq.top_k != 1:
                probs = self._compact_draft_distribution(seq, scores, seq.temperature)
                lane = (probs / noise[index]).argmax()  # an exact draw from q (exponential race)
                full = torch.zeros_like(bias)
                full.scatter_(0, candidates[index], probs)
                probabilities.append(full)
            else:
                lane = scores.argmax()
            tokens.append(candidates[index].gather(0, lane.reshape(1))[0])
        return torch.stack(tokens), probabilities, torch.stack(valid_prefix).sum()

    def _build_dspine_gpu_chain(self, seq, draft_count, table, candidates):
        key = (draft_count, seq.top_k, seq.top_p, seq.min_p, seq.temperature)
        graphs = getattr(self, "_dspine_sampling_graphs", None)
        if graphs is None:
            graphs = self._dspine_sampling_graphs = {}
        bias = self._get_logits_bias(seq, table)
        processor = self._speculative_logits_processor(seq, True)
        if processor is not None:
            rule_bias = torch.zeros((1, self.model.mtp.config.vocab_size), dtype=table.dtype, device=table.device)
            if bias is not None:
                rule_bias.copy_(bias)
            bias = processor(None, rule_bias)[0]
        state = graphs.get(key)
        if state is None:
            if len(graphs) >= 8:
                graphs.pop(next(iter(graphs)))
            inputs, ids = table[:draft_count].clone(), candidates[:draft_count].clone()
            fixed_bias = torch.zeros(self.model.mtp.config.vocab_size, dtype=table.dtype, device=table.device)
            if bias is not None:
                fixed_bias.copy_(bias.reshape(-1))
            noise = torch.ones((draft_count, candidates.shape[1]), dtype=torch.float32, device=table.device)
            self._dspine_gpu_chain(seq, inputs, ids, fixed_bias, noise)
            graph = cuda_graphs.Graph(self)
            with torch.cuda.graph(graph, stream=cuda_graphs.capture_stream(torch.cuda.current_device()), capture_error_mode="thread_local"):
                tokens, probabilities, length = self._dspine_gpu_chain(seq, inputs, ids, fixed_bias, noise)
            state = (graph, inputs, ids, fixed_bias, noise, tokens, probabilities, length)
            graphs[key] = state
        graph, inputs, ids, fixed_bias, noise, tokens, probabilities, length = state
        inputs.copy_(table[:draft_count])
        ids.copy_(candidates[:draft_count])
        fixed_bias.zero_() if bias is None else fixed_bias.copy_(bias.reshape(-1))
        if seq.top_k != 1:
            noise.exponential_(1, generator=self._sampling_generator).clamp_min_(1e-10)
        graph.replay()
        if self._can_batch_dflash_acceptance(seq):
            self._draft_valid_length = length
            return tokens, self.model.mtp.get_cache_length(), probabilities if seq.top_k != 1 else None
        self._draft_valid_length = None
        count = int(length.item())
        return tokens[:count], self.model.mtp.get_cache_length(), probabilities[:count] if seq.top_k != 1 else None

    def _sample_verified_block(self, seq, logits, draft_tokens, draft_distributions, sample_params, profile=None):
        from .speculative_sampling import can_batch_acceptance, sample_verified_block
        if self.model.mtp.method == "dspark" and torch.is_tensor(draft_tokens) and logits.is_cuda:
            if can_batch_acceptance(self, seq) and not getattr(self, "_disable_dspark_gpu_acceptance", False):
                return sample_verified_block(self, seq, logits, draft_tokens, draft_distributions, sample_params, profile,
                                             valid_length=self._draft_valid_length, method="dspark")
            # The GPU chain returns a full block; the reference sampler takes its valid prefix.
            count = int(self._draft_valid_length.item())
            return self._sample_verified_block_reference(seq, logits[:count + 1], draft_tokens[:count],
                                                         None if draft_distributions is None else draft_distributions[:count], sample_params, profile)
        if not (torch.is_tensor(draft_tokens) and logits.is_cuda and self._can_batch_dflash_acceptance(seq)):
            return self._sample_verified_block_reference(seq, logits, draft_tokens, draft_distributions, sample_params, profile)
        return sample_verified_block(self, seq, logits, draft_tokens, draft_distributions, sample_params, profile,
                                     valid_length=self._draft_valid_length, method="dspine" if self.model.mtp.method == "dspine" else "dflash")

    def _speculative_tree(self):
        return self.model._block_draft_tree

    def _tree_vars(self):
        """The static buffers of the tree's verification pass (made once, outside any capture, and registered for the MMGP graphs)."""
        state = getattr(self, "_tree_graph_vars", None)
        if state is not None:
            return state
        tree, device = self._speculative_tree(), self._get_runtime_device()
        if self.kv_layout is not None and self.kv_layout.mixed:
            raise RuntimeError("Tree verification reads a Q8 or BF16 KV cache, not a mixed layout.")
        parents, depths, bits, paths, rows = tree.tensors(device)
        chain = self.speculative_graph_vars[2] if not self.enforce_eager else None
        width = chain["block_tables"].shape[1] if chain is not None else (self.config.max_model_len + self.block_size - 1) // self.block_size
        output_size = self.config.hf_config.hidden_size
        state = dict(input_ids=torch.zeros(tree.size, dtype=torch.long, device=device), positions=torch.zeros(tree.size, dtype=torch.long, device=device),
                     slot_mapping=torch.zeros(tree.size, dtype=torch.int32, device=device), cu_seqlens_q=torch.tensor([0, tree.size], dtype=torch.int32, device=device),
                     cu_seqlens_k=torch.zeros(2, dtype=torch.int32, device=device), block_tables=torch.full((1, width), -1, dtype=torch.int32, device=device),
                     outputs=torch.zeros((1, tree.size, output_size), dtype=self.dtype, device=device), parents=parents, depths=depths, bits=bits, paths=paths, rows=rows)
        self._draft_feature_buffer(state, tree.size, register=False)
        self._tree_graph_vars = state
        if self.mmgp_graphs and not self.enforce_eager:
            self._register_graph_state()
        return state

    def _run_tree_pass(self, seq, sample_params):
        """One target pass over the static draft tree (DSpine's lattice): the target's own sampling walked down the tree, the accepted path's
        KV rows and linear-attention states committed, the drafter's context advanced along it."""
        tree, drafter = self._speculative_tree(), self.model.mtp
        if not getattr(self, "_tree_logged", False):
            print(f"[Deepy][{drafter.method}] tree verification active ({tree.size} rows, depth {tree.depth}, the target's sampling walked down the tree).")
            self._tree_logged = True
        self._window_lookup, self._window_confidences = 0, ()
        state = self._tree_vars()
        start_position = len(seq) - 1 + int(getattr(seq, "position_offset", 0) or 0)
        cache_length = drafter.get_cache_length()
        table, candidates = drafter.propose(seq.last_token, start_position, self.model.token_embd, self.model.draft_output)
        tokens = tree.draft(table, candidates)
        tokens[0] = seq.last_token
        current_slot = seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1
        state["input_ids"].copy_(tokens)
        torch.add(state["depths"], start_position, out=state["positions"])
        torch.arange(current_slot, current_slot + tree.size, device=state["slot_mapping"].device, out=state["slot_mapping"])
        state["cu_seqlens_k"][1].fill_(len(seq) + tree.size - 1)
        signature = tuple(seq.block_table)
        if state.get("block_table_signature") != signature:
            state["block_tables"].fill_(-1)
            state["block_tables"][0, :len(signature)].copy_(torch.tensor(signature, dtype=torch.int32))
            state["block_table_signature"] = signature
        max_seqlen_k = self.config.max_model_len if self.mmgp_graphs and not self.enforce_eager else len(seq) + tree.size - 1
        set_context(True, state["cu_seqlens_q"], state["cu_seqlens_k"], tree.size, max_seqlen_k, state["slot_mapping"], None, state["block_tables"], has_previous_state=True,
                    speculative_verify=True, tree_mask=state["bits"], tree_paths=state["paths"], tree_rows=state["rows"])
        if self.mmgp_graphs and not self.enforce_eager:
            self._run_target_stage(state["input_ids"], state["positions"], state["outputs"], self._draft_feature_buffer(state, tree.size))
            hidden_states = state["outputs"]
        else:
            hidden_states = self.model(input_ids=state["input_ids"], positions=state["positions"])
        logits = self.model.output(hidden_states)[0]
        reset_context()
        self.speculative_stats["target_passes"] += 1
        from .speculative_sampling import can_batch_acceptance, sample_verified_tree
        result = sample_verified_tree(self, seq, logits, tokens, tree) if logits.is_cuda and can_batch_acceptance(self, seq) else None
        emitted, nodes = result if result is not None else self._sample_verified_tree_reference(seq, logits, tokens.tolist(), sample_params)
        for depth in range(min(len(nodes) + 1, tree.depth)):
            self.speculative_stats["drafted_by_position"][depth] += 1
        for depth in range(len(nodes)):
            self.speculative_stats["accepted_by_position"][depth] += 1
        self.speculative_stats["drafted"] += min(len(nodes) + 1, tree.depth)
        self.speculative_stats["accepted"] += len(nodes)
        path = self._commit_tree(nodes, current_slot)
        drafter.truncate_cache(cache_length)
        drafter.append_context(self.model._draft_features[:, path], state["positions"][path])
        self._speculative_drafts[seq.seq_id] = {"anchor": torch.full((), emitted[-1], dtype=torch.long, device=logits.device)}
        self.speculative_stats["emitted_tokens"] += len(emitted)
        return [emitted]

    def _commit_tree(self, nodes, current_slot):
        """The accepted path's linear-attention states (replayed) and KV rows (moved to the slots of their positions) committed by one graph
        per path length. Returns the path [anchor, nodes] on the device."""
        count = len(nodes) + 1
        graphs = getattr(self, "_tree_commit_graphs", None)
        if graphs is None:
            graphs = self._tree_commit_graphs = {}
        state = graphs.get(count)
        if state is None:
            device = self._get_runtime_device()
            path, source, target = (torch.zeros(size, dtype=torch.long, device=device) for size in (count, count - 1, count - 1))
            caches = [cache.view(*cache.shape[:2], -1, *cache.shape[4:]) for cache in (self.kv_cache, getattr(self, "kv_cache_scales", None)) if cache is not None]

            def commit():
                for module in self._speculative_replay_modules:
                    module.commit_tree_state(path)
                for flat in caches if count > 1 else ():  # parents precede children: no slot is read after it is written
                    flat[:, :, target] = flat[:, :, source]
            from .speculative_sampling import capture_sampling_graph
            graph, _ = capture_sampling_graph(self, commit)  # captured without a run: the commit moves rows, it must happen once
            state = graphs[count] = (graph, path, source, target)
        graph, path, source, target = state
        path.copy_(torch.tensor([0, *nodes], dtype=torch.long), non_blocking=True)
        if nodes:
            source.copy_(torch.tensor(nodes, dtype=torch.long) + current_slot, non_blocking=True)
            torch.arange(current_slot + 1, current_slot + count, device=target.device, out=target)
        graph.replay()
        return path

    def _sample_verified_tree_reference(self, seq, logits, tokens, sample_params):
        """The tree walked with the established sampler, one visited row at a time (rules that the GPU path cannot batch, ambiguous supports)."""
        tree = self._speculative_tree()
        children = {}
        for node in range(1, tree.size):
            children.setdefault(tree.parents[node], {})[tokens[node]] = node
        stops = set(getattr(seq, "speculative_stop_token_ids", ())) | (set() if seq.ignore_eos else {self.config.eos})
        node, nodes, emitted = 0, [], []
        while True:
            token = self._sample_speculative_target(seq, logits[node], sample_params, emitted)
            emitted.append(token)
            child = children.get(node, {}).get(token)
            if child is None or token in stops:
                break
            nodes.append(child)
            node = child
        if seq.logits_processor_update_state is not None:
            for token in emitted:
                seq.logits_processor_update_state(token)
        return emitted, nodes

    def reset_runtime_state(self):
        super().reset_runtime_state()
        self._dflash_sampling_graphs = {}
        self._dspine_sampling_graphs = {}
        self._tree_graph_vars = None
        self._tree_commit_graphs = None
        self._dspark_sampling_graphs = {}
        self._dspark_chain_pool = None  # its pool goes with its graphs (PyTorch's allocator frees it with the last one)
        self._draft_valid_length = None
        self._ahead_words = self._ahead_gpu = self._ahead_done = None
        self._ahead_side = self._commit_stream = None
        self._draft_full_lengths = {}
        self.model._draft_features = None
