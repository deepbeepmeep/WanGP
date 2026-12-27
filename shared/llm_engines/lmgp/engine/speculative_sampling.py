"""Shared fixed-shape sampling for native MTP and block drafters."""
import os
import time
import torch

from mmgp import cuda_graphs

from .draft_sources import CompactDrafts, PointDrafts
from shared.kernels import lm_parts

_COMPACT = "compact_accept" in os.environ.get("WGP_FN_ENABLE", "").split(",")  # the acceptance on the target's top-k support (compact_acceptance), until validated
try:
    from . import greedy_acceptance
except ImportError:  # no Triton: the PyTorch acceptance
    greedy_acceptance = None
_ALL_MODELS = "accept_all" not in os.environ.get("WGP_FN_DISABLE", "").split(",")  # the acceptance kernels (greedy: Triton; sampled: the LM decoding parts') for every model, not only those on the parts' layers
_GREEDY = greedy_acceptance is not None and "accept" in lm_parts.PARTS  # (of a model on the LM decoding parts) greedy blocks accepted by greedy_acceptance's two kernels, with the LM decoding parts until validated


def bounded_support(seq):
    """Whether fixed-capacity filtering can reproduce the sampler's support."""
    if seq.top_k is None:
        return seq.top_p is not None and 0 < seq.top_p < 1 or seq.min_p is not None and seq.min_p > 0
    return 1 <= seq.top_k <= 128


def can_batch_acceptance(runner, seq):
    processor = seq.logits_processor
    return (runner.use_triton_sampling and not getattr(runner, "enforce_eager", False)
            and bounded_support(seq)
            and (processor is None and seq.logits_processor_update_state is None
                 or callable(getattr(processor, "_speculative_batch_rules", None))))


def capture_sampling_graph(runner, compute):
    """The sampling graphs are captured when a shape or rule first comes up, with the model already filling the VRAM, and replayed one at a time, their retained outputs
    read at once: they share one graph pool, as a pool holds whole 32 MiB chunks however little its graph needs (about 1.4 MiB each, up to 8 + 8 of them)."""
    graph = cuda_graphs.Graph(runner)
    with torch.cuda.graph(graph, pool=runner._sampling_graph_pool, capture_error_mode="thread_local"):
        result = compute()
    runner._sampling_graph_pool = graph.pool()
    return graph, result


def draft_probabilities(runner, seq, logits):
    """Filter native MTP proposals without dynamic candidate extraction."""
    from .dflash_sampling import target_probabilities
    key = ("mtp_draft", logits.device, logits.dtype, logits.numel(),
           seq.top_k, seq.top_p, seq.min_p, seq.temperature)
    graphs = runner._speculative_sampling_graphs
    state = graphs.pop(key, None)
    if state is None:
        if len(graphs) >= 8:
            graphs.pop(next(iter(graphs)))
        values = logits[None].clone()
        top_k = None if seq.top_k is None else min(seq.top_k, logits.numel())
        target_probabilities(values, top_k, seq.top_p, seq.min_p, seq.temperature)
        graph, (probabilities, _) = capture_sampling_graph(runner, lambda: target_probabilities(values, top_k, seq.top_p, seq.min_p, seq.temperature))
        state = graph, values, probabilities
    graphs[key] = state
    graph, values, probabilities = state
    values.copy_(logits[None])
    graph.replay()
    # Proposal support/tie order may differ from the target: rejection uses
    # this exact normalized q. Each draft retains its own copy until verified.
    return probabilities[0].clone()


def _block_error(values, n, vocab, stats):
    """The bonus token is emitted, never visited as a draft. Check the protocol independently of statistics storage."""
    if len(values) < 5:
        return "short readback"
    count, accepted, visited, fallback, length = values[:5]
    if not (0 <= accepted <= visited <= length <= n and visited == min(length, count) and fallback in (0, 1)
            and 1 <= count <= min(length + 1, len(values) - 5) and accepted <= count <= accepted + 1):
        return "invalid block counts"
    if not fallback and any(token < 0 or token >= vocab for token in values[5:5 + count]):
        return "invalid token"
    # The reference sampler may visit and accept the entire prefix.
    if ((length if fallback else visited) > len(stats["drafted_by_position"])
            or (length if fallback else accepted) > len(stats["accepted_by_position"])):
        return "insufficient statistics capacity"


def _recover_block(runner, seq, logits, sample_params, error, method, header, n, profile=None):
    from tqdm import tqdm
    if getattr(runner, "_last_block_error", None) != error:
        runner._last_block_error = error
        stats = runner.speculative_stats
        tqdm.write(f"[Deepy][{method}] {error} (count, accepted, visited, fallback, length={header}, drafts={n}, "
                   f"counter sizes={len(stats['drafted_by_position'])}/{len(stats['accepted_by_position'])}). Using the target token.")
    # Row zero was verified without conditioning on a draft. Commit just that row, even for device-only proposals.
    token = runner._sample_speculative_target(seq, logits[0].clone(), sample_params, [], profile=profile)
    return [token], 0


def sample_verified_block(runner, seq, logits, draft_tokens, draft_distributions, sample_params, profile=None, *, valid_length=None, method="mtp"):
    """Accept on GPU; retain the reference sampler for ambiguous target support."""
    self = runner
    from .dflash_sampling import apply_rules, target_probabilities, accept_block
    started = time.perf_counter()
    if profile is not None:
        profile["slot"]["events"][5].record(torch.cuda.current_stream())
    n, vocab = draft_tokens.numel(), logits.shape[-1]
    processor = seq.logits_processor
    rules = processor._speculative_batch_rules() if processor is not None else {
        "suppressed": (), "thinking_stops": (), "thinking": (-1, 0, 0)}
    stop_ids = set(getattr(seq, "speculative_stop_token_ids", ()))
    if not seq.ignore_eos:
        stop_ids.add(self.config.eos)
    penalty = float(seq.repetition_penalty or 1.)
    if penalty != 1 and self._sync_repetition_token_cache(seq)["span"] != (False, False, False):
        penalty = 1.  # inside code, quotes or backticks: copied text, not repetition (drafted tokens of the block are approximated as outside)
    exempt = seq.repetition_exempt_ids if penalty != 1 else None
    compact = isinstance(draft_distributions, CompactDrafts)
    if _COMPACT:  # Triton kernels
        from . import compact_acceptance
    support = _COMPACT and seq.top_k != 1 and compact_acceptance.supported(seq, logits)
    greedy = _GREEDY and (getattr(self.model, "_lm_engine_parts", False) or _ALL_MODELS) and seq.top_k == 1 and penalty == 1 and greedy_acceptance.supported(logits, draft_tokens)  # the rules and the acceptance in two kernels
    from . import device_acceptance
    # greedy with a repetition penalty (a compaction, a vision answer), float32 rows: the penalty by the rules kernel (the PyTorch arithmetic bit for bit), then the greedy kernels
    penalized = (_GREEDY and _ALL_MODELS and seq.top_k == 1 and penalty != 1 and logits.dtype == torch.float32 and n <= device_acceptance.MAX_DRAFTS
                 and greedy_acceptance.supported(logits, draft_tokens))
    device = isinstance(draft_distributions, device_acceptance.DeviceDrafts)  # drafts drawn by the drafter's own pass: the acceptance of the LM decoding parts
    if device and logits.dtype != torch.float32:
        raise RuntimeError("Drafts drawn on the LM decoding parts need float32 verification logits")
    # any other model's sampled block on the same acceptance, its drafter's dense distributions packed on the device (a block of fixed drafts: the PyTorch acceptance)
    dense = _ALL_MODELS and not device and seq.top_k != 1 and draft_distributions is not None and n <= device_acceptance.MAX_DRAFTS and device_acceptance.kernels_supported(seq, logits)
    key = (n, vocab, logits.dtype, seq.top_k, seq.top_p, seq.min_p, seq.temperature, penalty, exempt,
           tuple(rules["suppressed"]), tuple(rules["thinking_stops"]), tuple(sorted(stop_ids)), compact, support, greedy, draft_tokens.dtype,
           draft_distributions.distributions.data_ptr() if device else None, dense, penalized)
    graphs = getattr(self, "_speculative_acceptance_graphs", None)
    if graphs is None:
        graphs = self._speculative_acceptance_graphs = {}
    state = graphs.pop(key, None)
    if state is None:
        # Confidence exits and KV page boundaries can exercise every supported
        # draft length in one request, for the drafter's drafts and for those
        # copied from the text. Keep those shapes resident, or short blocks
        # repeatedly evict and recapture the common full block.
        if len(graphs) >= 16:
            graphs.pop(next(iter(graphs)))
        def mask(ids):
            value = torch.zeros(vocab, dtype=torch.bool, device=logits.device)
            valid = [int(i) for i in ids if 0 <= int(i) < vocab]
            if valid:
                value.index_fill_(0, torch.tensor(valid, device=logits.device), True)
            return value
        from mmgp import allocator
        with allocator.pool_allocations(self._state_pool):  # its fixed inputs with the sequence state: out of VRAM while the runtime is suspended
            state = dict(logits=logits.clone(), drafts=draft_tokens.clone(),
                         q=draft_distributions.chain.q[:n] if compact else None if device else torch.zeros((n, vocab), dtype=torch.float32, device=logits.device),
                         length=torch.full((), n, dtype=torch.int64, device=logits.device),
                         history=mask(()), bias=torch.zeros_like(logits[0]),
                         suppressed=mask(rules["suppressed"]), thinking_stops=mask(rules["thinking_stops"]),
                         thinking=torch.tensor(rules["thinking"], dtype=torch.int64, device=logits.device),
                         stops=mask(stop_ids), uniforms=torch.ones(n, device=logits.device),
                         noise=torch.ones(vocab, device=logits.device), exempt=None if exempt is None else mask(exempt))
            if penalized:
                state.update(zero_bias=torch.zeros(vocab, dtype=torch.float32, device=logits.device), no_tokens=mask(()), no_thinking=torch.tensor((-1, 0, 0), dtype=torch.int64, device=logits.device),
                             drafts32=torch.zeros(n, dtype=torch.int32, device=logits.device))
            if device or dense:
                state.update(device_acceptance.buffers(state["logits"], draft_tokens, dense))
                device_acceptance.prepare(self, seq, state, draft_distributions if device else None)
        def compute():
            if device:
                return device_acceptance.accept(state, draft_distributions, penalty, state["exempt"])
            if dense:
                return device_acceptance.accept_dense(state, penalty, state["exempt"])
            if penalized:
                device_acceptance.penalize(state, penalty, state["exempt"])
            if greedy or penalized:
                return greedy_acceptance.accept(state["logits"], state["drafts"], state["bias"], state["suppressed"], state["thinking_stops"], state["thinking"], state["length"], state["stops"])
            if support:
                ids, probabilities, unsafe = compact_acceptance.target_probabilities(state["logits"], state["drafts"], state["history"], state["bias"], state["suppressed"], state["thinking_stops"],
                                                                                     state["thinking"], penalty, state["exempt"], min(seq.top_k, vocab), seq.top_p, seq.min_p, seq.temperature)
                return compact_acceptance.accept_block(ids, probabilities, unsafe, state["drafts"], state["q"], state["length"], state["uniforms"], state["noise"], state["stops"])
            scores = apply_rules(state["logits"], state["drafts"], state["history"], state["bias"],
                                 state["suppressed"], state["thinking_stops"], state["thinking"], penalty, state["exempt"])
            if seq.top_k == 1:
                probabilities = scores
                unsafe = torch.zeros(n + 1, dtype=torch.bool, device=logits.device)
            else:
                probabilities, unsafe = target_probabilities(scores, None if seq.top_k is None else min(seq.top_k, vocab), seq.top_p, seq.min_p, seq.temperature)
            return accept_block(probabilities, unsafe, state["drafts"], state["q"], state["length"],
                                state["uniforms"], state["noise"], state["stops"], greedy=seq.top_k == 1)
        compute()
        graph, packed = capture_sampling_graph(self, compute)
        state.update(graph=graph, packed=packed)
    graphs[key] = state
    state["logits"].copy_(logits)
    state["drafts"].copy_(draft_tokens)
    state["length"].fill_(n) if valid_length is None else state["length"].copy_(valid_length)
    if dense:
        device_acceptance.prepare(self, seq, state, None)
    if device:
        device_acceptance.prepare(self, seq, state, draft_distributions)
    elif compact:
        draft_distributions.load()
    elif isinstance(draft_distributions, PointDrafts):
        draft_distributions.fill(state["q"])
    elif draft_distributions is not None:
        if all(q.numel() == vocab for q in draft_distributions):
            torch.stack(draft_distributions, out=state["q"])
        else:
            # Native MTP may predict only the first vocabulary rows. Clear the
            # reused suffix, including when a thinking rule expanded a prior q.
            state["q"].zero_()
            for i, q in enumerate(draft_distributions):
                state["q"][i, :q.numel()].copy_(q)
    state["history"].zero_()
    if penalty != 1:
        history = self._sync_repetition_token_cache(seq)["token_ids"]
        if history:
            ids = torch.tensor(history, dtype=torch.int64, device="cpu").to(logits.device, non_blocking=True)
            state["history"].index_fill_(0, ids, True)
    bias = self._get_logits_bias(seq, logits)
    state["bias"].zero_() if bias is None else state["bias"].copy_(bias.reshape(-1))
    for i, value in enumerate(rules["thinking"]):
        state["thinking"][i].fill_(value)
    if seq.top_k != 1 and not device and not dense:  # (the parts' draws are counter-based: keyed by the sequence's seed and the position)
        state["uniforms"].uniform_(generator=self._sampling_generator)
        state["noise"].exponential_(1, generator=self._sampling_generator).clamp_min_(1e-10)
    state["graph"].replay()
    # The sole D2H boundary: scheduling/streaming and GDN commit need the
    # completed block, never an intermediate draft or acceptance decision.
    read = getattr(self, "_read_verified_block", None)
    packed = state["packed"]
    values = None if read is None else read(packed)
    mapped = values is not None
    if not mapped:
        values = packed.tolist()
    error = _block_error(values, n, vocab, self.speculative_stats)
    if error:
        if mapped and packed.tolist() != values:
            error = "inconsistent mapped readback"
        recovered = _recover_block(self, seq, logits, sample_params, error, method, values[:5], n, profile)
        self._mark_mtp_stage_profile(profile, 6, "sampling", started)
        return recovered
    count, accepted, visited, fallback, valid_length, *tokens = values
    if fallback:
        counter = f"_{method}_acceptance_fallbacks"
        setattr(self, counter, getattr(self, counter, 0) + 1)
        return self._sample_verified_block_reference(seq, logits[:valid_length + 1], draft_tokens[:valid_length],
            None if draft_distributions is None else draft_distributions[:valid_length], sample_params, profile)
    if mapped:
        self._launch_ahead(count, tokens[count - 1])
    counter = f"_{method}_gpu_acceptance_rounds"
    rounds = getattr(self, counter, 0) + 1
    setattr(self, counter, rounds)
    if rounds == 1:
        label = {"mtp": "MTP", "dflash": "DFlash2", "dspark": "DSpark", "dspine": "DSpine"}[method]
        print(f"[Deepy][{label}] GPU block acceptance active (one completed-block readback).")
    emitted = tokens[:count]
    for i in range(visited):
        self.speculative_stats["drafted_by_position"][i] += 1
    for i in range(accepted):
        self.speculative_stats["accepted_by_position"][i] += 1
    self.speculative_stats["drafted"] += visited
    self.speculative_stats["accepted"] += accepted
    if seq.logits_processor_update_state is not None:
        for token in emitted:
            seq.logits_processor_update_state(token)
    self._mark_mtp_stage_profile(profile, 6, "sampling", started)
    return emitted, accepted



def sample_verified_tree(runner, seq, logits, tokens, tree):
    """Tree acceptance on GPU (draft_tree.accept_tree): the target's own sampling at each visited node, under the rules of the path that
    leads there. Returns (emitted tokens, accepted nodes in order), or None when a row of the tree has an ambiguous nucleus support: the
    caller then walks the tree with the reference sampler."""
    self = runner
    from .dflash_sampling import target_probabilities
    from .draft_tree import accept_tree, apply_tree_rules
    count, vocab = tree.size, logits.shape[-1]
    processor = seq.logits_processor
    rules = processor._speculative_batch_rules() if processor is not None else {"suppressed": (), "thinking_stops": (), "thinking": (-1, 0, 0)}
    stop_ids = set(getattr(seq, "speculative_stop_token_ids", ()))
    if not seq.ignore_eos:
        stop_ids.add(self.config.eos)
    penalty = float(seq.repetition_penalty or 1.)
    if penalty != 1 and self._sync_repetition_token_cache(seq)["span"] != (False, False, False):
        penalty = 1.  # inside code, quotes or backticks: copied text, not repetition
    exempt = seq.repetition_exempt_ids if penalty != 1 else None
    key = ("tree", count, vocab, logits.dtype, seq.top_k, seq.top_p, seq.min_p, seq.temperature, penalty, exempt,
           tuple(rules["suppressed"]), tuple(rules["thinking_stops"]), tuple(sorted(stop_ids)))
    graphs = getattr(self, "_speculative_acceptance_graphs", None)
    if graphs is None:
        graphs = self._speculative_acceptance_graphs = {}
    state = graphs.pop(key, None)
    if state is None:
        if len(graphs) >= 8:
            graphs.pop(next(iter(graphs)))

        def mask(ids):
            value = torch.zeros(vocab, dtype=torch.bool, device=logits.device)
            valid = [int(i) for i in ids if 0 <= int(i) < vocab]
            if valid:
                value.index_fill_(0, torch.tensor(valid, device=logits.device), True)
            return value
        parents, depths, _, _, _ = tree.tensors(logits.device)
        ancestors = torch.tensor([[node in line for node in range(count)] for line in tree.lineage], dtype=torch.bool, device=logits.device)
        state = dict(logits=logits.clone(), tokens=tokens.clone(), parents=parents, depths=depths, ancestors=ancestors,
                     history=mask(()), bias=torch.zeros_like(logits[0]), suppressed=mask(rules["suppressed"]), thinking_stops=mask(rules["thinking_stops"]),
                     thinking=torch.tensor(rules["thinking"], dtype=torch.int64, device=logits.device), stops=mask(stop_ids),
                     noise=torch.ones((count, vocab), device=logits.device), exempt=None if exempt is None else mask(exempt))

        def compute():
            scores = apply_tree_rules(state["logits"], state["tokens"], state["ancestors"], state["depths"], state["history"], state["bias"],
                                      state["suppressed"], state["thinking_stops"], state["thinking"], penalty, state["exempt"])
            if seq.top_k == 1:
                probabilities, unsafe = scores, torch.zeros(count, dtype=torch.bool, device=logits.device)
            else:
                probabilities, unsafe = target_probabilities(scores, None if seq.top_k is None else min(seq.top_k, vocab), seq.top_p, seq.min_p, seq.temperature)
            return accept_tree(probabilities, unsafe, state["tokens"], state["parents"], state["noise"], state["stops"], tree.depth, greedy=seq.top_k == 1)
        compute()
        graph, packed = capture_sampling_graph(self, compute)
        state.update(graph=graph, packed=packed)
    graphs[key] = state
    state["logits"].copy_(logits)
    state["tokens"].copy_(tokens)
    state["history"].zero_()
    if penalty != 1:
        history = self._sync_repetition_token_cache(seq)["token_ids"]
        if history:
            state["history"].index_fill_(0, torch.tensor(history, dtype=torch.int64, device="cpu").to(logits.device, non_blocking=True), True)
    bias = self._get_logits_bias(seq, logits)
    state["bias"].zero_() if bias is None else state["bias"].copy_(bias.reshape(-1))
    for i, value in enumerate(rules["thinking"]):
        state["thinking"][i].fill_(value)
    if seq.top_k != 1:
        state["noise"].exponential_(1, generator=self._sampling_generator).clamp_min_(1e-10)
    state["graph"].replay()
    packed = state["packed"].tolist()  # the sole D2H boundary of the tree's acceptance
    emitted_count, accepted, fallback = packed[:3]
    if fallback:
        return None
    nodes = packed[3:3 + tree.depth][:accepted]
    emitted = packed[3 + tree.depth:][:emitted_count]
    if seq.logits_processor_update_state is not None:
        for token in emitted:
            seq.logits_processor_update_state(token)
    return emitted, nodes
