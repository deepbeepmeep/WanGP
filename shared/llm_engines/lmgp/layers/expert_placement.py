# Copyright (c) 2026 DeepBeepMeep - WanGP Community License 2.0 (see LICENSE.txt)
"""Placement of the routed experts of an MoE model of the LM engine, shared by its models (Flash-Next, Inkling 2).

- First placement: the expert_priority of each bank (MMGP keeps the highest in VRAM first) from a usage corpus, a JSON file
  {"counts": [[evaluations of each expert] per layer]} measured on representative text with the model's eager core. The priority is the
  evaluations per token per byte (an expert in VRAM saves about the same CPU time whatever its format), comparable across the layers.
  Decoding then follows the routing of the text where the model sets _lm_engine_adaptive_experts (mmgp elastic residency).
- Prompt chunks (prompt_chunk). With every expert in VRAM, passes of about PASS_TOKENS tokens that fit in the free VRAM, so that no
  expert leaves it. With experts out of VRAM, which stream through a ring at each pass (mmgp.expert_stream), the longest chunk whose
  pass fits in the VRAM left and in half of what the experts may lend: longer chunks read each streamed expert once for more tokens."""
import json

import torch


def load_usage(path):
    """The usage counts of a model's experts, [layers, experts] float64."""
    with open(path, encoding="utf-8") as reader:
        return torch.tensor(json.load(reader)["counts"], dtype=torch.float64)


def set_expert_priorities(banks, usage, tokens=None):
    """The expert_priority of each bank from its layer's counts: per token of the corpus when tokens (the corpus' tokens) is given, else
    per share of its layer's evaluations (a model whose every layer runs once per token)."""
    for bank, counts in zip(banks, usage):
        bank.expert_priority = ((counts + 1) / ((counts + 1).sum() if tokens is None else tokens) * (2 << 20) / bank.expert_nbytes).tolist()


PASS_TOKENS = 8192  # every expert in VRAM: a pass of more tokens reads them no faster and takes more VRAM (Qwen4 on an RTX 5090, 40K tokens: 3.43 s by passes of 4,096, 3.30 by 8,192, 3.35 by 16,384; 12K tokens: 1.38 s by 1,024, 1.06 by 2,048)
SHARED_PASS_TOKENS = 4096  # the same on a GPU that shares the system's memory (Qwen4 on an RTX Spark, 12.4K tokens: 4.61-4.65 s by passes of 4,096, 4.82-4.91 by two of 6.2K)


def prompt_chunk(model, tokens, chunks, bytes_per_token, margin):
    """The tokens of a prompt read together, between the shortest and the longest of chunks (longest first); bytes_per_token: VRAM of a prompt pass per token beside
    the ring of its streamed experts, margin: left free beside it.
    - Every expert in VRAM and room for a pass of the shortest chunk: the prompt in equal passes of about PASS_TOKENS tokens (SHARED_PASS_TOKENS on a GPU that
      shares the system's memory), more of them where the free VRAM is short, so that no expert leaves. Borrowing the experts' VRAM for a longer pass loses: they
      stream during the pass and come back only by the rounds of the decoding that follows (a 40K prompt with 7 GiB free: 3.3 s by passes of 8K, 6.4 s in one
      pass that made half the experts leave and slowed what followed).
    - Experts out of VRAM: each pass reads all of them once through its ring, so the whole prompt if its pass fits in the free VRAM with half the VRAM the experts
      may lend, or else the longest chunk that does."""
    from mmgp import expert_stream, memory_pressure, runtime
    free = runtime.free_vram() - margin
    if not runtime.streamed_experts(model) and chunks[-1] * bytes_per_token <= free - memory_pressure.HEADROOM:
        most = int(free - memory_pressure.HEADROOM) // int(bytes_per_token)  # tokens of a pass that fits
        passes = max(round(tokens / (SHARED_PASS_TOKENS if runtime.shared_memory() else PASS_TOKENS)), -(-tokens // most), 1)
        return max(-(-tokens // passes), chunks[-1])
    room = free + runtime.lendable_experts(model) // 2 - expert_stream.REGION_BYTES * expert_stream.MIN_RING_REGIONS
    if tokens * bytes_per_token <= room:
        return max(tokens, chunks[-1])
    return next((chunk for chunk in chunks if chunk * bytes_per_token <= room), chunks[-1])
