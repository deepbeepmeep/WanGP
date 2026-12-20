# Adapted from Zyphra/ZONOS3-Mini (model/src/zonos3/tts/sampler.py, reference/synth.py), commit 9fd14e51.
# End-of-speech bias adapted from model/src/zonos3/tts/laci.py.
# Copyright (c) 2026 Zyphra, Inc. MIT License, see LICENSE_ZONOS3.
"""Sampling of one frame of ZONOS3 codes: every codebook from its own logits, with the released defaults (temperature 0.75, top-k 80,
top-p 0.69, repetition penalty 2.4 over the last 96 generated frames of the first 6 codebooks). Audio padding is never sampled; of
the special ids only the end-of-audio id is allowed. Draws use a generator seeded per take, as the reference does."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F


class TextCompletion:
    """Streaming adaptation of ZONOS3's LACI stop boost. Use sustained attention to text EOS
    instead of estimating how long the final group of tokens (often just punctuation) takes.
    No forced stop. An isolated glance at EOS, or a pause within the text, resets the count
    as soon as the model returns to the words.
    """
    DELAY = 6  # rows from the first sustained EOS reading to the first biased draw
    BOOST = 3.0

    def __init__(self, length):
        self.last = length - 1  # text positions include BOS and EOS
        self.since = None
        self.biased = False

    def observe(self, step, position):
        if not step or position != self.last:  # prefill has no alignment readout
            self.since = None
        elif self.since is None:
            self.since = step

    def prepare(self, step, token, sampler):
        """Queue the next draw before this step's readout reaches the CPU. The current token
        can already be EOA. Don't bias the delayed codebooks completing the last spoken frames.
        """
        boost = self.since is not None and step + 1 >= self.since + self.DELAY
        if boost != self.biased:
            sampler.stop_bias.fill_(self.BOOST if boost else 0.0)
            self.biased = boost
        if boost:
            sampler.stop_bias.masked_fill_((token == sampler.eoa_id).any(), 0.0)


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.75
    top_k: int = 80
    top_p: float = 0.69
    min_p: float = 0.0
    repetition_penalty: float = 2.4
    repetition_window: int = 96
    repetition_codebooks: int = 6

    def clamped(self, codebook_size, n_codebooks):
        return Sampling(max(float(self.temperature), 1e-6), int(self.top_k) if int(self.top_k) >= 1 else codebook_size, min(max(float(self.top_p), 0.0), 1.0),
                        max(float(self.min_p), 0.0), max(float(self.repetition_penalty), 1.0), max(int(self.repetition_window), 0),
                        n_codebooks if int(self.repetition_codebooks) < 0 else min(max(int(self.repetition_codebooks), 0), n_codebooks))


class FrameSampler:
    def __init__(self, sampling, *, n_codebooks, codebook_size, audio_pad_id, eoa_id, device, seed):
        self.s = sampling.clamped(codebook_size, n_codebooks)
        self.n_codebooks, self.codebook_size, self.pad = n_codebooks, codebook_size, audio_pad_id
        vocab = audio_pad_id + 1
        ids = torch.arange(vocab, device=device)
        self.invalid = ((ids == audio_pad_id) | ((ids >= codebook_size) & (ids != eoa_id)))[None]
        self.penalized = (torch.arange(n_codebooks, device=device) < self.s.repetition_codebooks)[:, None]
        self.eoa_id = eoa_id
        # A tensor input, so switching on the bias or starting a fresh take reuses the same graph.
        self.stop_bias = torch.zeros(1, device=device, dtype=torch.float32)
        self.generator = torch.Generator(device=device).manual_seed(int(seed))

    def __call__(self, logits, recent, *, anchor_start=False):
        """logits [n_codebooks, vocab]; recent [rows, n_codebooks]: the last generated frames the repetition penalty looks at."""
        probs = self.probabilities(logits, *self.filters(recent))
        token = self.draw(probs)
        if anchor_start and len(recent) == 0:
            # With START and no audio prefix, the first coarse code is the entire acoustic context.
            # Anchor it at the mode. Keep the normal draw above so later rows use the same RNG stream.
            token[0] = probs[0].argmax()
        return token

    def filters(self, recent):
        return recent, self.s, self.invalid, self.penalized, self.codebook_size, self.eoa_id, self.stop_bias

    @staticmethod
    def prepare(logits, recent, s, invalid, penalized, codebook_size, eoa_id, stop_bias):
        logits = logits.float().masked_fill(invalid, float("-inf"))
        logits[:, eoa_id].add_(stop_bias)
        if len(recent) and s.repetition_window > 0 and s.repetition_penalty > 1.0 and s.repetition_codebooks > 0:
            recent = recent[-s.repetition_window:].T.long()
            valid = (recent >= 0) & (recent < codebook_size) & penalized
            counts = torch.zeros(logits.shape, dtype=torch.int32, device=logits.device).scatter_add_(-1, recent.clamp(0, logits.shape[-1] - 1), valid.int())
            logits = torch.where(counts > 0, torch.where(logits > 0, logits / s.repetition_penalty, logits * s.repetition_penalty), logits)
        return logits / s.temperature

    @staticmethod
    def probabilities(logits, recent, s, invalid, penalized, codebook_size, eoa_id, stop_bias, *, fused=None):
        """Deterministic part of a draw, also used at the end of the single-row CUDA graph."""
        prepare = fused.sampling_logits if fused is not None else FrameSampler.prepare
        logits = prepare(logits, recent, s, invalid, penalized, codebook_size, eoa_id, stop_bias)
        if 0 < s.top_k < logits.shape[-1]:
            logits = logits.masked_fill(logits < torch.topk(logits, s.top_k, dim=-1).values[..., -1:], float("-inf"))
        probs = F.softmax(logits, dim=-1)
        if 0.0 < s.top_p < 1.0:
            if fused is not None and s.min_p == 0.0:
                return fused.nucleus(probs, s.top_p)
            ordered, order = torch.sort(probs, dim=-1, descending=True)
            ordered = ordered.masked_fill(ordered.cumsum(-1) - ordered > s.top_p, 0.0)
            probs = probs.scatter(-1, order, ordered)
            probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-8)
        if s.min_p > 0.0:
            probs = probs.masked_fill(probs < s.min_p * probs.max(-1, keepdim=True).values, 0.0)
            probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-8)
        # a row emptied by the filters falls back to its best logit
        greedy = F.one_hot(logits.argmax(-1), probs.shape[-1]).to(probs.dtype)
        return torch.where((probs.sum(-1) <= 0)[:, None], greedy, probs)

    def draw(self, probs):
        # The generator belongs to this take. Graph warmup, capture and rebuild must never advance it.
        return torch.multinomial(probs, 1, generator=self.generator)[:, 0]
