# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""openai-whisper's model with the token step of its text decoder recorded in a CUDA graph.

A token takes 3 ms of GPU work in 600 to 800 small kernels, and 50 to 60 ms to launch them one by one from Python. The step keeps the keys and
values of the text at fixed addresses, so that one recording serves every token."""
from functools import partial

import torch
import whisper
from mmgp import allocator, cuda_graphs, runtime
from torch.nn.functional import scaled_dot_product_attention

from shared.kernels import int8_backend

STEPPED_PROMPT = 8  # a prompt up to this many tokens goes through the token step; a longer one (the text before) runs in one eager pass


class _AudioEncoder(whisper.model.AudioEncoder):
    heard = None  # the last sound and its features: openai-whisper asks for them again for the word times and at another temperature

    def forward(self, x):
        if self.heard is None or self.heard[0].data_ptr() != x.data_ptr() or self.heard[0].shape != x.shape:
            self.heard = None
            self.heard = x, super().forward(x)
        return self.heard[1]


class _TextDecoder(whisper.model.TextDecoder):
    """Its token step runs in a CUDA graph when it belongs to an MMGP offload object that has them (cudaGraphs), eagerly otherwise. The keys and
    values it reads leave VRAM while nothing reads them (rest), their addresses kept for the graph."""
    memory = None  # while it writes: the keys and values of the text and of the sound, [2, layers, 1, heads, tokens, size] each, the positions of the text, the step's token and its position

    def _steps(self, tokens, features):
        return (tokens.is_cuda and len(tokens) == len(features) == 1 and features.dtype == torch.float16 and int8_backend.wgp_enabled()
                and runtime.weights_resident(self))

    def _split(self, x):
        return x.unflatten(-1, (self.blocks[0].attn.n_head, -1)).transpose(1, 2)

    def listen(self, features):
        """The sound that the next tokens describe."""
        layers, (length, width), sounds = len(self.blocks), self.positional_embedding.shape, features.shape[1]
        sizes = [2 * layers * width * tokens for tokens in (length, sounds)]
        shapes = [((sum(sizes),), features.dtype), ((length,), torch.long), ((1, 1), torch.long), ((1,), torch.long)]
        memory, positions, *inputs = cuda_graphs.state_tensors(self, "voice", shapes, features.device)
        text, audio = (part.view(2, layers, 1, self.blocks[0].attn.n_head, tokens, -1) for part, tokens in zip(memory.split(sizes), (length, sounds)))
        self.memory = text, audio, positions, *inputs
        torch.arange(length, out=positions)
        text.zero_()  # (the attention reads the tokens to come too, masked: what the memory held before could be no number)
        for i, block in enumerate(self.blocks):
            # (forward: the hooks openai-whisper puts on these layers would gather its own keys and values)
            audio[0, i].copy_(self._split(block.cross_attn.key.forward(features)))
            audio[1, i].copy_(self._split(block.cross_attn.value.forward(features)))

    def rest(self, *_):
        """Until the next listen (without the MMGP allocator their VRAM could only go with the graph)."""
        if self.memory is not None and allocator.active == "vmm":
            self.memory = None
            cuda_graphs.park_state(self)

    def _write(self, tokens, positions):
        """The hidden states of new tokens."""
        text, audio, written, *_ = self.memory
        x = (self.token_embedding(tokens) + self.positional_embedding[positions]).to(text.dtype)
        seen = (written <= positions[:, None])[None, None]
        for block, keys, values, audio_keys, audio_values in zip(self.blocks, *text.unbind(), *audio.unbind()):
            attention, y = block.attn, block.attn_ln(x)
            keys.index_copy_(2, positions, self._split(attention.key.forward(y)))
            values.index_copy_(2, positions, self._split(attention.value.forward(y)))
            y = scaled_dot_product_attention(self._split(attention.query(y)), keys, values, attn_mask=seen)
            x = x + attention.out(y.transpose(1, 2).flatten(2))
            attention, y = block.cross_attn, block.cross_attn_ln(x)
            y = scaled_dot_product_attention(self._split(attention.query(y)), audio_keys, audio_values)
            x = x + attention.out(y.transpose(1, 2).flatten(2))
            x = x + block.mlp(block.mlp_ln(x))
        return self.ln(x)

    def step(self, tokens, start):
        """The same, the first token at position start."""
        count, (*_, positions, token, position) = tokens.shape[1], self.memory
        if count > STEPPED_PROMPT:
            return self._write(tokens, positions[start:start + count])
        states = []
        with cuda_graphs.scope(gated=False):  # (no gate concerns it: its attention is PyTorch's)
            for i in range(count):
                token.copy_(tokens[:, i:i + 1])
                position.copy_(positions[start + i:start + i + 1])
                states.append(cuda_graphs.run(self, token, position, method="_write", enabled=runtime.weights_resident(self)).clone())
        return torch.cat(states, 1)

    def forward(self, x, xa, kv_cache=None):
        first = not kv_cache
        if first and not ((kv_cache is not None or x.shape[1] == 1) and self._steps(x, xa)) or not first and self not in kv_cache:
            return super().forward(x, xa, kv_cache=kv_cache)
        # (inference tensors could not be updated by a later caller outside inference mode)
        with torch.inference_mode(False), torch.no_grad():
            if first:  # a new window of the recording; without a cache, the one token that asks for the language
                self.listen(xa)
            start = 0 if first else kv_cache[self]
            if kv_cache is not None:
                kv_cache[self] = start + x.shape[1]
            x = self.step(x, start)
            return (x @ self.token_embedding.weight.to(x.dtype).T).float()


def _alignment_scores(heads, module, inputs, outputs):
    """A layer's attention output without the scores (FP32) of the heads that the word times do not read."""
    out, scores = outputs
    if scores is None or len(heads) > 1:
        return None
    return out, scores[:, heads].expand_as(scores) if heads else scores.new_empty(1, 0)


class Whisper(whisper.model.Whisper):
    _offload_base_modules = "encoder.conv1", "encoder.conv2"  # (small: MMGP moves the layers only)
    kept = False  # whoever keeps it for the next transcriptions keeps its token step too, and forgets it at the end (cuda_graphs.forget_state)

    def __init__(self, dims):
        super().__init__(dims)
        self.encoder.__class__, self.decoder.__class__ = _AudioEncoder, _TextDecoder
        runtime.restore_towers(self, "encoder.blocks", "decoder.blocks")  # (loaded again, its first layers run while the others arrive; listen calls each one before the graph of them all)
        self.encoder.register_forward_pre_hook(self.decoder.rest)  # (another window, or the word times of this one)

    def forward(self, mel, tokens):
        """The word times: openai-whisper gathers the scores of every layer, then reads those of a few heads."""
        pairs = self.alignment_heads.indices().T.tolist()
        hooks = [block.cross_attn.register_forward_hook(partial(_alignment_scores, [head for layer, head in pairs if layer == i]), prepend=True)
                 for i, block in enumerate(self.decoder.blocks)]
        try:
            return super().forward(mel, tokens)
        finally:
            for hook in hooks:
                hook.remove()

    def transcribe(self, audio, **options):
        try:
            return super().transcribe(audio, **options)
        finally:
            self.encoder.heard = None
            self.decoder.memory = None
            (cuda_graphs.park_state if self.kept else cuda_graphs.forget_state)(self.decoder)
