# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. Ported from Hugging Face Transformers 5.13 (models/parakeet/modeling_parakeet.py).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Nemotron Labs Unified ASR 0.6B (NVIDIA), a transcriber of live voice in 25 European languages: a FastConformer encoder told the language
to write (or to find it) and an RNN-T decoder. Text only, no word times: Whisper gives those.

The encoder takes 3 to 6 ms of GPU work in 1200 small kernels, and 95 ms to launch them one by one from Python. A model kept from one recording to
the next runs it in CUDA graphs for a few lengths, a shorter recording padded to the next one with nothing read past its end, and so the decoder's
step for a token."""
import json
from pathlib import Path

import sentencepiece
import torch
import torch.nn.functional as F
from torch import nn

from mmgp import cuda_graphs, offload, runtime
from shared.attention import pay_attention

JOINT_FRAMES = 16  # encoder frames the joint reads at once: one GPU to CPU read per token, or per this many silent frames
RECORDED_FRAMES = 32, 64, 128, 256, 384  # the encoder's recorded lengths, up to 30.7 s


class Subsampling(nn.Module):
    """Eight mel frames (80 ms) per encoder frame: three strided convolutions, the last two depthwise then pointwise."""

    def __init__(self, mels, channels, dim):
        super().__init__()
        convolutions = [nn.Conv2d(1, channels, 3, 2, 1), nn.ReLU()]
        for _ in range(2):
            convolutions += [nn.Conv2d(channels, channels, 3, 2, 1, groups=channels), nn.Conv2d(channels, channels, 1), nn.ReLU()]
        self.layers = nn.Sequential(*convolutions)
        self.linear = nn.Linear(channels * mels // 8, dim)  # (the checkpoint's scale of the encoder's input is in its weights)

    def forward(self, x, heard=None):
        """`heard` [1, mel frames]: false for the padding after the end of a recording, zeros to every convolution as beyond the end of `x`."""
        x = x[:, None]
        for layer in self.layers:
            x = layer(x)
            if heard is not None and isinstance(layer, nn.ReLU):
                heard = heard[:, ::2]
                x = x * heard[:, None, :, None]
        return self.linear(x.transpose(1, 2).flatten(2))


class Attention(nn.Module):
    """Attention with the relative positions of Transformer-XL: each head scores the content of a key and its distance to the query."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(dim, dim) for _ in range(4))
        self.relative_k_proj = nn.Linear(dim, dim, bias=False)
        self.bias_u, self.bias_v = (nn.Parameter(torch.empty(heads, dim // heads)) for _ in range(2))

    def forward(self, x, positions, heard=None):
        q, k, v, distances = (projection(rows).unflatten(-1, (self.heads, -1)) for projection, rows in
                              ((self.q_proj, x), (self.k_proj, x), (self.v_proj, x), (self.relative_k_proj, positions)))
        tokens = q.shape[1]
        # [heads, queries, distances from tokens - 1 to 1 - tokens] -> [heads, queries, keys]
        scores = F.pad((q + self.bias_v)[0].transpose(0, 1) @ distances.permute(1, 2, 0), (1, 0))
        scores = scores.view(self.heads, -1, tokens)[:, 1:].view(self.heads, tokens, -1)[..., :tokens] * distances.shape[-1] ** -0.5
        if heard is not None:
            scores = scores.masked_fill(~heard, -torch.inf)
        return self.o_proj(pay_attention([q + self.bias_u, k, v], force_attention="sdpa", attention_mask=scores.transpose(0, 1)[None]).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.linear1, self.linear2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class Convolution(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.pointwise_conv1, self.pointwise_conv2 = nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.depthwise_conv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)  # (the batch norm after it is in its weights)

    def forward(self, x, heard=None):
        x = F.glu(self.pointwise_conv1(x), dim=-1)
        x = self.depthwise_conv((x if heard is None else x * heard[..., None]).transpose(1, 2)).transpose(1, 2)
        return self.pointwise_conv2(F.silu(x))


class Block(nn.Module):
    def __init__(self, dim, heads, hidden, kernel):
        super().__init__()
        self.feed_forward1, self.self_attn, self.conv, self.feed_forward2 = FeedForward(dim, hidden), Attention(dim, heads), Convolution(dim, kernel), FeedForward(dim, hidden)
        self.norm_feed_forward1, self.norm_self_att, self.norm_conv, self.norm_feed_forward2, self.norm_out = (nn.LayerNorm(dim) for _ in range(5))

    def forward(self, x, positions, heard=None):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), positions, heard)
        x = x + self.conv(self.norm_conv(x), heard)
        return self.norm_out(x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x)))


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, languages = config["hidden_size"], config["num_prompts"]
        self.subsampling = Subsampling(config["num_mel_bins"], config["subsampling_channels"], dim)
        self.layers = nn.ModuleList(Block(dim, config["num_heads"], config["intermediate_size"], config["conv_kernel_size"]) for _ in range(config["num_layers"]))
        self.prompt_projector = nn.Sequential(nn.Linear(dim + languages, config["prompt_intermediate_size"]), nn.ReLU(), nn.Linear(config["prompt_intermediate_size"], dim))
        self.projector = nn.Linear(dim, config["decoder_hidden_size"])

    def forward(self, features, prompt, heard=None):
        """`features` [1, mel frames, mel bins], `prompt` [num_prompts] one for the language and zeros, `heard` [1, mel frames] false for padding
        -> [frames of 80 ms, decoder_hidden_size]."""
        x = self.subsampling(features, heard)
        heard = None if heard is None else heard[:, ::8]
        tokens, dim, device = x.shape[1], x.shape[2], x.device
        distances = torch.arange(tokens - 1, -tokens, -1, device=device)[:, None] * 10000.0 ** (-torch.arange(0, dim, 2, device=device).float() / dim)
        positions = torch.stack((distances.sin(), distances.cos()), dim=-1).flatten(1).to(x.dtype)
        for layer in self.layers:
            x = layer(x, positions, heard)
        return self.projector(self.prompt_projector(torch.cat((x, prompt.to(x.dtype).expand(1, tokens, -1)), dim=-1)))[0]


class Decoder(nn.Module):
    """The RNN-T's prediction network (an LSTM over the tokens written so far) and its joint with the encoder's frames."""

    def __init__(self, config):
        super().__init__()
        dim = config["decoder_hidden_size"]
        self.embedding = nn.Embedding(config["vocab_size"], dim)
        self.lstm = nn.ModuleList(nn.Linear(2 * dim, 4 * dim) for _ in range(config["num_decoder_layers"]))  # the four gates, from the input and the hidden state
        self.projector, self.head = nn.Linear(dim, dim), nn.Linear(dim, config["vocab_size"])

    def forward(self, token, states):
        """The next output of the prediction network after `token` [1], and its new states."""
        x, new_states = self.embedding(token), []
        for gates, (hidden, cell) in zip(self.lstm, states):
            enter, forget, value, leave = gates(torch.cat((x, hidden), dim=-1)).chunk(4, dim=-1)
            cell = forget.sigmoid() * cell + enter.sigmoid() * value.tanh()
            x = leave.sigmoid() * cell.tanh()
            new_states.append((x, cell))
        return self.projector(x), new_states


class _Reading:
    """The frames of a recording and the decoder's state while it writes their words."""

    def __init__(self, model, frames):
        self.decoder, self.frames, self.count = model.decoder, frames, len(frames)
        weight = model.decoder.projector.weight
        self.output, self.states = None, [(weight.new_zeros(1, weight.shape[0]),) * 2] * len(model.decoder.lstm)

    def look(self, at):
        """The next tokens at the frames from `at` on, each as if the ones before were silent."""
        return self.decoder.head(torch.relu(self.frames[at:min(at + JOINT_FRAMES, self.count)] + self.output)).argmax(-1).tolist()

    def write(self, token, at):
        """The same after one more token."""
        self.output, self.states = self.decoder(torch.tensor([token], device=self.frames.device), self.states)
        return self.look(at)


class _RecordedReading(_Reading):
    """The same with the encoder and the token step in CUDA graphs, on tensors at fixed addresses: 2 MB, their VRAM given back after each recording."""

    def __init__(self, model, features, prompt):
        config, weight = model.config, model.decoder.projector.weight
        self.model, self.count, dim = model, -(-features.shape[1] // 8), weight.shape[0]
        length = next(frames for frames in RECORDED_FRAMES if frames >= self.count)
        kept = 2 * len(model.decoder.lstm) + 1  # what the decoder keeps from a token to the next: its output, the states of its layers
        shapes = [((1, 8 * RECORDED_FRAMES[-1], config["num_mel_bins"]), weight.dtype), ((1, 8 * RECORDED_FRAMES[-1]), torch.bool), ((config["num_prompts"],), weight.dtype),
                  ((RECORDED_FRAMES[-1] + JOINT_FRAMES, dim), weight.dtype), ((JOINT_FRAMES,), torch.long), ((1,), torch.long), ((kept, 1, dim), weight.dtype)]
        self.features, self.heard, self.prompt, self.frames, self.window, self.token, self.kept = cuda_graphs.state_tensors(model.decoder, "reading", shapes, weight.device)
        for tensor in (self.features, self.heard, self.frames, self.kept):
            tensor.zero_()
        self.features[:, :features.shape[1]].copy_(features)
        self.heard[:, :features.shape[1]] = True
        self.prompt.copy_(prompt)
        self.frames[:length].copy_(model.encoder(self.features[:, :8 * length], self.prompt, self.heard[:, :8 * length]))  # (each layer's graph is MMGP's)

    def write(self, token, at):
        self.token.fill_(token)
        torch.arange(at, at + JOINT_FRAMES, out=self.window)
        return cuda_graphs.run(self.model.decoder, self.token, self.frames, self.window, self.kept, method=_write).tolist()[:self.count - at]

    def look(self, at):
        return self.model.decoder.head(torch.relu(self.frames[at:min(at + JOINT_FRAMES, self.count)] + self.kept[0])).argmax(-1).tolist()


def _write(decoder, token, frames, window, kept):
    output, states = decoder(token, kept[1:].unflatten(0, (-1, 2)).unbind())
    kept.copy_(torch.stack((output, *(state for layer in states for state in layer))))
    return decoder.head(torch.relu(frames[window] + output)).argmax(-1)


class NemotronAsr(nn.Module):
    _offload_base_modules = "encoder.subsampling", "encoder.prompt_projector", "decoder"  # (small, and the decoder runs at every token: MMGP moves the encoder's layers only)
    kept = False  # whoever keeps it for the next recordings keeps its CUDA graphs too, and forgets the tensors of its decoder at the end (cuda_graphs.forget_state)

    def __init__(self, config, tokenizer):
        super().__init__()
        self.config, self.tokenizer = config, tokenizer
        self.encoder, self.decoder = Encoder(config), Decoder(config)
        runtime.restore_towers(self, "encoder.layers")  # (loaded again, its first layers run while the others arrive)
        cuda_graphs.register_pass("transcription", *self.encoder.layers, self.decoder)  # a short message must keep the longer lengths too
        self.register_buffer("mel_filters", torch.empty(config["num_mel_bins"], config["n_fft"] // 2 + 1))
        self.register_buffer("mel_window", torch.empty(config["win_length"]))

    @property
    def device(self):
        return self.mel_filters.device

    @torch.inference_mode()
    def warmup(self, silence):
        """One second through the microphone path, then one silent reading for each larger encoder graph."""
        self.transcribe(silence)
        if self.kept:
            for frames in RECORDED_FRAMES[1:]:
                self.transcribe(silence.new_zeros(frames * 8 * self.config["hop_length"]))

    def features(self, audio):
        """Log-mel frames (10 ms) of mono 16 kHz samples in FP32, each mel bin at zero mean and unit deviation over the recording."""
        audio = torch.cat((audio[:1], audio[1:] - self.config["preemphasis"] * audio[:-1]))
        spectrum = torch.stft(audio, self.config["n_fft"], self.config["hop_length"], self.config["win_length"], self.mel_window, center=True, pad_mode="constant", return_complex=True)
        mels = torch.log(self.mel_filters @ spectrum.abs().square() + 2**-24).T[None, :len(audio) // self.config["hop_length"]]
        return (mels - mels.mean(1, keepdim=True)) / (mels.std(1, keepdim=True) + 1e-5)

    @torch.inference_mode()
    def transcribe(self, audio, language=None):
        """`audio`: mono 16 kHz samples; `language`: a code of config["languages"], found by the model when missing or not one of them."""
        if len(audio) < 2 * self.config["hop_length"]:  # (one frame has no deviation)
            return {"text": "", "language": language or ""}
        features = self.features(torch.as_tensor(audio, dtype=torch.float32, device=self.device))
        features = features.to(self.decoder.projector.weight.dtype)
        prompt = features.new_zeros(self.config["num_prompts"])
        prompt[self.config["languages"].get(language, self.config["auto_language"])] = 1
        with cuda_graphs.scope(gated=False):  # (no gate concerns it: its attention is PyTorch's)
            if self.kept and features.shape[1] <= 8 * RECORDED_FRAMES[-1]:
                try:
                    return {"text": self._words(_RecordedReading(self, features, prompt)), "language": language or ""}
                finally:
                    cuda_graphs.park_state(self.decoder)
        return {"text": self._words(_Reading(self, self.encoder(features, prompt))), "language": language or ""}

    def _words(self, reading):
        blank = self.config["blank_token_id"]
        tokens, at, written, best = [], 0, 0, reading.write(blank, 0)  # written: the tokens of the current frame
        while at < reading.count:
            silent = next((index for index, token in enumerate(best) if token != blank), len(best))
            at, written = at + silent, 0 if silent else written
            if silent == len(best):
                best = reading.look(at)
                continue
            tokens.append(best[silent])
            written += 1
            if written == self.config["max_symbols_per_step"]:
                at, written = at + 1, 0
            best = reading.write(tokens[-1], at)
        return self.tokenizer.decode(tokens)


def load_nemotron_asr(files, device, check_cancelled=lambda: None):
    """`files`: config.json, tokenizer.model and the weights, stored in the precision they compute in."""
    config_path, tokenizer_path, weights_path = files
    with torch.device("meta"):
        model = NemotronAsr(json.loads(Path(config_path).read_text(encoding="utf-8")), sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path)))
    model.encoder.to(torch.bfloat16)  # what the INT8 weights compute in
    check_cancelled()
    offload.load_model_data(model, str(weights_path), writable_tensors=False, default_dtype=None)
    check_cancelled()
    return model.eval().to(device=device)
