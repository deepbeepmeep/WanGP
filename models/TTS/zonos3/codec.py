# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""ZAC-1 decoder of ZONOS3-Mini (Zyphra, Apache-2.0 weights; architecture of the MIT release code: the dual codec's RVQ lookups and
semantic head, the pruned keep2_plain stages of its MOSS-v2-style causal transformer decoder, the multi-resolution iSTFT head).

Precision follows the released decoder: its transformer stages run under BF16 autocast (BF16 matrices; LayerNorms, layer scales and
the residual stream float32), the codebook lookups, the semantic head, the iSTFT head, the FIR mixer of its two branches and the
44160 -> 44100 Hz resampler in float32. Causal throughout: a frame's audio depends on the frames before it only."""
import functools
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from mmgp import cuda_graphs, runtime
from shared.attention import pay_attention

BF16 = torch.bfloat16
ATTENTION_ROWS = 512  # query rows per local-attention call
_STREAM_HEAD = "head" not in os.getenv("WGP_ZONOS_DISABLE", "").split(",")


class Quantizer(nn.Module):
    """One codebook: codes -> codebook rows (dimension 8) -> projected latent (a folded weight-normed 1x1 convolution)."""

    def __init__(self, size, dim, out_dim):
        super().__init__()
        self.codebook = nn.Embedding(size, dim)
        self.out_proj = nn.Linear(dim, out_dim)

    def forward(self, codes):
        return self.out_proj(self.codebook(codes))


class ConvNeXt(nn.Module):
    """Causal ConvNeXt block (depthwise convolution of 7 taps on the past, LayerNorm, GELU MLP, residual). compute_dtype: that of its
    convolution and matrices (the residual and the LayerNorm stay float32)."""

    def __init__(self, width, hidden, dtype):
        super().__init__()
        self.dwconv = nn.Conv1d(width, width, 7, groups=width, dtype=dtype)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, hidden, dtype=dtype)
        self.pwconv2 = nn.Linear(hidden, width, dtype=dtype)

    def forward(self, x):
        dtype = self.dwconv.weight.dtype
        h = self.dwconv(F.pad(x.to(dtype), (6, 0))).transpose(1, 2)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h.float()).to(dtype))))
        return x + h.transpose(1, 2)


class TransformerLayer(nn.Module):
    """Pre-norm layer with causal local attention (context frames, RoPE on adjacent pairs) and a GELU MLP, LayerScale residuals."""

    def __init__(self, dim, heads, ffn, context):
        super().__init__()
        self.heads, self.head_dim, self.context = heads, dim // heads, context
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False, dtype=BF16)
        self.attention_out = nn.Linear(dim, dim, bias=False, dtype=BF16)
        self.ffn = nn.ModuleDict({"0": nn.Linear(dim, ffn, bias=False, dtype=BF16), "3": nn.Linear(ffn, dim, bias=False, dtype=BF16)})
        self.attention_scale = nn.Parameter(torch.empty(dim))
        self.ffn_scale = nn.Parameter(torch.empty(dim))

    def tables(self, x, position, fixed):
        """One rotary table per stage. A fixed window ends immediately before this chunk, with unwritten keys masked."""
        t = x.shape[1]
        frequency = torch.exp(torch.arange(self.head_dim // 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) * 2 / self.head_dim))
        rows = torch.arange(t, device=x.device)
        phase = (rows + position).float()[:, None] * frequency[None, :]
        window = None
        if fixed:
            past = self.context - 1
            keys = torch.arange(past + t, device=x.device)
            skipped = (past - position).clamp_min(0)
            delta = (rows + past - skipped)[:, None] - keys[None, :]
            # Keep real keys in the same columns as the eager decoder, with all padding at the right.
            window = (keys + skipped) % (past + t), ((delta >= 0) & (delta < self.context))[None, :, None]
        return phase.cos()[None, :, None, :], phase.sin()[None, :, None, :], window

    def attention(self, x, cache, tables):
        """cache holds the previous rows as a growing list of K/V tensors or a fixed pair of registered buffers."""
        b, t, d = x.shape
        q, k, v = self.qkv(x.to(BF16)).reshape(b, t, 3, self.heads, self.head_dim).unbind(2)
        cos, sin, window = tables

        def rope(z):
            r, i = z.float().unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack((r * cos - i * sin, r * sin + i * cos), -1).flatten(-2).to(z.dtype)

        q, k = rope(q), rope(k)
        past = 0
        if cache is not None:
            k, v = torch.cat((cache[0], k), 1), torch.cat((cache[1], v), 1)
            past = k.shape[1] - t
            if window is not None:
                cache[0].copy_(k[:, -past:])
                cache[1].copy_(v[:, -past:])
                columns, mask = window
                out = pay_attention([q, k.index_select(1, columns), v.index_select(1, columns)], attention_mask=mask, force_attention="sdpa")
                return self.attention_out(out.reshape(b, t, d))
            cache[0], cache[1] = k[:, -(self.context - 1):], v[:, -(self.context - 1):]
        out = torch.empty_like(q)
        for start in range(0, t, ATTENTION_ROWS):
            end = min(t, start + ATTENTION_ROWS)
            left = max(0, past + start - self.context + 1)
            delta = torch.arange(past + start, past + end, device=x.device)[:, None] - torch.arange(left, past + end, device=x.device)[None, :]
            mask = (delta >= 0) & (delta < self.context)
            out[:, start:end] = pay_attention([q[:, start:end], k[:, left:past + end], v[:, left:past + end]], attention_mask=mask[None, :, None], force_attention="sdpa")
        return self.attention_out(out.reshape(b, t, d))

    def forward(self, x, cache, tables):
        x = x + self.attention_scale * self.attention(self.norm1(x.float()), cache, tables)
        h = self.ffn["0"](self.norm2(x).to(BF16))
        return x + self.ffn_scale * self.ffn["3"](F.gelu(h))


class TransformerStage(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.input_proj = nn.Linear(spec["input_dim"], spec["dim"], bias=False, dtype=BF16)
        self.layers = nn.ModuleList([TransformerLayer(spec["dim"], spec["heads"], spec["ffn"], spec["context"]) for _ in range(spec["layers"])])
        self.output_proj = None if spec["output_dim"] is None else nn.Linear(spec["dim"], spec["output_dim"], bias=False, dtype=BF16)

    def forward(self, x, caches=None, position=0):
        x = self.input_proj(x.transpose(1, 2).to(BF16))
        tables = self.layers[0].tables(x, position, isinstance(caches, torch.Tensor))
        for layer, cache in zip(self.layers, [None] * len(self.layers) if caches is None else caches):
            x = layer(x, cache, tables)
        x = x if self.output_proj is None else self.output_proj(x.to(BF16))
        return x.transpose(1, 2)


class Unpatch(nn.Module):
    """[b, c, t] -> [b, c / size, t * size]: each frame's channels become size consecutive frames."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        b, c, t = x.shape
        return x.reshape(b, c // self.size, self.size, t).permute(0, 1, 3, 2).reshape(b, c // self.size, t * self.size)


@functools.lru_cache(maxsize=None)
def _hann_window(n_fft, device):
    """The iSTFT window, built on the CPU as released, once per size: building it at each call woke PyTorch's CPU threads (which then spin)."""
    return torch.hann_window(n_fft, periodic=True, device="cpu").to(device)


def _stream_istft(spec, window, hop):
    """Centered ZAC1 synthesis. Its fixed Hann windows overlap by 4 or 12 hops, so every emitted
    sample has nonzero coverage. Use the same overlap-add as istft without a device-to-host check."""
    batch, _, frames = spec.shape
    size = window.numel()
    shape = [batch, size + (frames - 1) * hop]
    wave = torch.fft.irfft(spec.transpose(1, 2), n=size, dim=-1)
    mixed = torch.ops.aten.unfold_backward(wave * window, shape, 1, size, hop)
    envelope = torch.ops.aten.unfold_backward(window.square().expand(1, frames, -1), [1, shape[1]], 1, size, hop)
    span = slice(size // 2, size // 2 + frames * hop)
    return mixed[:, span] / envelope[:, span]


class MultiResISTFTHead(nn.Module):
    """Causal ConvNeXt trunk, one log-magnitude / phase projection per window size, a centered iSTFT per branch at the shared hop and
    a linear FIR mixer of the branches (float32)."""

    def __init__(self, dim, spec):
        super().__init__()
        self.hop, self.n_ffts = spec["hop"], spec["n_ffts"]
        self.blocks = nn.Sequential(*[ConvNeXt(dim, spec["hidden"], torch.float32) for _ in range(spec["depth"])])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.outs = nn.ModuleList([nn.Linear(dim, n + 2) for n in self.n_ffts])
        self.mixer = nn.Conv1d(len(self.n_ffts), 1, spec["fir_kernel"], padding=(spec["fir_kernel"] - 1) // 2, bias=False)

    def forward(self, x, windows=None):
        frames = x.shape[-1]
        h = self.norm(self.blocks(x.float()).transpose(1, 2))
        branches = []
        for i, (n_fft, out) in enumerate(zip(self.n_ffts, self.outs)):
            log_magnitude, phase = out(h).chunk(2, dim=-1)
            magnitude = torch.exp(log_magnitude.clamp(max=math.log(100.0))).transpose(1, 2)
            phase = phase.transpose(1, 2)
            spec = torch.complex(magnitude * torch.cos(phase), magnitude * torch.sin(phase))
            if windows is None:
                window = _hann_window(n_fft, x.device)
                branches.append(torch.istft(spec, n_fft, hop_length=self.hop, win_length=n_fft, window=window, center=True, length=frames * self.hop))
            else:
                branches.append(_stream_istft(spec, windows[i], self.hop))
            del spec, magnitude, phase, log_magnitude
        return self.mixer(torch.stack(branches, dim=1))


class ZAC1Decoder(nn.Module):
    """Codes [batch, 10, frames] (codebook 0 semantic, 1-9 acoustic) -> audio [batch, frames * hop] at 44.1 kHz, float32."""

    def __init__(self, c):
        super().__init__()
        self.hop, self.sample_rate = c["hop"], c["sample_rate"]
        semantic = c["semantic_head"]
        self.semantic_vq = nn.ModuleList([Quantizer(4096, 8, semantic["width"])])
        self.acoustic_vq = nn.ModuleList([Quantizer(4096, 8, 1024) for _ in range(9)])
        self.semantic_head = nn.Sequential(*[ConvNeXt(semantic["width"], semantic["hidden"], torch.float32) for _ in range(semantic["depth"])],
                                           nn.Conv1d(semantic["width"], 1024, 1))
        self.stages = nn.ModuleList([TransformerStage(spec) if spec["type"] == "transformer" else Unpatch(spec["size"]) for spec in c["stages"]])
        self.head = MultiResISTFTHead(c["stages"][-1]["dim"], c["head"])
        self.to_external = nn.Module()
        self.to_external.kernel = nn.Parameter(torch.empty(735, 1, 770), requires_grad=False)
        self.internal_rate = c["internal_sample_rate"]

    def latent(self, codes):
        """Dequantized latent [batch, 1024, frames], float32."""
        z = self.semantic_head(self.semantic_vq[0](codes[:, 0]).transpose(1, 2))
        for index, vq in enumerate(self.acoustic_vq):
            z = z + vq(codes[:, 1 + index]).transpose(1, 2)
        return z

    def stream_stages(self, x, position, caches):
        """Fixed-shape causal transformer. Only the valid history and rotary positions change between pushes."""
        for stage, cache in zip(self.stages, caches):
            if cache is None:
                x = stage(x)
                position = position * stage.size
            else:
                x = stage(x, cache, position)
        return x

    def stream_audio(self, x, windows):
        return self.resample(self.head(x, windows)[:, 0])

    def resample(self, audio):
        """44160 -> 44100 Hz with the codec's windowed-sinc kernel (torchaudio's resampling, lowpass width 16, rolloff 0.99)."""
        divisor = math.gcd(self.internal_rate, self.sample_rate)
        orig, new = self.internal_rate // divisor, self.sample_rate // divisor
        width = (self.to_external.kernel.shape[-1] - orig) // 2
        length = audio.shape[-1]
        resampled = F.conv1d(F.pad(audio, (width, width + orig))[:, None], self.to_external.kernel, stride=orig)
        return resampled.transpose(1, 2).reshape(audio.shape[0], -1)[:, :math.ceil(new * length / orig)]

    def forward(self, codes):
        frames = codes.shape[-1]
        x = self.latent(codes.long())
        for stage in self.stages:
            x = stage(x)
        audio = self.resample(self.head(x)[:, 0])
        return audio[:, :frames * self.hop]


SEMANTIC_CONTEXT = 24  # frames the semantic head's causal convolutions reach back (4 blocks of 6 taps)
HEAD_CONTEXT = 5  # frames the iSTFT head is computed again before the first new one: its convolutions (8 blocks of 6 taps at 16 rows a
# frame), the iSTFT window (1104 samples each side), the FIR mixer (63) and the resampler (385) reach about 3.6 frames back
HOLD = 1  # frames held back: the last samples of a frame wait for the next frame's iSTFT window, mixer and resampler taps (~1550 samples)


class DecoderStream:
    """ZAC1Decoder frame by frame: push(codes [codebooks, n]) returns the audio no later frame changes, finish() the rest; their
    concatenation is forward() on all the frames, up to rounding. The transformer stages keep the keys and values of their local
    attention windows (each new frame computed once); the semantic head and the iSTFT head, cheap, run again over a few frames of
    context. The repeated transformer step can replay on a fixed window. The variable edges and iSTFT remain eager."""

    def __init__(self, decoder, batch_frames=None):
        self.decoder = decoder
        self.batch_frames = batch_frames
        self.codes = self.head_input = None
        self.caches = [[[None, None] for _ in stage.layers] if isinstance(stage, TransformerStage) else None for stage in decoder.stages]
        self.positions = [0] * len(decoder.stages)
        self.frames = self.emitted = self.head_start = 0

    def _windows(self, device):
        shapes = []
        for stage in self.decoder.stages:
            if isinstance(stage, TransformerStage):
                layer = stage.layers[0]
                shapes.append(((len(stage.layers), 2, 1, layer.context - 1, layer.heads, layer.head_dim), BF16))
        windows = cuda_graphs.state_tensors(self.decoder, "zonos3_decoder", shapes, device)
        for window in windows:
            window.zero_()
        buffers = iter(windows)
        self.caches = [next(buffers) if isinstance(stage, TransformerStage) else None for stage in self.decoder.stages]

    def push(self, codes):
        n = codes.shape[-1]
        history = codes[None] if self.codes is None else torch.cat((self.codes, codes[None]), -1)
        x = self.decoder.latent(history.long())[..., -n:]
        self.codes = history[..., -SEMANTIC_CONTEXT:]
        with cuda_graphs.scope(enabled=n == self.batch_frames and runtime.weights_resident(self.decoder)):
            if self.batch_frames and not self.frames:
                if cuda_graphs.is_enabled(self.decoder):
                    self._windows(x.device)
                else:
                    self.batch_frames = None
            if self.batch_frames:
                position = torch.full((1,), self.frames, device=x.device, dtype=torch.long)
                x = cuda_graphs.run(self.decoder, x.contiguous(), position, self.caches, method="stream_stages")
        if not self.batch_frames:
            x = self._stages(x)
        # The next replay can overwrite x. The head's overlap must survive until the next push.
        if self.head_input is None:
            self.head_input = x.clone() if self.batch_frames else x
        else:
            self.head_input = torch.cat((self.head_input, x), -1)
        self.frames += n
        return self._audio(self.frames - HOLD)

    def _stages(self, x):
        for index, stage in enumerate(self.decoder.stages):
            if isinstance(stage, TransformerStage):
                caches = self.caches[index]
                if caches[0][0] is None:
                    width = stage.layers[0]
                    for cache in caches:
                        cache[0] = cache[1] = x.new_empty(1, 0, width.heads, width.head_dim, dtype=BF16)
                rows = x.shape[-1]
                x = stage(x, caches, self.positions[index])
                self.positions[index] += rows
            else:
                x = stage(x)
        return x

    def finish(self):
        return self._audio(self.frames)

    def _audio(self, upto):
        hop = self.decoder.hop
        if upto <= self.emitted:
            return self.head_input.new_zeros(0, dtype=torch.float32) if self.head_input is not None else torch.zeros(0)
        window = self.frames - self.head_start
        head = self.decoder.head
        if (_STREAM_HEAD and self.batch_frames and self.head_input.is_cuda and torch.version.hip is None
                and window in (self.batch_frames, self.batch_frames + HEAD_CONTEXT + HOLD)
                and tuple(head.n_ffts) == (4 * head.hop, 12 * head.hop) and runtime.weights_resident(self.decoder)):
            windows = tuple(_hann_window(n, self.head_input.device) for n in head.n_ffts)
            with cuda_graphs.scope():
                audio = cuda_graphs.run(self.decoder, self.head_input, windows, method="stream_audio")
        else:
            audio = self.decoder.resample(head(self.head_input)[:, 0])
        audio = audio[0, :window * hop]
        part = audio[(self.emitted - self.head_start) * hop:(upto - self.head_start) * hop]
        self.emitted = upto
        rows = self.head_input.shape[-1] // window  # final-rate rows of a frame
        start = max(self.head_start, upto - HEAD_CONTEXT)
        self.head_input = self.head_input[..., (start - self.head_start) * rows:]
        self.head_start = start
        return part
