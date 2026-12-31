# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Portions adapted from Descript Audio Codec (DAC), Copyright (c) 2023-present, Descript, MIT License.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Avatar audio conditioning: the encoder half of a 48 kHz DAC audio VAE (64 normalized latent channels, 50 tokens a second) and
wav2vec2-base speech features (768 channels, 50 a second), aligned on one grid: 8 tokens of silence (the head frame, 1/6 s) then 25 per
0.5 s chunk of the driving audio."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mmgp import cuda_graphs, runtime

AUDIO_RATE = 48000  # the DAC's sample rate (the driving audio is resampled to it)
TOKEN_SAMPLES = 960  # DAC samples per token: 50 tokens a second
HEAD_TOKENS, CHUNK_TOKENS, CHUNK_SAMPLES = 8, 25, 24000
HEAD_SAMPLES = AUDIO_RATE // 6
OVERLAP_TOKENS = 5  # DAC context on each side of a chunk's audio (cropped from its latents)
SPEECH_RATE = 16000


def sinc_resample(waveform, orig_freq, new_freq, lowpass_filter_width=6, rolloff=0.99):
    """Windowed-sinc resampler (torchaudio's), on the waveform's device."""
    if orig_freq == new_freq:
        return waveform
    gcd = math.gcd(int(orig_freq), int(new_freq))
    orig_freq, new_freq = int(orig_freq) // gcd, int(new_freq) // gcd
    shape, length = waveform.shape, waveform.shape[-1]
    work, device = waveform.reshape(-1, 1, length).float(), waveform.device
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = torch.arange(-width, width + orig_freq, device=device, dtype=torch.float32)
    t = torch.arange(0, -new_freq, -1, device=device, dtype=torch.float32)[:, None, None] / new_freq + idx[None, None, :] / orig_freq
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    kernels = torch.where(t == 0, torch.tensor(1.0, device=device), torch.sin(t) / t) * window * (base_freq / orig_freq)
    resampled = F.conv1d(F.pad(work, (width, width + orig_freq)), kernels, stride=orig_freq)
    resampled = resampled.transpose(1, 2).reshape(work.shape[0], -1)[..., :int(math.ceil(new_freq * length / orig_freq))]
    return resampled.reshape(*shape[:-1], resampled.shape[-1]).to(waveform.dtype)


class Snake1d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x):
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class ResidualUnit(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.block = nn.Sequential(Snake1d(dim), nn.Conv1d(dim, dim, 7, dilation=dilation, padding=3 * dilation), Snake1d(dim), nn.Conv1d(dim, dim, 1))

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        return (x[..., pad:-pad] if pad > 0 else x) + y


class EncoderBlock(nn.Module):
    def __init__(self, dim, stride):
        super().__init__()
        self.block = nn.Sequential(ResidualUnit(dim // 2, 1), ResidualUnit(dim // 2, 3), ResidualUnit(dim // 2, 9), Snake1d(dim // 2),
                                   nn.Conv1d(dim // 2, dim, 2 * stride, stride=stride, padding=math.ceil(stride / 2)))

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, in_channels, d_model, strides, d_latent):
        super().__init__()
        block = [nn.Conv1d(in_channels, d_model, 7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride))
        self.block = nn.Sequential(*block, Snake1d(d_model), nn.Conv1d(d_model, d_latent, 3, padding=1))


class DacEncoder(nn.Module):
    """waveform (batch, 2, samples) at 48 kHz -> normalized latents (batch, 64, samples / 960); the weight-normalized convolutions of the
    release are stored folded in the WanGP checkpoint."""
    def __init__(self, in_channels=2, latent_dim=128, d_model=128, strides=(4, 5, 6, 8)):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.encoder = Encoder(in_channels, d_model, list(strides), d_model * 2 ** len(strides))
        self.encoder.proj_out = nn.Conv1d(d_model * 2 ** len(strides), latent_dim, 1)
        self.register_buffer("latents_mean", torch.zeros(latent_dim // 2), persistent=True)
        self.register_buffer("latents_std", torch.ones(latent_dim // 2), persistent=True)

    def forward(self, waveform):
        weight = self.encoder.proj_out.weight
        latents = self.encoder.proj_out(self.encoder.encoder.block(waveform.to(weight.device, weight.dtype))).chunk(2, dim=1)[0]
        return (latents.float() - self.latents_mean.float().view(1, -1, 1)) / self.latents_std.float().view(1, -1, 1)


def load_audio(path, duration=None):
    """The driving audio of a file as (1, 2, samples) FP32 at 48 kHz (mono duplicated, extra channels dropped), cut to duration seconds."""
    import av
    with av.open(path) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_RATE)
        pieces = [frame.to_ndarray() for packet in container.demux(stream) for decoded in packet.decode() for frame in resampler.resample(decoded)]
        pieces += [frame.to_ndarray() for frame in resampler.resample(None)]
    audio = torch.from_numpy(np.concatenate(pieces, axis=1)).float()[None]
    if duration is not None:
        audio = audio[..., :round(duration * AUDIO_RATE)]
    return audio.clamp_(-1, 1)


def chunk_audio(audio, chunks):
    """The driving audio (1, 2, samples) cut or padded with silence to chunks of 0.5 s."""
    target = chunks * CHUNK_SAMPLES
    return F.pad(audio[..., :target], (0, max(0, target - audio.shape[-1])))


def _wav2vec_hidden(model, values):
    # Transformers draws LayerDrop samples even during evaluation.
    # Preserve the CUDA RNG stream without a default in the video loop.
    with torch.device(values.device):
        return model(values).last_hidden_state


def _live_stage(model, values, method="forward"):
    # Both encoders stay beside the video model when possible. Streamed weights must
    # continue to use their normal hooks. Only capture the repeated half-second shape.
    runtime.ensure_loaded(model)
    if not runtime.weights_resident(model):
        return model(values) if method == "forward" else method(model, values)
    with cuda_graphs.scope():
        return cuda_graphs.run(model, values, method=method)


class AvatarAudio:
    """The audio conditioning of an Avatar video: the DAC latents and wav2vec2 features of the silent head and of each 0.5 s chunk."""
    def __init__(self, dac, wav2vec, extractor, device):
        self.dac, self.wav2vec, self.extractor, self.device = dac, wav2vec, extractor, device

    @torch.inference_mode()
    def _speech(self, waveform, live=False):
        """wav2vec2 last hidden states (1, tokens, 768) of a (1, 2, samples) 48 kHz waveform at 50 tokens a second (as released: mono at 16
        kHz, padded just enough for the convolutions to give every token)."""
        mono = waveform.float().mean(dim=1)
        target = max(1, int(round(mono.shape[-1] / AUDIO_RATE * 50)))
        audio = sinc_resample(mono, AUDIO_RATE, SPEECH_RATE)
        config = self.wav2vec.config
        length = lambda samples: _feature_length(samples, config.conv_kernel, config.conv_stride)
        if length(audio.shape[-1]) < target:
            low, high = audio.shape[-1], audio.shape[-1] + (target - length(audio.shape[-1])) * config.conv_stride[0]
            while length(high) < target:
                high += config.conv_stride[0]
            while low + 1 < high:
                middle = (low + high) // 2
                low, high = (low, middle) if length(middle) >= target else (middle, high)
            audio = F.pad(audio, (0, high - audio.shape[-1]))
        values = self.extractor([row.cpu().numpy() for row in audio], sampling_rate=SPEECH_RATE, return_tensors="pt").input_values
        weight = next(self.wav2vec.parameters())
        values = values.to(self.device, weight.dtype)
        hidden = _live_stage(self.wav2vec, values, _wav2vec_hidden) if live else _wav2vec_hidden(self.wav2vec, values)
        return hidden[:, :target]

    @torch.inference_mode()
    def file_features(self, audio, chunks):
        """(1, 832, 8 + 25 * chunks) features of a driving audio (1, 2, samples), FP32: silence of the head, then the chunks (each chunk's DAC
        latents from its own audio with OVERLAP_TOKENS of context on each side; wav2vec2 over the whole audio), as the released offline path."""
        body = chunk_audio(audio, chunks).to(self.device)
        head = body.new_zeros(1, 2, HEAD_SAMPLES)
        pieces = [self.dac(head)]
        for start in range(0, chunks * CHUNK_TOKENS, CHUNK_TOKENS):
            left = max(0, (start - OVERLAP_TOKENS) * TOKEN_SAMPLES)
            right = min(body.shape[-1], (start + CHUNK_TOKENS + OVERLAP_TOKENS) * TOKEN_SAMPLES)
            latents = self.dac(body[..., left:right])
            drop = start - left // TOKEN_SAMPLES
            pieces.append(latents[..., drop:drop + CHUNK_TOKENS])
        latents = torch.cat(pieces, dim=2)
        speech = self._speech(torch.cat((head, body), dim=-1)).transpose(1, 2).float()
        assert latents.shape[-1] == speech.shape[-1] == HEAD_TOKENS + CHUNK_TOKENS * chunks, (latents.shape, speech.shape)
        return torch.cat((latents, speech), dim=1)


def live_audio_features(audio, wave, previous, *, camera_tokens=None):
    """(tokens, 832) FP32 features of live audio, as the released live path: the head (previous None: wave, 1/6 s of silence, 8 tokens), then
    each 0.5 s chunk wave (1, 2, samples) with the DAC over the previous chunk's last OVERLAP_TOKENS and this one, wav2vec2 over both chunks,
    their last 25 tokens kept."""
    with torch.inference_mode():
        if previous is None:
            tokens, dac_wave, speech_wave = HEAD_TOKENS, wave, wave
        else:
            tokens = CHUNK_TOKENS if camera_tokens is None else camera_tokens
            dac_wave = torch.cat((previous[..., -OVERLAP_TOKENS * TOKEN_SAMPLES:], wave), dim=-1)
            speech_wave = torch.cat((previous, wave), dim=-1)
        regular = speech_wave.shape[-1] == 2 * CHUNK_SAMPLES or (camera_tokens is not None and previous is not None)
        dac_wave = dac_wave.to(audio.device)
        latents = (_live_stage(audio.dac, dac_wave) if regular else audio.dac(dac_wave))[..., -tokens:]
        speech = audio._speech(speech_wave, live=regular).transpose(1, 2).float()[..., -tokens:]
        return torch.cat((latents, speech), dim=1)[0].T.contiguous()


def _feature_length(samples, kernels, strides):
    for kernel, stride in zip(kernels, strides):
        samples = (samples - kernel) // stride + 1
    return max(samples, 0)
