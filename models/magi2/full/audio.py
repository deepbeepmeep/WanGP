# Copyright (c) The εar-VAE Authors (Eps-Acoustic-Revolution-Lab).
# Modifications Copyright (c) 2026 SandAI. All Rights Reserved.
# Modified for WanGP by DeepBeepMeep, 2026. Apache-2.0 (../LICENSE). See THIRD_PARTY_LICENSES.md.
"""Encode and decode MAGI-2's normalized latents with the 44.1 kHz εar-VAE (inference/model/ear_vae.py).
The waveform codec is the Oobleck implementation already used by MAGI Human.
"""

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from mmgp import offload
from torch import nn

from models.magi_human import magi_human_model  # Registers MAGI Human's vendored inference modules
from inference.model.sa_audio.sa_audio_module import OobleckDecoder, OobleckEncoder
from inference.model.sa_audio.sa_audio_model import _remap_legacy_weight_norm_state_dict
from shared.attention import pay_attention
from shared.utils.phase_progress import GenerationAborted


class AudioBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_norm = nn.LayerNorm(64)
        self.to_qkv = nn.Linear(64, 192, bias=False)
        self.to_out = nn.Linear(64, 64, bias=False)
        self.ff_norm = nn.LayerNorm(64)
        self.fc1 = nn.Linear(64, 512)
        self.fc2 = nn.Linear(256, 64)

    def forward(self, x, cos, sin):
        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).half()

        q, k, v = self.to_qkv(self.pre_norm(x)).view(1, x.shape[1], 3, 2, 32).unbind(2)
        out = pay_attention([rotate(q), rotate(k), v.half()])
        x = x + self.to_out(out.reshape_as(x).to(x.dtype))
        up, gate = self.fc1(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.fc2(up * F.silu(gate))


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.empty(64))
        self.register_buffer("std", torch.empty(64))
        self.encoder = OobleckEncoder(latent_dim=128, c_mults=[1, 2, 4, 8, 16], strides=[2, 4, 4, 4, 8], use_snake=True)
        self._interrupt_check = None

    def forward(self, waveform):
        x = waveform.float().unsqueeze(0)
        for layer in self.encoder.layers:
            x = layer(x)
            if self._interrupt_check and self._interrupt_check():
                raise GenerationAborted
        # Use the posterior mean. Only the decoder uses the two transformer blocks.
        return (x[0, :64].t() - self.mean) / self.std


class AudioDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.empty(64))
        self.register_buffer("std", torch.empty(64))
        self.register_buffer("inv_freq", torch.empty(16))
        self.blocks = nn.ModuleList(AudioBlock() for _ in range(2))
        self.decoder = OobleckDecoder(latent_dim=64, c_mults=[1, 2, 4, 8, 16], strides=[2, 4, 4, 4, 8], use_snake=True, final_tanh=False)
        self._interrupt_check = None

    def forward(self, latent):
        x = (latent.float() * self.std + self.mean)[None]
        angles = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)[:, None] * self.inv_freq
        cos, sin = angles.cos()[:, None], angles.sin()[:, None]
        for block in self.blocks:
            x = block(x, cos, sin)
            if self._interrupt_check and self._interrupt_check():
                raise GenerationAborted
        x = x.transpose(1, 2)
        for layer in self.decoder.layers:
            x = layer(x)
            if self._interrupt_check and self._interrupt_check():
                raise GenerationAborted
        return x[0].t()


def load_codec(path, stats_path):
    with init_empty_weights(include_buffers=True):
        encoder, decoder = AudioEncoder(), AudioDecoder()
    stats = offload.load_sd(stats_path)[0]
    state = {key: stats[key].reshape(64) for key in ("mean", "std")}
    inputs = state.copy()
    # Separate MMGP models so only audio reference requests load the encoder onto the GPU.
    weights = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    for name, value in weights.items():
        if name.startswith("encoder."):
            inputs[name] = value
            continue
        name = name.replace("transformers.rotary_pos_emb.inv_freq", "inv_freq").replace("transformers.layers.", "blocks.")
        name = name.replace(".self_attn.", ".").replace(".gamma", ".weight").replace("_norm.beta", "_norm.bias")
        name = name.replace(".ff.ff.0.proj.", ".fc1.").replace(".ff.ff.2.", ".fc2.")
        state[name] = value
    for model, sd in ((encoder, inputs), (decoder, state)):
        offload.load_model_data(model, _remap_legacy_weight_norm_state_dict(sd), default_dtype=None)
        model._convertWeightsFloatTo = None
        model._lock_dtype = torch.float32
        model.eval().requires_grad_(False)
    return encoder, decoder
