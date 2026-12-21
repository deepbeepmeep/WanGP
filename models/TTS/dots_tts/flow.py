# Adapted from studio-dots-ai/dots.tts, dots.tts Team, Apache-2.0 (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""One 160 ms patch per LM update. Each integration time has its own causal acoustic history."""
import math

import torch
from torch import nn
from mmgp import cuda_graphs, runtime
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from .decoder import Attention, FeedForward, DTYPE, cache_tensors


class TimeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, 1024), nn.SiLU(), nn.Linear(1024, 1024))

    def forward(self, time):
        freqs = torch.exp(torch.arange(128, device=time.device, dtype=torch.float32) * (-math.log(10000.) / 128))
        phases = time.float()[:, None] * freqs[None]
        return self.mlp(torch.cat((phases.cos(), phases.sin()), -1).to(DTYPE))


def modulation(count):
    return nn.Sequential(nn.SiLU(), nn.Linear(1024, count * 1024))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.adaLN_modulation = modulation(6)
        self.attn = Attention(flow=True)
        self.ffn = FeedForward(flow=True)

    def forward(self, x, params, cache, positions, rope, mask):
        outputs = []
        # CFG uses this block's weights once for both branches, even with layer streaming.
        for branch in range(x.shape[0]):
            rows = x[branch:branch + 1]
            a, b, gate, c, d, gain = params[branch:branch + 1, None].chunk(6, dim=-1)
            h = ops.layer_norm_modulate([rows], a, b, eps=1e-5)
            rows = self.attn(h, cache[branch], positions, rope, rows, mask=mask, gate=gate)
            h = ops.layer_norm_modulate([rows], c, d, eps=1e-5)
            outputs.append(rows + self.ffn(h) * gain)
        return torch.cat(outputs) if len(outputs) > 1 else outputs[0]


class Flow(nn.Module):
    def __init__(self, meanflow, check):
        super().__init__()
        self.meanflow = meanflow
        self.check = check
        self.hidden_proj = nn.Linear(1536, 1024)
        self.latent_proj = nn.Linear(128, 1024)
        self.coordinate_proj = nn.Linear(128, 1024)
        self.xvec_proj = nn.Sequential(nn.Linear(512, 1024), nn.LayerNorm(1024))
        dit = self.velocity_field_predictor = nn.Module()
        dit.input_layer = nn.Linear(1024, 1024)
        dit.time_embedder = TimeEmbedding()
        if meanflow:
            dit.duration_embedder = TimeEmbedding()
        dit.blocks = nn.ModuleList(Block() for _ in range(18))
        dit.output_layer = nn.Module()
        dit.output_layer.adaLN_modulation = modulation(2)
        dit.output_layer.linear = nn.Linear(1024, 128)

    def preprocess_loras(self, model_type, state_dict):
        return convert_lora_keys(state_dict, dict(self.named_modules()))

    def prepare(self, steps, guidance, speaker, patches, device):
        dit = self.velocity_field_predictor
        branches = 1 if self.meanflow or not guidance else 2
        times = torch.arange(steps, dtype=DTYPE, device=device) / steps
        cond = dit.time_embedder(times)
        if self.meanflow:
            cond = cond + dit.duration_embedder(torch.full_like(times, 1. / steps))
        voice = torch.zeros((branches, 1024), device=device, dtype=DTYPE)
        if speaker is not None:
            voice[:1] = self.xvec_proj(speaker.to(DTYPE) * 1.5)
        cond = (cond[:, None] + voice[None]).flatten(0, 1)
        # Reuse the conditioning across every generated patch.
        mods = []
        for block in dit.blocks:
            self.check()
            mods.append(block.adaLN_modulation(cond).view(steps, branches, -1))
        final = dit.output_layer.adaLN_modulation(cond).view(steps, branches, 1, -1)
        states = cache_tensors(self, [(branches, 2, 1, patches * 5, 16, 64)] * (steps * len(dit.blocks)), device)
        return tuple(mods), final, states

    def context(self, hidden, latent, cfg):
        if cfg:
            hidden = torch.cat((hidden, torch.zeros_like(hidden)))
        h = self.hidden_proj(hidden)
        if latent is None:
            return h
        history = self.latent_proj(latent.to(DTYPE)).reshape(1, -1, 4, 1024)
        complete = torch.cat((h[:, :-1, None], history.expand(h.shape[0], -1, -1, -1)), dim=2)
        return torch.cat((complete.flatten(1, 2), h[:, -1:]), dim=1)

    def _step(self, index, block, carry, mods, caches, positions, rope, mask):
        self.check()
        return [block(carry.pop(), mods[index], caches[index], positions, rope, mask)]

    def forward(self, x, z, positions, rope, mask, mods, final, states, guidance, prefill=False):
        dit = self.velocity_field_predictor
        n = len(dit.blocks)
        for t in range(len(final)):
            self.check()
            inputs = x
            if not prefill:
                projected = self.coordinate_proj(z).expand(x.shape[0], -1, -1)
                inputs = torch.cat((x, projected), 1)
            rows = dit.input_layer(inputs)
            params = tuple(layer[t] for layer in mods)
            rows = cuda_graphs.run_blocks(self, dit.blocks, self._step, [rows], params, states[t * n:(t + 1) * n],
                                          positions, rope, mask)[0]
            if not prefill:
                shift, scale = final[t].chunk(2, dim=-1)
                hidden = ops.layer_norm_modulate([rows[:, -4:]], shift, scale, eps=1e-5)
                v = dit.output_layer.linear(hidden)
                if v.shape[0] == 2:
                    v = v[:1] + guidance * (v[:1] - v[1:])
                z = z + v * (1. / len(final))
        return z

    def solve(self, x, z, positions, freqs, columns, schedule, guidance, prefill=False):
        # Causal for finalized history, fully connected within the five rows being denoised.
        stop = positions if prefill else torch.cat((positions[:-5], positions[-1:].expand(5)))
        mask = (columns[None, :] <= stop[:, None])[None, :, None, :]
        rope = freqs.index_select(0, positions)[None]
        args = (x, z, positions, rope, mask, *schedule, guidance, prefill)
        if not prefill and cuda_graphs.is_enabled(self) and runtime.weights_resident(self):
            return cuda_graphs.run(self, *args)
        return self(*args)
