# Inference port of kandinskylab/kandinsky-image-sr and kandinsky-video-sr (MIT).
# Modifications Copyright (c) 2026 DeepBeepMeep - WanGP Community License 2.0.
import math

import torch
from torch import nn
from mmgp import offload

from models.kandinsky6.transformer import (
    FeedForward,
    MultiheadSelfAttention,
    OutLayer,
    VisualEmbeddings,
    get_freqs,
    scale_shift_norm,
)
from shared import attention_kit, sparge_core
from shared.attention import pay_attention
from shared.kernels import ops


class Interrupted(Exception):
    """The calling postprocessor has been cancelled."""


TIMESTEPS = (
    0.07,
    0.086,
    0.1,
    0.118,
    0.134,
    0.15,
    0.17,
    0.18,
    0.1885,
    0.207,
    0.21,
    0.2255,
    0.244,
    0.27,
    0.278,
    0.3,
    0.312,
    0.346,
    0.38,
)


def fractal(x):
    # B,T,H,W,... -> B,blocks*64,... : one contiguous group per spatial 8x8.
    b, t, h, w = x.shape[:4]
    return x.reshape(b, t, h // 8, 8, w // 8, 8, *x.shape[4:]).transpose(3, 4).flatten(1, 5)


def grid_rope(shape, axes, device, video):
    angles = []
    for axis, (length, dim) in enumerate(zip(shape, axes)):
        pos = torch.arange(length, device=device, dtype=torch.float32)
        angle = torch.outer(pos, get_freqs(dim // 2).to(device))
        if video and axis:
            angle = angle / 2
        layout = [1, 1, 1, dim // 2]
        layout[axis] = length
        angles.append(angle.reshape(layout).expand(*shape, dim // 2))
    angles = torch.cat(angles, -1)[None]
    angles = fractal(angles) if video else angles.flatten(1, 3)
    return torch.stack((angles.cos(), angles.sin()), dim=-1).unsqueeze(2)


def nabla_attention(qkv, prior):
    """NABLA top-CDF over 64-token blocks. Expand only a bounded band of query rows."""
    q, k, v = qkv
    qkv.clear()

    def pool(x):
        return x.transpose(1, 2).unflatten(2, (-1, 64)).mean(3)

    scores = (pool(q) @ pool(k).transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1)
    vals, order = scores.sort(-1)
    blocks = (vals.cumsum(-1) >= 0.2).gather(-1, order.argsort(-1)) | prior
    batch, tokens, heads, width = q.shape
    mode = offload.shared_state["_attention"]
    if mode in sparge_core.MODES.values():
        if sparge_core.staged_settings(q.device, width, mode, (64, 64)) is not None:
            return sparge_core.attention(
                [x.transpose(1, 2) for x in (q, k, v)], blocks, mode=mode, block_size=(64, 64), recycle_q=True
            ).transpose(1, 2)
        mode = "auto"
    out = torch.empty_like(q)
    # Cap the expanded mask at 16 MiB, with one broadcast mask row for a single block.
    band = max(1, (16 << 20) // (batch * heads * 64 * tokens))
    for first in range(0, tokens, 64 * band):
        stop = min(first + 64 * band, tokens)
        mask = blocks[:, :, first // 64 : stop // 64].repeat_interleave(64, dim=-1)
        if mask.size(2) > 1:
            mask = mask.repeat_interleave(64, dim=2)
        out[:, first:stop] = pay_attention(
            [q[:, first:stop], k, v], attention_mask=mask.transpose(1, 2), force_attention=mode
        )
    return out


class Modulation(nn.Module):
    def __init__(self, dim, count):
        super().__init__()
        self.out_layer = nn.Linear(512, count * dim)

    def forward(self, condition):
        return self.out_layer(torch.nn.functional.silu(condition.float()).to(self.out_layer.weight.dtype)).float()


class ImageFFN(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.in_layer = nn.Linear(dim, width, bias=False)
        self.out_layer = nn.Linear(width, dim, bias=False)


class SRBlock(nn.Module):
    def __init__(self, dim, head_dim, video):
        super().__init__()
        self.video = video
        self.visual_modulation = Modulation(dim, 6 if video else 9)
        self.self_attention = MultiheadSelfAttention(dim, head_dim)
        self.self_attention.query_norm.eps = self.self_attention.key_norm.eps = torch.finfo(torch.float32).eps
        self.feed_forward = FeedForward(dim, 4 * dim) if video else ImageFFN(dim, 4 * dim)
        if not video:
            self.register_buffer("xattn_bias_table", torch.empty(len(TIMESTEPS), dim, dtype=torch.float32))

    def forward(self, x, condition, rope, index, prior):
        params = self.visual_modulation(condition).chunk(2 if self.video else 3, dim=-1)
        shift, scale, gate = params[0].chunk(3, dim=-1)
        a = self.self_attention

        def norm(q, k, group):
            ops.interleaved_norm_rope_(q, k, rope, a.query_norm, a.key_norm)

        def quant(q, k, group, core, settings):
            return ops.split_half_norm_rope_quant_(
                q, k, rope, a.query_norm, a.key_norm, core, settings, interleaved=True
            )

        tokens = x.shape[1]
        segments = [(b * tokens, (b + 1) * tokens, b) for b in range(x.shape[0])]
        attention_kit.qkv_attention(
            [scale_shift_norm(x, scale, shift)],
            a.to_query,
            a.to_key,
            a.to_value,
            a.num_heads,
            a.head_dim,
            norm,
            fused_quant=quant,
            out_proj=a.out_layer,
            residual=x.flatten(0, 1),
            gate=gate,
            segments=segments,
            attention_fn=None if prior is None else lambda qkv, group: nabla_attention(qkv, prior),
        )
        if not self.video:
            x = (x.float() + self.xattn_bias_table[index]).to(x.dtype)
        shift, scale, gate = params[-1].chunk(3, dim=-1)
        fc1, fc2 = (
            (self.feed_forward.net[0].proj, self.feed_forward.net[2])
            if self.video
            else (self.feed_forward.in_layer, self.feed_forward.out_layer)
        )
        ops.mlp(
            [scale_shift_norm(x, scale, shift)],
            fc1,
            fc2,
            "gelu_erf",
            residual=x,
            segments=[(start, stop, gate[b]) for start, stop, b in segments],
        )
        return x


class SRTransformer(nn.Module):
    def preprocess_loras(self, model_type, state_dict):
        from shared.utils.lora_mapping import convert_lora_keys

        return convert_lora_keys(state_dict, dict(self.named_modules()))

    def __init__(self, video=False):
        super().__init__()
        self.video = video
        dim = 1792 if video else 2560
        self.axes = (16, 24, 24) if video else (32, 48, 48)
        patch = (1, 1, 1) if video else (1, 2, 2)
        self.visual_embeddings = VisualEmbeddings(129 if video else 16, dim, patch)
        self.visual_transformer_blocks = nn.ModuleList(
            SRBlock(dim, sum(self.axes), video) for _ in range(32 if video else 50)
        )
        self.out_layer = OutLayer(dim, 512, 640 if video else 16, patch)
        self.out_layer.modulation = Modulation(dim, 2)
        if video:
            from models.kandinsky6.transformer import TimeEmbeddings

            self.time_embeddings = TimeEmbeddings(dim, 512)
            self.pooled_bias = nn.Parameter(torch.empty(512))
        else:
            self.register_buffer("time_embed_table", torch.empty(len(TIMESTEPS), 512, dtype=torch.float32))

    def forward(self, x, t, aborted=None, block_completed=None):
        if self.video:
            t_embed = self.time_embeddings
            args = torch.outer(t.float(), t_embed.freqs.to(x.device))
            layers = t_embed.timestep_embedder
            temb = torch.cat([args.cos(), args.sin()], -1).to(layers.linear_1.weight.dtype)
            condition = layers.linear_2(layers.act(layers.linear_1(temb))).float() + self.pooled_bias.float()
            index = 0
        else:
            index = TIMESTEPS.index(t)
            condition = self.time_embed_table[index : index + 1]
        x = self.visual_embeddings(x)
        shape = tuple(x.shape[1:4])
        rope = grid_rope(shape, self.axes, x.device, self.video)
        prior = None
        if self.video:
            t_len, h, w = shape
            x = fractal(x)
            if t_len > 6 or h // 8 > 4 or w // 8 > 4:
                coords = torch.cartesian_prod(*(torch.arange(n, device=x.device) for n in (t_len, h // 8, w // 8)))
                prior = ((coords[:, None] - coords[None]).abs() <= coords.new_tensor((5, 3, 3))).all(-1)
        else:
            x = x.flatten(1, 3)
        for block in self.visual_transformer_blocks:
            if aborted and aborted():
                raise Interrupted()
            x = block(x, condition, rope, index, prior)
            if block_completed is not None:
                block_completed()
        if self.video:
            x = (
                x.reshape(x.shape[0], t_len, h // 8, w // 8, 8, 8, -1)
                .transpose(3, 4)
                .reshape(x.shape[0], -1, x.shape[-1])
            )
        return self.out_layer(x, shape, condition)
