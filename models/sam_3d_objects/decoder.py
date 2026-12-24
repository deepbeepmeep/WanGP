# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-objects, f91db41.
"""Occupancy and sparse shifted-window mesh decoders."""
import torch
from torch import nn
import torch.nn.functional as F

from models.hi3d.dit import FeedForward, SparseConv3d
from models.trellis2.sparse import SparseTensor
from models.trellis2.vae import ChannelLayerNorm32, SparseStructureDecoder
from shared import attention_kit
from shared.kernels import ops, vae_ops
from shared.utils.phase_progress import check_abort
from .dit import position
from .surface import corners, extract


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class Occupancy(SparseStructureDecoder):
    def __init__(self):
        super().__init__()
        for name, layer in list(self.named_modules()):
            if isinstance(layer, ChannelLayerNorm32):
                parent, leaf = name.rsplit(".", 1)
                setattr(self.get_submodule(parent), leaf, ChannelNorm(layer.normalized_shape, eps=layer.eps))

    def forward(self, shape, layout_only=False):
        x = shape.T.reshape(1, 8, 16, 16, 16).to(torch.bfloat16)
        x = self.input_layer(x)
        for block in (*self.middle_block, *self.blocks):
            x = block(x)
            check_abort()
        inside = self.out_layer(x) > 0
        surface = inside & (F.avg_pool3d(inside.float(), 3, 1, 1) < 1)
        coords = surface[0, 0].nonzero().int()
        if not len(coords):
            raise ValueError("No solid voxels for this selection. Check the mask and try more steps.")
        if layout_only:
            # Keep the solid occupancy grid before thinning and resampling for the detail tower.
            return inside[0, 0], 1, len(coords)
        if len(coords) <= 42000:
            return coords.contiguous(), 1, len(coords)
        low, high = coords.amin(0), coords.amax(0)
        size = (high - low + 1) / 2
        start = low + size / 2
        reduced = ((coords - low) / (high - low).clamp_min(1) * (size - 1) + start).round().int()
        reduced = torch.clamp(reduced, start.int(), (start + size - 1).int())
        reduced = torch.unique(reduced, dim=0).contiguous()
        return reduced, 2, len(reduced)


def windows(coords, shift):
    """Reuse the two spatial partitions across all blocks. Bucket similar lengths to limit padding."""
    x, y, z = ((coords + shift) // 8).unbind(1)
    ids, order = ((x * 9 + y) * 9 + z).sort(stable=True)
    _, lengths = torch.unique_consecutive(ids, return_counts=True)
    starts = lengths.cumsum(0) - lengths
    widths = (lengths + 31) // 32 * 32
    result = []
    for width in widths.unique().tolist():
        selected = widths == width
        pos = torch.arange(width, device=coords.device)[None]
        valid = pos < lengths[selected, None]
        rows = order[(starts[selected, None] + pos).masked_fill_(~valid, 0)]
        result.append((rows, valid, rows[valid]))
    return result


class WindowBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.to_q, self.attn.to_k, self.attn.to_v, self.attn.to_out = (nn.Linear(768, 768) for _ in range(4))
        self.mlp = FeedForward(768, 3072)

    def forward(self, x, plan):
        a = self.attn
        h = F.layer_norm(x, (768,), eps=1e-6)
        for rows, valid, flat in plan:
            y = attention_kit.qkv_attention([h[rows]], a.to_q, a.to_k, a.to_v, 12, 64, lambda q, k, group: None,
                                            attention_mask=valid[:, None, None, :], out_proj=a.to_out)
            x.index_add_(0, flat, y[valid])
        del h
        ops.mlp([F.layer_norm(x, (768,), eps=1e-6)], self.mlp.mlp[0], self.mlp.mlp[2], "gelu", residual=x)
        return x


def activate(x, norm):
    return vae_ops.group_norm_silu(x.T[None, :, None], norm, x.dtype)[0, :, 0].T.contiguous()


class Upsample(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.act_layers = nn.Sequential(nn.GroupNorm(32, a))
        self.out_layers = nn.ModuleList([SparseConv3d(a, b), nn.GroupNorm(32, b), nn.SiLU(), SparseConv3d(b, b)])
        self.skip_connection = nn.Module()
        self.skip_connection.conv = nn.Module()
        self.skip_connection.conv.weight = nn.Parameter(torch.empty(b, 1, 1, 1, a))
        self.skip_connection.conv.bias = nn.Parameter(torch.empty(b))

    def forward(self, x, coords):
        target = (coords[:, None] * 2 + corners(coords.device)).reshape(-1, 3)
        rows = torch.arange(len(x), device=x.device).repeat_interleave(8)
        level = SparseTensor(None, target).keep_neighbors()
        skip = self.skip_connection.conv
        residual = F.linear(x, skip.weight.flatten(1), skip.bias)
        h = self.out_layers[0](activate(x, self.act_layers[0]), level, rows)
        check_abort()
        h = self.out_layers[3](activate(h, self.out_layers[1]), level)
        h.view(len(x), 8, -1).add_(residual[:, None])
        return h, target


class MeshDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(8, 768)
        self.blocks = nn.ModuleList(WindowBlock() for _ in range(12))
        self.upsample = nn.ModuleList((Upsample(768, 192), Upsample(192, 96)))
        self.out_layer = nn.Linear(96, 101)

    def forward(self, slat, coords):
        x = self.input_layer(slat.to(torch.bfloat16))
        x.add_(position(coords, 768, x.dtype))
        plans = [windows(coords, i) for i in (0, 4)]
        for i, block in enumerate(self.blocks):
            x = block(x, plans[i % 2])
            check_abort()
        del plans
        for up in self.upsample:
            x, coords = up(x, coords)
            check_abort()
        features = self.out_layer(x)
        del x
        return extract(coords, features)
