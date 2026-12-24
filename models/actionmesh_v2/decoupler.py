# ActionMeshV2 decoupler and rigid copies, inference port of facebook/ActionMeshV2 (actionmeshv2/models/factorization.py and layers.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# The decoupler removes the pose (the deformation nodes) from the shape latent of a mesh and leaves its pose-invariant identity: the
# output averaged over copies of the mesh under random rigid motions.
# Modified by DeepBeepMeep for WanGP: inference only, BF16 as upstream's autocast runs it, separate q / k / v projections (the rows of
# upstream's fused projection, split in the WanGP checkpoint), the shared attention kit and FFN, a few copies at a time in each block.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import math

import torch
import torch.nn.functional as F
from torch import nn

from shared import attention_kit
from shared.kernels import ops
from .transformer import FP32LayerNorm, sinusoid

COPIES_PER_PASS = 4  # copies computed together inside a block
QK_EPS = torch.finfo(torch.float32).eps


def frequency_embedding(x, count=8):
    """[x, sin(2^i x), cos(2^i x)] (..., 3 + 6 * count) of positions (..., 3), the frequencies of a coordinate side by side."""
    angles = (x[..., None] * 2.0 ** torch.arange(count, dtype=torch.float32, device=x.device)).flatten(-2)
    return torch.cat([x, angles.sin(), angles.cos()], dim=-1)


class SelfAttention(nn.Module):
    """Self-attention with RMS-normalized q and k and unscaled logits."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.to_q, self.to_k, self.to_v = (nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim, eps=QK_EPS), nn.RMSNorm(self.head_dim, eps=QK_EPS)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x_list, residual):
        def norms(query, key, group):
            ops.interleaved_norm_rope_(query, key, None, self.q_norm, self.k_norm)

        return attention_kit.qkv_attention(x_list, self.to_q, self.to_k, self.to_v, self.heads, self.head_dim, norms, force_attention="sdpa", softmax_scale=1.0,
                                           out_proj=self.proj, residual=residual)


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden_dim), nn.Linear(hidden_dim, dim)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.norm_attn, self.norm_mlp = FP32LayerNorm(dim, eps=1e-5), FP32LayerNorm(dim, eps=1e-5)
        self.attn = SelfAttention(dim, heads)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x):
        """x (copies, tokens, dim) updated in place."""
        for part in x.split(COPIES_PER_PASS):
            self.attn([self.norm_attn(part, x.dtype)], part)
            ops.mlp([self.norm_mlp(part, x.dtype)], self.mlp.fc1, self.mlp.fc2, "gelu_erf", residual=part)
        return x


class Decoupler(nn.Module):
    def __init__(self, latent_dim=64, identity_dim=64, node_dim=9, node_frequencies=8, hidden_dim=2048, depth=6, stream_depth=2, num_heads=16, mlp_ratio=4.0,
                 index_frequencies=128):
        super().__init__()
        blocks = lambda count: nn.ModuleList([TransformerBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(count)])
        self.node_frequencies, self.index_frequencies = node_frequencies, index_frequencies
        self.token_proj_in = nn.Linear(latent_dim, hidden_dim)
        self.token_blocks = blocks(stream_depth)
        self.node_proj_in = nn.Linear(3 * (2 * node_frequencies + 1) + node_dim - 3, hidden_dim)
        self.node_index_embedder = nn.Module()
        self.node_index_embedder.linear = nn.Linear(2 * index_frequencies, hidden_dim)
        self.node_blocks = blocks(stream_depth)
        self.joint_blocks = blocks(depth)
        self.norm_out = FP32LayerNorm(hidden_dim, eps=1e-5)
        self.proj_out = nn.Linear(hidden_dim, identity_dim)
        # It holds no weights itself: its lock keeps MMGP from rounding the FP32 node positions before their FP32 embedding
        self._lock_dtype = torch.float32

    def forward(self, latents, nodes):
        """The identity (1, tokens, identity_dim) FP32 of an asset, from the shape latents (copies, tokens, latent_dim) and the packed nodes
        (copies, nodes, 9) FP32 of its rigid copies: the mean of their outputs, layer-normalized."""
        dtype = self.norm_out.weight.dtype
        tokens = self.token_proj_in(latents.to(dtype))
        for block in self.token_blocks:
            tokens = block(tokens)
        index = sinusoid(torch.arange(nodes.shape[1], device=nodes.device), self.index_frequencies)
        x = self.node_proj_in(torch.cat([frequency_embedding(nodes[..., :3], self.node_frequencies), nodes[..., 3:]], dim=-1).to(dtype))
        x = x + self.node_index_embedder.linear(index.to(dtype))
        for block in self.node_blocks:
            x = block(x)
        x = torch.cat([x, tokens], dim=1)
        del tokens
        for block in self.joint_blocks:
            x = block(x)
        identities = torch.cat([self.proj_out(self.norm_out(part[:, nodes.shape[1]:], dtype)).float() for part in x.split(COPIES_PER_PASS)])
        return F.layer_norm(identities.mean(dim=0, keepdim=True), identities.shape[-1:])


# ---------------------------------------------------------------------------- rigid copies of the reference
def _axis_rotation(axis, degrees):
    """(P, 3, 3) rotations by (P,) degrees about the X (0), Y (1) or Z (2) axis."""
    angle = degrees / 180.0 * math.pi
    matrix = torch.eye(3, device=degrees.device).repeat(len(degrees), 1, 1)
    first, second = (axis + 1) % 3, (axis + 2) % 3
    matrix[:, first, first] = matrix[:, second, second] = angle.cos()
    matrix[:, second, first] = angle.sin()
    matrix[:, first, second] = -matrix[:, second, first]
    return matrix


def rigid_copies(surface, node_positions, copies, seed, extent=0.99, max_angles=(180.0, 30.0, 30.0), scale_range=(0.6, 1.0), max_translation=0.3):
    """Copies of a Y-up asset under random rigid motions inside the [-extent, extent] box, copy 0 being the asset itself: yaw, pitch and roll
    within max_angles degrees, the box filled again, one scale for all copies, a translation each. surface (N, 6): points and normals;
    node_positions (K, 3). The draws restart from seed at every step, as upstream's. Returns the surfaces (P, N, 6), the node positions
    (P, K, 3) and the rotations (P, 3, 3)."""
    device, count = surface.device, len(surface)
    generator = torch.Generator(device="cpu")
    draw = lambda *shape: torch.rand(shape, generator=generator.manual_seed(seed), device="cpu").to(device)
    inside = lambda points: points * (extent / points.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)).clamp(max=1.0)

    reference = torch.cat([surface[:, :3], node_positions])[None]
    angles = draw(copies, 3) * 2 - 1
    rotations = torch.eye(3, device=device).repeat(copies, 1, 1)
    for column, (axis, limit) in enumerate(zip((1, 0, 2), max_angles)):
        rotations = _axis_rotation(axis, angles[:, column] * limit) @ rotations
    points = reference @ rotations.transpose(-1, -2)
    low, high = points.amin(dim=1, keepdim=True), points.amax(dim=1, keepdim=True)
    points = (points - (low + high) / 2) * (extent / ((high - low + 1e-6) / 2).amax(dim=-1, keepdim=True))
    points = points * (draw(1) * (scale_range[1] - scale_range[0]) + scale_range[0]).clamp(max=1.0)

    draws = draw(copies, 4)
    direction = draws[:, :3] * 2 - 1
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    room = torch.where(direction > 0, (extent - points.amax(dim=1)) / direction.clamp(min=1e-8), (-extent - points.amin(dim=1)) / direction.clamp(max=-1e-8))
    distance = torch.minimum(draws[:, 3:] * max_translation, room.amin(dim=1, keepdim=True).clamp(min=0))
    points = points + direction[:, None] * distance[:, None]

    points = torch.cat([inside(reference), inside(points)[1:]])
    rotations[0] = torch.eye(3, device=device)
    normals = surface[None, :, 3:] @ rotations.transpose(-1, -2)
    return torch.cat([points[:, :count], normals], dim=-1), points[:, count:], rotations
