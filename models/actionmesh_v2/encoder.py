# TripoSG's point cloud encoder, ported from VAST-AI-Research/TripoSG triposg/models/autoencoders/autoencoder_kl_triposg.py (Copyright (c)
# 2025 VAST-AI-Research and contributors, MIT; its blocks and their license notices: models/triposg/dit.py).
# Modified by DeepBeepMeep for WanGP: inference only, on the blocks of models/triposg (per-head q / k / v rows in the WanGP checkpoint), the
# query points shared by the rigid copies of one asset, whose surfaces are read one at a time.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import numpy as np
import torch
from torch import nn

from models.triposg.dit import DiTBlock
from shared.utils.phase_progress import check_abort
from .decoupler import frequency_embedding
from .nodes import farthest_points


class SurfaceEncoder(nn.Module):
    """Surface points with normals to the VecSet latents of TripoSG's shape VAE (posterior means)."""

    def __init__(self, dim=512, num_attention_heads=8, num_layers=8, latent_channels=64, embed_frequency=8):
        super().__init__()
        self.latent_channels, self.embed_frequency = latent_channels, embed_frequency
        self.proj_in = nn.Linear(3 * (2 * embed_frequency + 1) + 3, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, num_attention_heads, dim, self_attention=False, qk_norm=False, norm_cross=True)]
                                    + [DiTBlock(dim, num_attention_heads, cross_attention=False, qk_norm=False) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(dim)
        self.quant = nn.Linear(dim, 2 * latent_channels)
        # It holds no weights itself: its lock keeps MMGP from rounding the FP32 surface points before their FP32 embedding
        self._lock_dtype = torch.float32

    def forward(self, surfaces, queries):
        """surfaces (copies, points, 6) FP32: positions then normals; queries (tokens,): the points of every surface that carry the latent
        tokens. Returns the latents (copies, tokens, latent_channels) in the weights' dtype."""
        dtype = self.norm_out.weight.dtype
        embed = lambda points: torch.cat([frequency_embedding(points[..., :3], self.embed_frequency), points[..., 3:]], dim=-1).to(dtype)
        first, tokens = self.blocks[0], []
        for surface in surfaces.split(1):
            tokens.append(first(self.proj_in(embed(surface[:, queries])), first.attn2.keys_values(self.proj_in(embed(surface)))))
            check_abort()
        x = torch.cat(tokens)
        del tokens
        for block in self.blocks[1:]:
            x = block(x)
        return self.quant(self.norm_out(x))[..., :self.latent_channels]


def query_points(surface, tokens, seed):
    """Indices of the surface points (N, 6) that carry the latent tokens: farthest point samples of 4 * tokens points drawn with seed."""
    count = len(surface)
    drawn = torch.from_numpy(np.random.default_rng(seed).choice(count, 4 * tokens, replace=4 * tokens > count)).to(surface.device)
    return drawn[farthest_points(surface[drawn, :3], tokens)]
