# Grog3D flow transformers: TRELLIS.2's flows (models/trellis2/dit.py) with the multi-view camera context and the per-voxel point
# conditioning, inference port of facebookresearch/grog3d (grog3d/models/{flow,point_conditioning,camera}.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# WanGP changes: the point encoder runs once per flow stage (its output depends on the points alone, not on the noise or the timestep),
# over the occupied voxels only (an empty voxel's residual is zero, as upstream) and by bounded groups of voxels; each voxel's single
# query attends to its own points through segment reductions (an exact softmax per voxel) instead of variable-length FlashAttention.
import torch
import torch.nn.functional as F
from torch import nn

from mmgp import runtime
from models.trellis2.dit import TrellisFlowDiT
from shared.utils.phase_progress import check_abort

POINT_FEATURE_CHANNELS = 31  # RGB, bounded confidence, position (3 + 24 sinusoidal): models/grog3d/points.py
POINT_ROWS = 1 << 16  # points per encoder pass: bounds the (points, 1024) projections and their FP32 products


def layer_norm32(norm, x):
    """Upstream LayerNorm32: computed in FP32, returned in the input dtype."""
    weight = None if norm.weight is None else norm.weight.float()
    bias = None if norm.bias is None else norm.bias.float()
    return F.layer_norm(x.float(), norm.normalized_shape, weight, bias, norm.eps).to(x.dtype)


def voxel_centres(voxels, resolution):
    """Centres in the [-1, 1] cube of the flattened (x, y, z) voxel ids of a resolution^3 lattice, FP32."""
    cells = torch.stack((voxels // (resolution * resolution), voxels // resolution % resolution, voxels % resolution), dim=-1)
    return 2.0 * (cells.float() + 0.5) / resolution - 1.0


def voxel_groups(counts, rows=POINT_ROWS):
    """(first voxel, last voxel, first point, last point) of consecutive voxels holding at most `rows` points (or one voxel)."""
    ends = torch.cumsum(counts, 0).tolist()
    if not ends:
        return []
    groups, first, start = [], 0, 0
    for index, end in enumerate(ends):
        if end - start > rows and index > first:
            groups.append((first, index, start, ends[index - 1]))
            first, start = index, ends[index - 1]
    groups.append((first, len(ends), start, ends[-1]))
    return groups


class CoordinateEmbedding(nn.Module):
    """A linear projection of NeRF-style sinusoidal features (FP32) of normalized coordinates."""

    def __init__(self, output_dim, num_frequencies, input_dim=3):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.linear = nn.Linear(input_dim * (2 * num_frequencies + 1), output_dim)

    def forward(self, coordinates, dtype):
        frequencies = 2 ** torch.arange(self.num_frequencies, dtype=torch.float32, device=coordinates.device)
        features = (coordinates[..., None] * frequencies).flatten(-2)
        return self.linear(torch.cat((coordinates, features.sin(), features.cos()), -1).to(dtype))


class PointAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.to_q, self.to_k, self.to_v, self.to_out = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)


class CrossAttnBlock(nn.Module):
    """Pre-norm cross-attention of each voxel's query to the voxel's points, then an MLP."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm_q, self.norm_kv, self.norm_mlp = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = PointAttention(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, q, features, counts, groups, input_projection):
        """q (voxels, dim) in the compute dtype; features (points, 31) FP32 grouped by voxel; counts (voxels,) points per voxel."""
        heads, dim = self.heads, q.shape[-1]
        head_dim = dim // heads
        query = self.attn.to_q(layer_norm32(self.norm_q, q)).view(-1, heads, head_dim)
        attended = torch.empty_like(query)
        for first, last, start, end in groups:
            context = layer_norm32(self.norm_kv, input_projection(features[start:end].to(q.dtype)))
            key, value = self.attn.to_k(context).view(-1, heads, head_dim), self.attn.to_v(context).view(-1, heads, head_dim)
            del context
            lengths = counts[first:last]
            owner = torch.repeat_interleave(torch.arange(last - first, device=q.device), lengths)
            scores = torch.einsum("phd,phd->ph", query[first:last][owner].float(), key.float()) * head_dim ** -0.5
            del key
            weights = (scores - torch.segment_reduce(scores, "max", lengths=lengths, axis=0)[owner]).exp_()
            del scores
            total = torch.segment_reduce(weights, "sum", lengths=lengths, axis=0)
            summed = torch.segment_reduce(weights[..., None] * value.float(), "sum", lengths=lengths, axis=0)
            del weights, value, owner
            attended[first:last] = (summed / total[..., None]).to(q.dtype)
            del summed, total
        q = q + self.attn.to_out(attended.view(-1, dim))
        return q + self.mlp(layer_norm32(self.norm_mlp, q))


class PerceiverVoxelPointAggregator(nn.Module):
    """One feature per occupied voxel: its centre query cross-attends to the voxel's points."""

    def __init__(self, resolution, output_channels, heads, num_blocks, query_frequencies):
        super().__init__()
        self.resolution = resolution
        self.input_projection = nn.Linear(POINT_FEATURE_CHANNELS, output_channels, bias=False)
        self.query_embedding = CoordinateEmbedding(output_channels, query_frequencies)
        self.cross_blocks = nn.ModuleList(CrossAttnBlock(output_channels, heads) for _ in range(num_blocks))

    def forward(self, features, lengths, dtype):
        """features (points, 31) FP32 grouped by voxel id, lengths (R^3,) points per voxel -> (occupied voxel ids, (occupied, C))."""
        occupied = torch.nonzero(lengths).flatten()
        counts = lengths[occupied]
        groups = voxel_groups(counts)
        q = self.query_embedding(voxel_centres(occupied, self.resolution), dtype)
        for block in self.cross_blocks:
            q = block(q, features, counts, groups, self.input_projection)
            check_abort()
        return occupied, q


class PointConditioning(nn.Module):
    """The aggregated point features and the zero-initialized residual adapter of the first block."""

    def __init__(self, resolution, model_channels, point_channels=1024, point_heads=16, point_perceiver_blocks=4, point_query_frequencies=16,
                 point_residual_blocks=1, point_conditioning_width=1024, point_adapter_rank=1024):
        super().__init__()
        self.aggregator = PerceiverVoxelPointAggregator(resolution, point_channels, point_heads, point_perceiver_blocks, point_query_frequencies)
        self.block_adapters = nn.ModuleList(nn.Sequential(nn.LayerNorm(point_channels, elementwise_affine=False, eps=1e-6),
                                                          nn.Linear(point_channels, point_conditioning_width, bias=False), nn.SiLU(),
                                                          nn.Linear(point_conditioning_width, point_adapter_rank, bias=False), nn.SiLU(),
                                                          nn.Linear(point_adapter_rank, model_channels, bias=False))
                                            for _ in range(point_residual_blocks))


class ViewCamera(nn.Module):
    """One VGGT-Omega camera token per view expanded to the DINOv3 width (added to the view's tokens)."""

    def __init__(self, camera_channels=2048, cond_channels=1024, hidden_channels=1024):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(camera_channels, hidden_channels), nn.GELU(approximate="tanh"), nn.Linear(hidden_channels, cond_channels))


class GrogFlowDiT(TrellisFlowDiT):
    """A TRELLIS.2 flow (dense sparse-structure grid or sparse structured latent) conditioned on the views' DINOv3 tokens offset by their
    camera embeddings and on the VGGT-Omega points of each voxel of its resolution^3 lattice."""

    def __init__(self, in_channels, out_channels, resolution, point_args, camera_channels=2048, **dit):
        super().__init__(in_channels, out_channels, resolution=resolution, **dit)
        self.point_conditioning = PointConditioning(resolution, dit["model_channels"], **point_args)
        self.view_camera = ViewCamera(camera_channels, dit["cond_channels"], point_args["point_conditioning_width"])

    @torch.inference_mode()
    def view_context(self, cond, camera_tokens, keep=None):
        """cond (views, tokens, cond_channels) FP32 DINOv3 tokens, camera_tokens (views, camera_channels) FP32, keep: optional
        (views, tokens) bool of the tokens a tile reads -> the packed cross-attention context (1, tokens, cond_channels) BF16."""
        runtime.ensure_loaded(self)
        mlp = self.view_camera.mlp
        embedding = mlp[2](F.gelu(mlp[0](camera_tokens.to(mlp[0].weight.dtype)), approximate="tanh"))
        context = cond + embedding.float()[:, None]
        context = context.flatten(0, 1) if keep is None else context[keep]
        return context.to(torch.bfloat16)[None]

    @torch.inference_mode()
    def point_residual(self, features, lengths, coords=None):
        """features (points, 31) FP32 grouped by voxel, lengths (R^3,) -> the residual of the first block (tokens, model_channels) BF16:
        the dense lattice's tokens (sparse-structure flow) or those at coords (tokens, 3) (structured-latent flows)."""
        runtime.ensure_loaded(self)
        occupied, state = self.point_conditioning.aggregator(features, lengths, torch.bfloat16)
        adapter = self.point_conditioning.block_adapters[0]
        rows = adapter[5](F.silu(adapter[3](F.silu(adapter[1](layer_norm32(adapter[0], state))))))
        del state
        resolution = self.resolution
        dense = rows.new_zeros(resolution ** 3, rows.shape[-1])
        dense[occupied] = rows
        if coords is None:
            return dense
        coords = coords.long()
        return dense[(coords[:, 0] * resolution + coords[:, 1]) * resolution + coords[:, 2]]
