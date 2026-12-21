# Inference port of apple-aiml-research/ml-flito (Copyright (C) 2026 Apple Inc. All Rights Reserved. See LICENSE).
# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""LiTo's dense occupancy predictor and sparse Gaussian / O-Voxel heads (point_decoder, spoint_encoder, ovoxel_decoder)."""
import math

import torch
import torch.nn.functional as F
from torch import nn

from shared.attention import pay_attention
from shared.kernels import ops
from shared.utils.phase_progress import check_abort
from .transformer import Attention, Fourier, GeluMLP


class Windows:
    """One local attention batch per range of window lengths. Coordinates are on the 64^3 grid.
    The original windows are 0.25 wide in [-1, 1], alternating unshifted and half-shifted."""
    def __init__(self, coords, shift):
        x, y, z = ((coords + shift) // 8).unbind(-1)
        keys, order = ((x * 9 + y) * 9 + z).sort()
        counts = torch.unique_consecutive(keys, return_counts=True)[1]
        starts = counts.cumsum(0) - counts
        self.batches = []
        lower = 0
        for width in (16, 32, 64, 128, 256, 512):
            group = ((counts > lower) & (counts <= width)).nonzero().flatten()
            lower = width
            if group.numel() == 0:
                continue
            offset = torch.arange(width, device=coords.device)
            valid = offset < counts[group, None]
            rows = order[torch.where(valid, starts[group, None] + offset, 0)]
            self.batches.append((rows, valid, rows[valid]))

    def __call__(self, qkv_list, group):
        out = torch.empty_like(qkv_list[0])
        for rows, valid, dest in self.batches:
            values = pay_attention([x[0, rows] for x in qkv_list], attention_mask=valid[:, None, None, :])
            out[0, dest] = values[valid]
        qkv_list.clear()
        return out


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden=512):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, 512, bias=False)

    def forward(self, x, residual=None):
        if residual is not None:
            return ops.mlp([x], self.w12, self.w3, "swiglu", residual=residual)
        return self.w3(ops.swiglu([self.w12(x)]))


class PerceiverBlock(nn.Module):
    def __init__(self, width, context, local):
        super().__init__()
        def mlp():
            return SwiGLU(512, 2048) if local else GeluMLP(512, 2048, 512)

        self.kv_linear = nn.Linear(context, context, bias=False) if local else nn.Identity()
        self.ca_ln = nn.LayerNorm(512, eps=1e-6)
        self.ca_layer = Attention(512, width, 8, context)
        self.ca_mlp = mlp()
        self.ln1_layers = nn.ModuleList(nn.LayerNorm(512, eps=1e-6) for _ in range(2))
        self.ln2_layers = nn.ModuleList(nn.LayerNorm(512, eps=1e-6) for _ in range(2))
        self.sa_layers = nn.ModuleList(Attention(512, width, 8) for _ in range(2))
        self.mlp_layers = nn.ModuleList(mlp() for _ in range(2))

    def forward(self, x, tokens, windows):
        self.ca_layer.cross(x, self.kv_linear(tokens))
        self.ca_mlp(self.ca_ln(x), x)
        check_abort()
        for i, attn in enumerate(self.sa_layers):
            attn([self.ln1_layers[i](x)], x, windows=windows[i])
            self.mlp_layers[i](self.ln2_layers[i](x), x)
            check_abort()
        return x


class Perceiver(nn.Module):
    def __init__(self, context=512, local=True):
        super().__init__()
        self.blocks = nn.ModuleList(PerceiverBlock(512 if local else 1024, context, local) for _ in range(6 if local else 4))

    def forward(self, x, tokens, progress, coords=None):
        windows = (None, None) if coords is None else (Windows(coords, 0), Windows(coords, 4))
        for block in self.blocks:
            x = block(x, tokens, windows)
            progress()
        return x


class FinalLayer(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.norm_final = nn.LayerNorm(512, eps=1e-6)
        self.linear = nn.Linear(512, out)

    def forward(self, x):
        return self.linear(self.norm_final(x))


class VoxelDecoder(nn.Module):
    """The tokenizer and the mesh fine-tune have different weights for this stage."""
    def __init__(self):
        super().__init__()
        self.input_linear = nn.Linear(32, 512)
        self.net = nn.Module()
        self.net.init_query = nn.Parameter(torch.empty(16, 16, 16, 512))
        self.net.zyx_pos_encoder = Fourier(128)
        self.net.init_query_linear = nn.Linear(771, 512)
        self.net.encoder = Perceiver(local=False)
        self.final_layer = FinalLayer(8)

    def forward(self, tokens, progress):
        axis = (torch.arange(16, device=tokens.device) + 0.5) / 8 - 1
        zyx = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(1, -1, 3)
        coords = torch.cat((zyx, self.net.zyx_pos_encoder(zyx)), dim=-1)
        query = self.net.init_query.view(1, -1, 512)
        x = self.net.init_query_linear(coords.to(query.dtype)) + query
        x = self.net.encoder(x, self.input_linear(tokens.to(query.dtype)), progress)
        return self.final_layer(x).view(1, 16, 16, 16, 8).permute(0, 4, 1, 2, 3).float()


def output_mlp(dim, out, layers=1):
    modules = []
    for _ in range(layers):
        modules.extend((nn.LayerNorm(dim, eps=1e-6), SwiGLU(dim)))
        dim = 512
    return nn.Sequential(*modules, FinalLayer(out))


class PointDecoder(nn.Module):
    def __init__(self, splats):
        super().__init__()
        self.splats = splats
        self.xyz_encoding = Fourier(32)
        self.point_linear = nn.Linear(195, 512)
        self.point_mlp = output_mlp(512, 512)
        self.perceiver = Perceiver(context=32 if splats else 512)
        if splats:
            self.gs_output_shape_mlp = output_mlp(512, 64 * 10)
            self.gs_output_color_mlp = output_mlp(512, 64 * 49)
        else:
            self.latent_mlp = output_mlp(32, 512)
            self.shape_mlp = output_mlp(512, 32, 2)
            self.material_mlp = output_mlp(544, 32, 2)
            for name in ("shape_mean", "shape_std", "material_mean", "material_std"):
                self.register_buffer("ovoxel_" + name, torch.empty(32))

    def forward(self, tokens, coords, progress, material=False):
        xyz = (coords.float() + 0.5) / 32 - 1
        if not self.splats:
            xyz = xyz / 0.99999
        points = torch.cat((xyz, self.xyz_encoding(xyz)), dim=-1)
        dtype = self.point_linear.bias.dtype
        query = self.point_mlp(self.point_linear(points.to(dtype)))[None]
        tokens = tokens.to(dtype)
        x = self.perceiver(query, tokens if self.splats else self.latent_mlp(tokens), progress, coords)[0]
        if self.splats:
            shape = self.gs_output_shape_mlp(x).view(-1, 64, 10).float()
            color = self.gs_output_color_mlp(x).view(-1, 49).float()
            return gaussians(xyz, shape, color)
        shape = self.shape_mlp(x)
        texture = None
        if material:
            texture = self.material_mlp(torch.cat((x, shape), dim=-1))
            texture = texture.float() * self.ovoxel_material_std + self.ovoxel_material_mean
        return shape.float() * self.ovoxel_shape_std + self.ovoxel_shape_mean, texture


def gaussians(xyz, shape, color):
    """64 Gaussians per cell. Rotate positions, orientations and all three bands of view-dependent colour
    by -90 degrees around X (LiTo Z-up to glTF Y-up). The SH transform substitutes (x, -z, y) in the real SH basis."""
    pos = (xyz[:, None] + (shape[..., :3].sigmoid() * 2 - 1) * 0.05).view(-1, 3)
    x, y, z = pos.unbind(-1)
    w, i, j, k = F.normalize(shape[..., 3:7].reshape(-1, 4), dim=-1).unbind(-1)
    scales = (shape[..., 7:].reshape(-1, 3).sigmoid().mul_(0.01).square_() + 1e-6).sqrt_()
    s = color[:, 1:].view(-1, 16, 3).unbind(1)
    a, b, c, d = math.sqrt(3) / 2, math.sqrt(10) / 4, math.sqrt(6) / 4, math.sqrt(15) / 4
    rest = torch.stack((-s[2], s[1], s[3], -s[7], -s[5], -0.5*s[6] - a*s[8], s[4], -a*s[6] + 0.5*s[8],
                        b*s[12] - c*s[14], -s[10], c*s[12] + b*s[14], -b*s[9] - c*s[11], -0.25*s[13] - d*s[15],
                        c*s[9] - b*s[11], -d*s[13] + 0.25*s[15]), dim=1)
    return dict(means=torch.stack((x, z, -y), dim=1), scales=scales, rotations=torch.stack((w+i, i-w, j+k, k-j), dim=1) * math.sqrt(0.5),
                opacities=(color[:, 0] + 0.1).sigmoid(), sh_dc=s[0], sh_rest=rest)
