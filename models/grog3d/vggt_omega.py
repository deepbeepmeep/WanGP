# VGGT-Omega camera and depth model, inference port of the copy vendored by facebookresearch/grog3d (third_party/vggt-omega:
# models/{vggt_omega,aggregator}.py, models/heads/{camera_head,dense_head,utils}.py, models/layers/*, utils/{pose_enc,rotation}.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# WanGP changes: inference only; the q/k/v projections split at load and attention through shared.attention_kit; the k-masked qkv biases
# applied once in the WanGP checkpoint; RoPE tables computed once per forward; in-place residuals and the FFN through shared ops; exact
# (SDPA) attention whatever the attention mode, as upstream's FlashAttention;
# the upstream precision made explicit: the trunk under BF16 autocast with an FP32 residual stream, the heads in FP32 (upstream runs
# them with autocast disabled; their weights are stored in BF16 and computed in FP32).
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from models.worldmirror.heads import uv_embedding
from shared import attention_kit
from shared.kernels import ops
from shared.utils.phase_progress import check_abort

PATCH = 16
DINO_PREFIX = 5  # class token + 4 storage tokens
PREFIX = 17  # camera token + 16 registers of each view
CACHED_LAYERS = (4, 11, 17, 23)
REGISTER_ONLY_LAYERS = (2, 6, 9, 14, 20)  # inter-frame blocks over the camera and register tokens only
HEAD_FRAMES = 8  # views per dense-head pass (upstream frames_chunk_size)
RESNET_MEAN, RESNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
EXACT_ATTENTION = "sdpa"  # the scene cube and every point follow VGGT: INT8 q/k (SageAttention) made the room cube 2 % smaller


def autocast(device, dtype):
    """Upstream's CUDA autocast; on the CPU (reference checks with FP32 weights) the modules run in their own dtype."""
    return torch.autocast(device.type, dtype=dtype) if device.type == "cuda" else nullcontext()


def rope_table(height, width, periods, prefix):
    """RopePositionEmbedding with "max" coordinates of a height x width patch grid after `prefix` unrotated tokens: (1, tokens, 1,
    head_dim / 2, 2) FP32 cosine / sine of the split-half channel pairs."""
    side, device = max(height, width), periods.device
    axes = [torch.arange(0.5, n, dtype=torch.float32, device=device) / side for n in (height, width)]
    coords = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 1) * 2.0 - 1.0
    angles = (2 * math.pi * coords[:, :, None] / periods.float()[None, None]).flatten(1, 2)
    angles = torch.cat((angles.new_zeros(prefix, angles.shape[1]), angles))
    return torch.stack((angles.cos(), angles.sin()), dim=-1)[None, :, None]


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim))


class Mlp(nn.Module):
    def __init__(self, dim, hidden, out=None):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, out or dim)


class Attention(nn.Module):
    def __init__(self, dim, heads, qk_norm):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.q, self.k, self.v, self.proj = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-5) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-5) if qk_norm else None


class Block(nn.Module):
    """SelfAttentionBlock: pre-norm attention and GELU MLP with layer scales, added in place to the FP32 residual x; the optional q/k
    LayerNorms run before the split-half RoPE."""

    def __init__(self, dim, heads=16, qk_norm=False):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-5), nn.LayerNorm(dim, eps=1e-5)
        self.attn = Attention(dim, heads, qk_norm)
        self.ls1, self.ls2 = LayerScale(dim), LayerScale(dim)
        self.mlp = Mlp(dim, 4 * dim)

    def forward(self, x, rope, compute_dtype):
        attn = self.attn

        def norm_rope(query, key, group):
            for projected, norm in ((query, attn.q_norm), (key, attn.k_norm)):
                if projected is None:
                    continue
                if rope is not None:
                    ops.rounded_norm_rope_(projected, rope, norm)
                elif norm is not None:
                    attention_kit.rows_(projected, lambda part, first, last, norm=norm: norm(part).to(part.dtype))

        attention_kit.qkv_attention([self.norm1(x).to(compute_dtype)], attn.q, attn.k, attn.v, attn.heads, attn.head_dim, norm_rope, out_proj=attn.proj,
                                    residual=x, gate=self.ls1.gamma.float(), force_attention=EXACT_ATTENTION)
        ops.mlp([self.norm2(x).to(compute_dtype)], self.mlp.fc1, self.mlp.fc2, "gelu_erf", residual=x, gate=self.ls2.gamma.float())
        check_abort()
        return x


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH, stride=PATCH)


class DinoEncoder(nn.Module):
    """DINOv3 ViT-L/16 (class and 4 storage tokens, RoPE): the normalized patch tokens of each view."""

    def __init__(self, dim=1024, depth=24):
        super().__init__()
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
        self.storage_tokens = nn.Parameter(torch.empty(1, DINO_PREFIX - 1, dim))
        self.rope_embed = nn.Module()
        self.rope_embed.register_buffer("periods", torch.empty(dim // 16 // 4, dtype=torch.float32))
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-5)

    def forward(self, images, compute_dtype, progress=None):
        """images: normalized FP32 (views, 3, H, W) -> FP32 (views, patches, dim)."""
        patches = self.patch_embed.proj(images.to(compute_dtype)).flatten(2).transpose(1, 2)
        views = len(patches)
        x = torch.cat((self.cls_token.float().expand(views, -1, -1), self.storage_tokens.float().expand(views, -1, -1), patches.float()), dim=1)
        del patches
        rope = rope_table(images.shape[-2] // PATCH, images.shape[-1] // PATCH, self.rope_embed.periods, DINO_PREFIX)
        for block in self.blocks:
            block(x, rope, compute_dtype)
            if progress is not None:
                progress()
        return self.norm(x[:, DINO_PREFIX:]).float()


class Aggregator(nn.Module):
    """Alternating frame and inter-frame attention over the views; returns the camera tokens of the last layer and, for the dense head,
    the concatenated frame and inter-frame tokens (views, tokens, 2 * dim) FP32 of the cached layers."""

    def __init__(self, dim=1024, depth=24):
        super().__init__()
        self.patch_embed = DinoEncoder(dim)
        self.rope_embed = nn.Module()
        self.rope_embed.register_buffer("periods", torch.empty(dim // 16 // 4, dtype=torch.float32))
        self.frame_blocks = nn.ModuleList(Block(dim, qk_norm=True) for _ in range(depth))
        self.inter_frame_blocks = nn.ModuleList(Block(dim, qk_norm=True) for _ in range(depth))
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, dim))
        self.register_token = nn.Parameter(torch.empty(1, 2, PREFIX - 1, dim))

    @property
    def layer_count(self):
        return len(self.patch_embed.blocks) + len(self.frame_blocks)

    def forward(self, images, compute_dtype, progress=None):
        views, _, height, width = images.shape
        mean, std = (torch.tensor(value, dtype=torch.float32, device=images.device).view(1, 3, 1, 1) for value in (RESNET_MEAN, RESNET_STD))
        patches = self.patch_embed((images - mean) / std, compute_dtype, progress)
        dim = patches.shape[-1]

        def per_view(token):  # the first view takes token[:, 0], the others token[:, 1]
            token = token.float()
            return torch.cat((token[:, :1], token[:, 1:].expand(1, views - 1, *token.shape[2:])), dim=1).reshape(views, *token.shape[2:])

        x = torch.cat((per_view(self.camera_token), per_view(self.register_token), patches), dim=1)
        del patches
        tokens = x.shape[1]
        rope = rope_table(height // PATCH, width // PATCH, self.rope_embed.periods, PREFIX)
        outputs = []
        for layer, (frame_block, inter_block) in enumerate(zip(self.frame_blocks, self.inter_frame_blocks)):
            frame_block(x, rope, compute_dtype)
            if layer in CACHED_LAYERS:
                outputs.append(x.new_empty(views, tokens, 2 * dim))
                outputs[-1][..., :dim].copy_(x)
            if layer in REGISTER_ONLY_LAYERS:
                special = x[:, :PREFIX].clone(memory_format=torch.contiguous_format).view(1, views * PREFIX, dim)  # updated in place apart from x
                x[:, :PREFIX].copy_(inter_block(special, None, compute_dtype).view(views, PREFIX, dim))
                del special
            else:
                inter_block(x.view(1, views * tokens, dim), None, compute_dtype)
            if layer in CACHED_LAYERS:
                outputs[-1][..., dim:].copy_(x)
            if progress is not None:
                progress()
        camera_tokens = outputs[-1][:, 0].clone()
        return camera_tokens, outputs


class CameraHead(nn.Module):
    """Camera codes (translation, quaternion, vertical and horizontal fields of view) from the camera and register tokens of the last
    layer, which attend across the views in a 4-block trunk."""

    def __init__(self, dim=2048):
        super().__init__()
        self.token_norm = nn.LayerNorm(dim, eps=1e-5)
        self.trunk = nn.ModuleList(Block(dim) for _ in range(4))
        self.trunk_norm = nn.LayerNorm(dim, eps=1e-5)
        self.camera_branch = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 9))

    def forward(self, special):
        """special: (views, PREFIX, dim) FP32 -> (views, 9) FP32."""
        views, prefix, dim = special.shape
        x = self.token_norm(special).reshape(1, views * prefix, dim).float()
        for block in self.trunk:
            block(x, None, torch.float32)
        raw = self.camera_branch(self.trunk_norm(x.view(views, prefix, dim)[:, 0]))
        return torch.cat((raw[..., :7], F.relu(raw[..., 7:]) + 0.01), dim=-1)


class ResidualConvUnit(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, 1, 1)
        self.conv2 = nn.Conv2d(features, features, 3, 1, 1)

    def forward(self, x):
        return self.conv2(F.relu(self.conv1(F.relu(x)))) + x


class FeatureFusionBlock(nn.Module):
    def __init__(self, features, has_residual=True):
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, 1)
        self.resConfUnit1 = ResidualConvUnit(features) if has_residual else None
        self.resConfUnit2 = ResidualConvUnit(features)

    def forward(self, x, residual=None, size=None):
        if residual is not None:
            x = x + self.resConfUnit1(residual)
        x = self.resConfUnit2(x)
        if tuple(x.shape[-2:]) != tuple(size):
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class DenseHead(nn.Module):
    """Depth and confidence of every pixel from the cached layers: 1x1 projections resized to 1/4, 1/8, 1/16 and 1/32 of the image, a
    RefineNet fusion at 1/4 and a 4x4 pixel shuffle."""

    def __init__(self, dim=2048, features=256, out_channels=(256, 512, 1024, 1024)):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.projects = nn.ModuleList(nn.Conv2d(dim, channels, 1) for channels in out_channels)
        self.resize_layers = nn.ModuleList([nn.ConvTranspose2d(out_channels[0], out_channels[0], 4, 4), nn.ConvTranspose2d(out_channels[1], out_channels[1], 2, 2),
                                            nn.Identity(), nn.Conv2d(out_channels[3], out_channels[3], 3, 2, 1)])
        self.scratch = nn.Module()
        for index, channels in enumerate(out_channels, 1):
            setattr(self.scratch, f"layer{index}_rn", nn.Conv2d(channels, features, 3, 1, 1, bias=False))
        for index in range(1, 5):
            setattr(self.scratch, f"refinenet{index}", FeatureFusionBlock(features, has_residual=index != 4))
        self.proj = nn.Conv2d(features, (PATCH // 4) ** 2, 1)
        self.proj_conf = nn.Conv2d(features, (PATCH // 4) ** 2, 1)

    def forward(self, features, height, width):
        """features: per cached layer (frames, patches, 2 * dim) FP32 -> depth, confidence (frames, height, width) FP32."""
        rows, columns = height // PATCH, width // PATCH
        scaled = []
        for project, resize, tokens in zip(self.projects, self.resize_layers, features):
            x = self.norm(tokens).permute(0, 2, 1).reshape(len(tokens), -1, rows, columns)
            x = project(x)
            x = resize(x + uv_embedding(rows, columns, x.shape[1], width / height, x.device))
            scaled.append(x)
        scratch = self.scratch
        layers = [getattr(scratch, f"layer{index}_rn")(x) for index, x in enumerate(scaled, 1)]
        del scaled
        out = scratch.refinenet4(layers[3], size=layers[2].shape[2:])
        out = scratch.refinenet3(out, layers[2], size=layers[1].shape[2:])
        out = scratch.refinenet2(out, layers[1], size=layers[0].shape[2:])
        out = scratch.refinenet1(out, layers[0], size=layers[0].shape[2:])
        del layers
        out = out + uv_embedding(out.shape[-2], out.shape[-1], out.shape[1], width / height, out.device)
        depth = F.pixel_shuffle(self.proj(out), PATCH // 4)[:, 0].float().exp()
        confidence = F.pixel_shuffle(self.proj_conf(out), PATCH // 4)[:, 0].float().exp().add_(1.0)
        return depth, confidence


def quaternion_to_matrix(quaternion):
    """XYZW quaternions (..., 4) -> rotation matrices (..., 3, 3) (upstream quat_to_mat)."""
    i, j, k, r = torch.unbind(quaternion, -1)
    two_s = 2.0 / (quaternion * quaternion).sum(-1)
    matrix = torch.stack((1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
                          two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
                          two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)), -1)
    return matrix.reshape(quaternion.shape[:-1] + (3, 3))


def encoding_to_camera(pose_encoding, height, width):
    """Pose encodings (views, 9) -> world-to-camera extrinsics (views, 3, 4) and pinhole intrinsics (views, 3, 3), OpenCV axes."""
    extrinsics = torch.cat((quaternion_to_matrix(pose_encoding[..., 3:7]), pose_encoding[..., :3, None]), dim=-1)
    intrinsics = torch.zeros(pose_encoding.shape[:-1] + (3, 3), device=pose_encoding.device)
    intrinsics[..., 0, 0] = (width / 2.0) / torch.tan(pose_encoding[..., 8] / 2.0)
    intrinsics[..., 1, 1] = (height / 2.0) / torch.tan(pose_encoding[..., 7] / 2.0)
    intrinsics[..., 0, 2], intrinsics[..., 1, 2], intrinsics[..., 2, 2] = width / 2, height / 2, 1.0
    return extrinsics, intrinsics


class VGGTOmega(nn.Module):
    """Depth, confidence, cameras and camera tokens of a set of unposed views (the first one is the reference)."""

    def __init__(self, dim=1024):
        super().__init__()
        self.aggregator = Aggregator(dim)
        self.camera_head = CameraHead(2 * dim)
        self.dense_head = DenseHead(2 * dim)

    def forward(self, images, compute_dtype=torch.bfloat16, progress=None):
        """images: (views, 3, H, W) FP32 in [0, 1], H and W multiples of 16. Returns a dict of FP32 tensors: depth and confidence
        (views, H, W), extrinsics (views, 3, 4), intrinsics (views, 3, 3) and camera_tokens (views, 2 * dim)."""
        height, width = images.shape[-2:]
        with autocast(images.device, compute_dtype):
            camera_tokens, features = self.aggregator(images, compute_dtype, progress)
        with autocast(images.device, torch.float32):
            pose = self.camera_head(features[-1][:, :PREFIX])
            depth, confidence = [], []
            for first in range(0, len(images), HEAD_FRAMES):
                part = [layer[first:first + HEAD_FRAMES, PREFIX:] for layer in features]
                d, c = self.dense_head(part, height, width)
                depth.append(d)
                confidence.append(c)
                check_abort()
        del features
        extrinsics, intrinsics = encoding_to_camera(pose.float(), height, width)
        return {"depth": torch.cat(depth), "confidence": torch.cat(confidence), "extrinsics": extrinsics, "intrinsics": intrinsics,
                "camera_tokens": camera_tokens}
