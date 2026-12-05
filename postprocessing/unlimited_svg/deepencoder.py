# Adapted from Unlimited-SVG (https://github.com/baidu/Unlimited-SVG, deepencoder.py and modeling_unlimitedsvg.py), Copyright (c) 2026 Baidu,
# MIT License (see LICENSE-UNLIMITED-SVG), itself built on DeepSeek-OCR's DeepEncoder and Segment Anything's ViT.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""DeepEncoder of Unlimited-SVG: a SAM ViT-B (windowed and global attention with decomposed relative positions) reads the padded 2048 x 2048
image, two strided convolutions bring its features to 32 x 32 x 1024, a CLIP-L transformer reads them as its patch embeddings, and a linear
projector maps both outputs (2048 channels) to the decoder's 1280. Only the global view is kept (crop_mode off, as the release's inference).

Rounding follows the release's bfloat16 autocast: BF16 weights and activations, the CLIP residual stream in float32 (its pre-norm returns float32
under autocast), interpolated position tables computed in float32."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from shared.attention import pay_attention

IMAGE_SIZE = 2048
PATCH = 16  # SAM patches: 128 x 128 at 2048
QUERY_CHUNK = 1024  # global SAM attention by chunks of queries: the relative-position bias of a chunk is 12 x 1024 x 16384 BF16 values (400 MB)


def _interpolate(table, size, mode):
    # position tables resized in float32, as the release (bicubic with antialiasing for 2-D grids, linear for 1-D relative tables)
    return F.interpolate(table.float(), size=size, mode=mode, **({"antialias": True, "align_corners": False} if mode == "bicubic" else {})).to(table.dtype)


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


def _rel_pos(q_size, k_size, rel_pos):
    distance = 2 * max(q_size, k_size) - 1
    if rel_pos.shape[0] != distance:
        rel_pos = _interpolate(rel_pos.reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1), distance, "linear").reshape(-1, distance).permute(1, 0)
    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    return rel_pos[((q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)).long()]


class SamAttention(nn.Module):
    def __init__(self, dim, heads, input_size):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, dim // heads))
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, dim // heads))

    def forward(self, x):
        B, H, W, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, H * W, 3, self.heads, -1).permute(2, 0, 3, 1, 4).reshape(3, B * self.heads, H * W, -1).unbind(0)
        Rh, Rw = _rel_pos(H, H, self.rel_pos_h), _rel_pos(W, W, self.rel_pos_w)
        q4, k, v = q.view(B, self.heads, H * W, -1), k.view(B, self.heads, H * W, -1), v.view(B, self.heads, H * W, -1)
        out = torch.empty_like(q4)
        r_q = q.reshape(B * self.heads, H, W, -1)
        rows = max(1, QUERY_CHUNK // W)  # whole rows of queries per chunk
        for start in range(0, H, rows):
            stop = min(H, start + rows)
            # the decomposed relative bias of these query rows only: (rel_h + rel_w) over every key
            rel_h = torch.einsum("bhwc,hkc->bhwk", r_q[:, start:stop], Rh[start:stop]).unsqueeze(-1)
            rel_w = torch.einsum("bhwc,wkc->bhwk", r_q[:, start:stop], Rw).unsqueeze(-2)
            bias = (rel_h + rel_w).reshape(B, self.heads, (stop - start) * W, H * W)
            out[:, :, start * W:stop * W] = F.scaled_dot_product_attention(q4[:, :, start * W:stop * W], k, v, attn_mask=bias)
            bias = rel_h = rel_w = None
        x = out.view(B, self.heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(x)


class MLPBlock(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.lin1 = nn.Linear(dim, hidden)
        self.lin2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.lin2(F.gelu(self.lin1(x)))


def _window_partition(x, size):
    B, H, W, C = x.shape
    pad_h, pad_w = (size - H % size) % size, (size - W % size) % size
    if pad_h or pad_w:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // size, size, Wp // size, size, C).permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, size, size, C)
    return x, (Hp, Wp)


def _window_unpartition(windows, size, padded, hw):
    (Hp, Wp), (H, W) = padded, hw
    B = windows.shape[0] // (Hp * Wp // size // size)
    x = windows.view(B, Hp // size, Wp // size, size, size, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    return x[:, :H, :W, :].contiguous() if Hp > H or Wp > W else x


class SamBlock(nn.Module):
    def __init__(self, dim, heads, window, input_size):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SamAttention(dim, heads, input_size if window == 0 else (window, window))
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLPBlock(dim, dim * 4)
        self.window = window

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.window > 0:
            H, W = x.shape[1], x.shape[2]
            x, padded = _window_partition(x, self.window)
        x = self.attn(x)
        if self.window > 0:
            x = _window_unpartition(x, self.window, padded, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH, stride=PATCH)

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


class SamEncoder(nn.Module):
    """SAM ViT-B as configured by DeepEncoder: 12 blocks of 768 channels, global attention in blocks 2, 5, 8, 11, windows of 14 elsewhere."""
    def __init__(self, dim=768, depth=12, heads=12, global_blocks=(2, 5, 8, 11), window=14, trained_size=1024):
        super().__init__()
        grid = trained_size // PATCH
        self.patch_embed = PatchEmbed(dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid, grid, dim))
        self.blocks = nn.ModuleList(SamBlock(dim, heads, 0 if index in global_blocks else window, (grid, grid)) for index in range(depth))
        self.neck = nn.Sequential(nn.Conv2d(dim, 256, kernel_size=1, bias=False), LayerNorm2d(256), nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False), LayerNorm2d(256))
        self.net_2 = nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x, check_abort=None):
        x = self.patch_embed(x)
        pos = self.pos_embed
        if pos.shape[1] != x.shape[1]:
            pos = _interpolate(pos.permute(0, 3, 1, 2), (x.shape[1], x.shape[1]), "bicubic").permute(0, 2, 3, 1)
        x = x + pos
        for block in self.blocks:
            x = block(x)
            if check_abort is not None:
                check_abort()
        x = self.neck(x.permute(0, 3, 1, 2))
        return self.net_3(self.net_2(x))


class ClipAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = self.qkv_proj(x).view(B, N, 3, self.heads, -1).unbind(2)
        qkv = [q, k, v]
        q = k = v = None
        # exact attention, as the release: CLIP amplifies rounding (its BF16 output is ~12 % from FP32), quantized attention adds to it, and
        # the encoder runs once per image (1025 tokens)
        return self.out_proj(pay_attention(qkv, force_attention="sdpa").reshape(B, N, -1))


class ClipFeedForward(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        x = self.fc1(x)
        return self.fc2(x * torch.sigmoid(1.702 * x))


class ClipBlock(nn.Module):
    def __init__(self, dim, heads, hidden):
        super().__init__()
        self.self_attn = ClipAttention(dim, heads)
        self.mlp = ClipFeedForward(dim, hidden)
        self.layer_norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.layer_norm2 = nn.LayerNorm(dim, eps=1e-5)

    def forward(self, x):
        # float32 residual stream (the release's autocast), BF16 sublayers
        dtype = self.layer_norm1.weight.dtype
        x = x + self.self_attn(_layer_norm(self.layer_norm1, x).to(dtype))
        return x + self.mlp(_layer_norm(self.layer_norm2, x).to(dtype))


def _layer_norm(norm, x):
    return F.layer_norm(x.float(), norm.normalized_shape, norm.weight.float(), norm.bias.float(), norm.eps)


class ClipEmbeddings(nn.Module):
    def __init__(self, dim=1024, image_size=224, patch=14):
        super().__init__()
        self.class_embedding = nn.Parameter(torch.zeros(dim))
        self.patch_embedding = nn.Conv2d(3, dim, kernel_size=patch, stride=patch, bias=False)  # unused: the patches are SAM's features
        self.position_embedding = nn.Embedding((image_size // patch) ** 2 + 1, dim)

    def forward(self, patch_embeds):
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        embeddings = torch.cat([self.class_embedding.expand(patch_embeds.shape[0], 1, -1), patch_embeds], dim=1)
        table = self.position_embedding.weight
        cls, grid = table[:1], table[1:]
        source, target = int(math.sqrt(grid.shape[0])), int(math.sqrt(embeddings.shape[1] - 1))
        if source != target:
            grid = _interpolate(grid.view(1, source, source, -1).permute(0, 3, 1, 2), (target, target), "bicubic").permute(0, 2, 3, 1).reshape(target * target, -1)
        return embeddings + torch.cat([cls, grid], dim=0)[None]


class ClipEncoder(nn.Module):
    """CLIP-L/14 (24 blocks of 1024 channels, quick GELU) reading SAM's features as its patch embeddings."""
    def __init__(self, dim=1024, depth=24, heads=16, hidden=4096):
        super().__init__()
        self.embeddings = ClipEmbeddings(dim)
        self.pre_layrnorm = nn.LayerNorm(dim, eps=1e-5)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(ClipBlock(dim, heads, hidden) for _ in range(depth))

    def forward(self, sam_features, check_abort=None):
        x = _layer_norm(self.pre_layrnorm, self.embeddings(sam_features))
        for layer in self.transformer.layers:
            x = layer(x)
            if check_abort is not None:
                check_abort()
        return x


class Projector(nn.Module):
    def __init__(self, input_dim=2048, embed=1280):
        super().__init__()
        self.layers = nn.Linear(input_dim, embed)


class DeepEncoder(nn.Module):
    """forward(pixels [1, 3, 2048, 2048] normalized to [-1, 1]) -> the 1057 embeddings of the image tokens: 32 rows of 32 features and a row
    separator, then the view separator."""
    def __init__(self, embed=1280):
        super().__init__()
        self.sam_model = SamEncoder()
        self.vision_model = ClipEncoder()
        self.projector = Projector(2048, embed)
        self.image_newline = nn.Parameter(torch.zeros(embed))
        self.view_seperator = nn.Parameter(torch.zeros(embed))

    def forward(self, pixels, check_abort=None):
        dtype = self.image_newline.dtype
        sam = self.sam_model(pixels.to(dtype), check_abort)
        clip = self.vision_model(sam, check_abort)
        # float32 CLIP output beside the BF16 SAM features (the release's autocast concatenates in float32), projected in BF16
        features = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1).float()), dim=-1).to(dtype)
        clip = sam = None
        features = self.projector.layers(features)[0]
        side = int(math.isqrt(features.shape[0]))
        features = torch.cat([features.view(side, side, -1), self.image_newline[None, None, :].expand(side, 1, -1)], dim=1).view(-1, features.shape[-1])
        return torch.cat([features, self.view_seperator[None, :]], dim=0)


def image_token_count(image_size=IMAGE_SIZE):
    side = math.ceil(image_size // PATCH / 4)
    return (side + 1) * side + 1
