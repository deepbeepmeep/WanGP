# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-objects, f91db41.
"""Camera recovery, shared register DINO features and point-map patch conditioning."""
# MoGe head adapted from microsoft/MoGe, MIT, see ../recon3d/LICENSE_MoGe.
import math

import torch
from torch import nn
import torch.nn.functional as F

from models.flito.transformer import Dino
from models.recon3d.dinov2 import DinoV2
from models.recon3d.moge2 import normalized_view_plane_uv, recover_focal_shift
from shared import attention_kit
from shared.utils.phase_progress import check_abort


def imagenet(x):
    return (x - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor([.229, .224, .225])[:, None, None]


def conv3(a, b):
    return nn.Conv2d(a, b, 3, padding=1, padding_mode="replicate")


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(nn.GroupNorm(1, c), nn.ReLU(), conv3(c, c * 2),
                                    nn.GroupNorm(c // 16, c * 2), nn.ReLU(), conv3(c * 2, c))

    def forward(self, x):
        return x + self.layers(x)


class MoGe(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = DinoV2(1024, 24, 16)
        self.head = nn.Module()
        self.head.projects = nn.ModuleList(nn.Conv2d(1024, 512, 1) for _ in range(4))
        self.head.upsample_blocks = nn.ModuleList(
            nn.Sequential(nn.Sequential(nn.ConvTranspose2d(a + 2, b, 2, 2), conv3(b, b)), Residual(b), Residual(b))
            for a, b in ((512, 256), (256, 128), (128, 64)))
        self.head.output_block = nn.ModuleList(nn.Sequential(conv3(66, 32), nn.ReLU(), nn.Conv2d(32, c, 1)) for c in (3, 1))

    @staticmethod
    def output_map(block, x):
        # A full 66-channel 3x3 convolution can request over 6 GiB of cuDNN workspace.
        # Only the first layer sees neighbours. Keep one extra row on either side.
        height, width = x.shape[-2:]
        rows = max(1, (48 << 10) // width)
        parts = []
        for top in range(0, height, rows):
            check_abort()
            first, last = max(0, top - 1), min(height, top + rows + 1)
            part = block(x[:, :, first:last])
            parts.append(part[:, :, top - first:top - first + rows])
        return torch.cat(parts, dim=2)

    def forward(self, rgb):
        h, w = rgb.shape[-2:]
        ratio = math.sqrt((2551 * 196) / (h * w))
        height, width = max(14, int(h * ratio)), max(14, int(w * ratio))
        rows, cols = height // 14, width // 14
        x = imagenet(F.interpolate(rgb[None], (height, width), mode="bicubic", align_corners=False, antialias=True))
        x = F.interpolate(x, (rows * 14, cols * 14), mode="bilinear", align_corners=False, antialias=True)
        layers = self.backbone(x.to(torch.bfloat16), (20, 21, 22, 23), check_abort)
        x = sum(project(self.backbone.norm(layer[:, 1:]).transpose(1, 2).reshape(1, 1024, rows, cols))
                for layer, project in zip(layers, self.head.projects))
        del layers

        def append_uv(t):
            uv = normalized_view_plane_uv(t.shape[3], t.shape[2], width / height, torch.float32, t.device)
            return torch.cat((t, uv.permute(2, 0, 1)[None].to(t.dtype)), 1)

        for block in self.head.upsample_blocks:
            x = block(append_uv(x))
            check_abort()
        x = append_uv(F.interpolate(x, (height, width), mode="bilinear", align_corners=False))
        raw, mask = (F.interpolate(self.output_map(out, x).float(), (h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
                     for out in self.head.output_block)
        z = raw[..., 2:].exp()
        points = torch.cat((raw[..., :2] * z, z), -1)
        valid = (mask[..., 0] > .5) & points.isfinite().all(-1)
        focal, shift = recover_focal_shift(points, valid)
        points[..., 2].add_(shift)
        points[..., :2].neg_()  # OpenCV to the left/up/forward camera used by SAM
        points.masked_fill_(~valid[..., None], float("nan"))
        return points, focal * math.hypot(w, h) / 2


def views(rgb, mask, points):
    """Object-centric SSI coordinates. Both views use the same origin and scale."""
    y, x = torch.where(mask)
    if not len(y):
        raise ValueError("The selection is empty. Select an object in Magic Object Picker.")
    left, top, right, bottom = (int(t) for t in (x.min(), y.min(), x.max(), y.max()))
    radius = max(1, int(max(right - left, bottom - top) * 1.2) // 2)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    shift = points[mask].nanmedian(dim=0).values
    if not shift.isfinite().all():
        raise ValueError("No depth could be estimated inside this selection. Include more of the object.")
    xyz = points - shift
    scale = xyz.abs().amax(-1).nanmedian().clamp_min(1e-6)
    xyz = xyz.div_(scale).permute(2, 0, 1)
    h, w = mask.shape
    side = max(h, w)

    def pair(t, mode):
        l, r, a, b = int(cx - radius), int(cx + radius), int(cy - radius), int(cy + radius)
        crop = F.pad(t, (-l, r - w, -a, b - h))
        full = F.pad(t, ((side - w) // 2, (side - w + 1) // 2, (side - h) // 2, (side - h + 1) // 2))
        return torch.cat([F.interpolate(i[None], (518, 518), mode=mode, antialias=mode == "bilinear") for i in (crop, full)])

    pixels = torch.cat((pair(rgb, "bilinear"), pair(mask[None].float(), "nearest").expand(-1, 3, -1, -1)))
    return imagenet(pixels).to(torch.bfloat16), pair(xyz, "nearest"), shift, scale


class Vision(Dino):
    def forward(self, pixels):
        x = self.embeddings(pixels)
        x = torch.cat((x[:, :1], self.register_tokens.expand(len(x), -1, -1), x[:, 1:]), dim=1)
        for block in self.layer:
            x = block(x)
            check_abort()
        return x


class PointBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = (nn.LayerNorm(512, eps=1e-6) for _ in range(2))
        self.attn, self.mlp = nn.Module(), nn.Module()
        self.attn.q, self.attn.k, self.attn.v, self.attn.proj = (nn.Linear(512, 512) for _ in range(4))
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(512, 1024), nn.Linear(1024, 512)

    def forward(self, x):
        a = self.attn
        x = attention_kit.qkv_attention([self.norm1(x)], a.q, a.k, a.v, 16, 32, lambda q, k, group: None,
                                        out_proj=a.proj, residual=x)
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class Points(nn.Module):
    def __init__(self):
        super().__init__()
        self.invalid_xyz_token = nn.Parameter(torch.empty(512))
        self.pos_embed = nn.Parameter(torch.empty(1, 512, 32, 32))
        self.pos_embed_window = nn.Parameter(torch.empty(1, 65, 512))
        self.cls_token = nn.Parameter(torch.empty(1, 1, 512))
        self.point_proj = nn.Linear(3, 512)
        self.blocks = nn.ModuleList([PointBlock()])

    def forward(self, xyz):
        xyz = F.interpolate(xyz, size=256, mode="nearest").permute(0, 2, 3, 1)
        x = self.point_proj(xyz.nan_to_num().to(self.cls_token.dtype))
        x = torch.where(xyz.isfinite().all(-1, keepdim=True), x, self.invalid_xyz_token)
        x = x.view(-1, 32, 8, 32, 8, 512).transpose(2, 3).reshape(-1, 64, 512)
        x = torch.cat((self.cls_token.expand(len(x), -1, -1), x), 1).add_(self.pos_embed_window)
        x = self.blocks[0](x)[:, 0].reshape(len(xyz), 1024, 512)
        return x + self.pos_embed.flatten(2).transpose(1, 2)


class Projection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.w1, self.w3 = (nn.Linear(width, 2816, bias=False) for _ in range(2))
        self.w2 = nn.Linear(2816, 1024, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Condition(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.idx_emb = nn.Parameter(torch.empty(3, 1024))
        self.projection_nets = nn.ModuleList(nn.Sequential(nn.LayerNorm(c), Projection(c)) for c in widths)

    def forward(self, *modalities):
        tokens = []
        for project, x in zip(self.projection_nets, modalities):
            tokens.append((project(x) + self.idx_emb[:2, None]).flatten(0, 1))
            check_abort()
        return torch.cat(tokens)[None]
