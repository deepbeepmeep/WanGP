# MoGe-3, adapted from microsoft/MoGe@74fbce054ebed49800de42d0ad0e83495065719a (MIT, see LICENSE_MoGe).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Known-FOV MoGe-3 with the WanGP DINOv2 backbone and single-view sparse convolutions."""
import json
import math

import torch
import torch.nn.functional as F
from mmgp import runtime
from scipy.optimize import least_squares
from torch import nn

from models.recon3d.dinov2 import QKV_SPLIT_MAP
from models.recon3d.moge2 import CONFIG_PATH, MoGe2, normalized_view_plane_uv
from models.trellis2.sparse import SparseConv3d, SparseTensor
from shared.kernels.dispatch import choose, cuda_inference
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort

try:
    from . import voxel_index
except (ImportError, OSError, RuntimeError):
    voxel_index = None


class SparseBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.conv1 = SparseConv3d(channels, channels)
        self.conv2 = SparseConv3d(channels, channels)

    def forward(self, x):
        h = self.conv1(x.replace(F.silu(self.norm1(x.feats).to(x.feats.dtype))))
        h = self.conv2(h.replace(F.silu(h.feats)))
        check_abort()
        return x.replace(h.feats + x.feats)


def pool(x):
    """Average active sites of each 2x2x2 cell. Keep the inverse for nearest upsampling."""
    y, u, z = (x.coords.long() >> 1).unbind(1)
    # Row-major codes with 16 bits for the column and 32 bits for nonnegative depth.
    cells, inverse, counts = torch.unique((y << 48) | (u << 32) | z, return_inverse=True, return_counts=True)
    coords = torch.stack((cells >> 48, (cells >> 32) & 65535, cells & 0xffffffff), 1).int()
    sums = x.feats.new_zeros((len(cells), x.feats.shape[1]), dtype=torch.float32)
    sums.index_add_(0, inverse, x.feats.float())
    return sums.div_(counts[:, None]).to(x.feats.dtype), coords, inverse


def transition(src, dst):
    layer = nn.Module()
    layer.linear = nn.Linear(src, dst)
    return layer


def image_neighbors(z):
    """One voxel per pixel before pooling. Match its nine adjacent depths without a spatial sort."""
    h, w = z.shape
    index = torch.arange(h * w, device=z.device, dtype=torch.int32).reshape(h, w)

    def windows(tensor):
        return F.pad(tensor, (1, 1, 1, 1), value=-1).unfold(0, 3, 1).unfold(1, 3, 1)

    depth = z[..., None] + torch.arange(-1, 2, device=z.device, dtype=torch.int32)
    same = windows(z)[..., None] == depth[:, :, None, None, :]
    return torch.where(same, windows(index)[..., None], -1).reshape(-1, 27)


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (32, 64, 128, 256, 512)
        self.input_proj = nn.Linear(3, 32)
        self.down_stages = nn.ModuleList(nn.Sequential(SparseBlock(c)) for c in widths)
        self.downsample_blocks = nn.ModuleList(transition(c, 2 * c) for c in widths[:-1])
        self.encoder_fuse = nn.Linear(1026, 512)
        self.fuse_proj = nn.Sequential(nn.Linear(1024, 512), nn.SiLU(), nn.Linear(512, 512))
        self.bottleneck_stage = nn.Sequential(SparseBlock(512))
        self.upsample_blocks = nn.ModuleList(transition(2 * c, c) for c in reversed(widths[:-1]))
        self.up_stages = nn.ModuleList(nn.Sequential(SparseBlock(c)) for c in reversed(widths[:-1]))
        self.out_proj = nn.Linear(32, 1)

    def forward(self, points, encoder):
        h, w, _ = points.shape
        z = (points[..., 2] * 256).round().int()
        z = z - z.min()
        y, u = torch.meshgrid(torch.arange(h, device=z.device, dtype=torch.int32),
                              torch.arange(w, device=z.device, dtype=torch.int32), indexing="ij")
        coords = torch.stack([y, u, z], -1).view(-1, 3)
        feats = self.input_proj(points.reshape(-1, 3).to(encoder.dtype))
        skips = []
        columns = choose("MoGe Depth Columns", owned_triton=voxel_index is not None and cuda_inference(coords, dtypes=(torch.int32,)))
        for i, stage in enumerate(self.down_stages):
            cache = {}
            if i == 0:
                cache["neighbors"] = image_neighbors(z)
            elif columns:
                cache["neighbors"] = voxel_index.neighbors(coords, h >> i, w >> i, i)
            x = stage(SparseTensor(feats, coords, cache).keep_neighbors())
            if i < len(self.downsample_blocks):
                pooled, coords, inverse = pool(x)
                skips.append((x, inverse))
                feats = self.downsample_blocks[i].linear(pooled)
        context = self.encoder_fuse(encoder.permute(1, 2, 0)[coords[:, 0], coords[:, 1]])
        x = self.bottleneck_stage(x.replace(self.fuse_proj(torch.cat([x.feats, context], 1))))
        for up, stage in zip(self.upsample_blocks, self.up_stages):
            skip, inverse = skips.pop()
            x = stage(skip.replace(up.linear(x.feats)[inverse] + skip.feats))
        return self.out_proj(x.feats).view(h, w).float()


def project(raw, valid, scale, fov=None):
    """Fit the shift on the 64x64 subsample for Orb's 90-degree square cameras."""
    height, width = valid.shape
    uv = normalized_view_plane_uv(width, height, 1., torch.float32, raw.device)
    z = raw[..., 2].exp()
    samples = torch.cat((uv, raw[..., :2] * z[..., None], z[..., None], valid[..., None]), -1)
    samples = F.interpolate(samples.permute(2, 0, 1)[None], (64, 64), mode="nearest")[0].flatten(1).T.cpu().numpy()
    samples = samples[samples[:, 5] > 0]
    shift = 0.
    focal = math.sqrt(0.5) if fov is None else math.sqrt(0.5) / math.tan(math.radians(fov) / 2)
    if len(samples) >= 2:
        def error(delta):
            return (focal * samples[:, 2:4] / (samples[:, 4:5] + delta) - samples[:, :2]).ravel()
        shift = float(least_squares(error, x0=0., ftol=1e-3, method="lm").x[0])
    depth = (z + shift) * scale
    if fov is not None:
        return depth
    return depth.abs() * torch.sqrt(1 + 2 * uv.square().sum(-1)), valid & (depth > 0)


class MoGe3(MoGe2):
    def __init__(self):
        with open(CONFIG_PATH, encoding="utf-8") as reader:
            super().__init__(json.load(reader))
        self.points_head.fp32_output = self.normal_head.fp32_output = False
        self.refiner = Refiner()
        # The checkpoint already contains split projections. MMGP still needs widths for fused LoRA deltas.
        attention = self.encoder.backbone.blocks[0].attn
        qkv = QKV_SPLIT_MAP["qkv"]
        widths = [getattr(attention, name).out_features for name in qkv["mapped_modules"]]
        self.split_linear_modules_map = {"qkv": {**qkv, "split_sizes": widths}}
        # MMGP normally prefetches consecutive siblings. Each decoder actually interleaves several lists.
        for stack in (self.neck, self.mask_head, self.normal_head, self.points_head):
            order = []
            for i, (projection, block) in enumerate(zip(stack.input_blocks, stack.res_blocks)):
                order.extend((projection, block))
                if stack.output_blocks is not None:
                    order.append(stack.output_blocks[i])
                if i < len(stack.resamplers):
                    order.append(stack.resamplers[i])
            # MMGP follows the calls through empty stacks and identity outputs too.
            for current, following in zip(order, order[1:]):
                runtime.next_block(current, following)
        ref = self.refiner
        order = [layer for pair in zip(ref.down_stages, ref.downsample_blocks) for layer in pair]
        order.extend((ref.down_stages[-1], ref.fuse_proj[0], ref.fuse_proj[2], ref.bottleneck_stage[0]))
        order.extend(layer for pair in zip(ref.upsample_blocks, ref.up_stages) for layer in pair)
        for current, following in zip(order, order[1:]):
            runtime.next_block(current, following)

    def preprocess_loras(self, model_type, state_dict):
        return convert_lora_keys(state_dict, dict(self.named_modules()), split_linear_modules_map=self.split_linear_modules_map)

    def forward(self, image, mask_only=False, tokens=3600, fov=None, normals_only=False):
        # Recovery requests depth and normals separately at different token counts.
        # The initial panorama still needs all three heads from the same features.
        need_mask = mask_only or not normals_only
        need_normal = not mask_only and (normals_only or fov is None)
        if need_mask:
            following = self.normal_head if need_normal else self.points_head
            runtime.next_block(self.mask_head.output_blocks[-1], None if mask_only else following.input_blocks[0])
        _, _, height, width = image.shape
        aspect = width / height
        rows, cols = round(math.sqrt(tokens / aspect)), round(math.sqrt(tokens * aspect))
        enc = self.encoder
        pixels = F.interpolate(image, (14 * rows, 14 * cols), mode="bilinear", antialias=True)
        pixels = (pixels - enc.image_mean) / enc.image_std
        layers = enc.backbone(pixels.to(enc.image_mean.dtype), set(self.config["intermediate_layers"]), check_abort)
        layers = [enc.backbone.norm(x) for x in layers]
        cls = layers[-1][:, 0]
        maps = [p(x[:, 1:].transpose(1, 2).unflatten(2, (rows, cols)).contiguous())
                for p, x in zip(enc.output_projections, layers)]
        features = [normalized_view_plane_uv(cols << i, rows << i, aspect, torch.float32, image.device)
                    .permute(2, 0, 1)[None] for i in range(5)]
        dtype = self.neck.input_blocks[0].weight.dtype
        features[0] = torch.cat((torch.stack(maps).sum(0), features[0]), 1)
        features = [x.to(dtype) for x in features]
        neck = self.neck(features)
        check_abort()

        def resize(x):
            return F.interpolate(x.float(), (height, width), mode="bilinear", align_corners=False)[0]
        if need_mask:
            mask = resize(self.mask_head(neck)[-1])[0].sigmoid()
            check_abort()
            if mask_only:
                return mask
        if need_normal:
            normal = F.normalize(resize(self.normal_head(neck)[-1]), dim=0).permute(1, 2, 0)
            check_abort()
            if normals_only:
                return normal
        raw = self.points_head(neck)[-1][0].permute(1, 2, 0).float()
        del neck
        scale = self.scale_head(cls.to(dtype)).float().exp().reshape(())
        for step in range(3):
            check_abort()
            runtime.next_block(self.refiner.up_stages[-1], self.refiner.down_stages[0] if step < 2 else None)
            update = self.refiner(raw, features[0][0])
            raw = torch.cat([raw[..., :2], (raw[..., 2] + update)[..., None]], -1)
        points = resize(raw.permute(2, 0, 1)[None]).permute(1, 2, 0)
        if fov is not None:
            return project(points, mask > 0.5, scale, fov)
        distance, valid = project(points, mask > 0.5, scale)
        return distance, valid, normal
