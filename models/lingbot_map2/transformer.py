# Inference adaptation of Robbyant/lingbot-map-v2 (revision 1b896cdf), copyright 2026 The Robbyant Team Authors.
# DINOv3, VGGT and VGGT-Omega components copyright Meta Platforms, Inc. and affiliates.
# See LICENSE.txt and LICENSES/THIRD_PARTY.md. WanGP changes include split attention, shared kernels and streamed state.
import math

import torch
from torch import nn

from models.recon3d.dinov2 import QKV_SPLIT_MAP
from models.worldmirror.heads import DPTHead, uv_embedding_axes
from models.worldmirror.transformer import LayerScale, Mlp, PatchEmbed
from shared import attention_kit
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort
from .history import SPECIAL


def phases(angles):
    return torch.stack((angles.cos(), angles.sin()), -1).float().unsqueeze(-3)


def spatial_table(height, width, periods):
    device = periods.device
    y, x = (torch.arange(n, device=device, dtype=torch.float32).add_(0.5).div_(max(height, width)).mul_(2).sub_(1) for n in (height, width))
    grid = torch.stack(torch.meshgrid(y, x, indexing="ij"), -1).reshape(-1, 2)
    angles = (2 * math.pi * grid[:, :, None] / periods).flatten(1)
    return phases(torch.cat((angles.new_zeros(SPECIAL, angles.shape[1]), angles)))[None]


def temporal_axes(capacity, height, width, device):
    """Time, patch-centre and register phases are independent and constant throughout a reconstruction."""
    def angles(coords, pairs):
        return coords[:, None] / (10000 ** (torch.arange(pairs, dtype=torch.float64, device=device) / pairs))
    def axis(n):
        return angles((torch.arange(n, dtype=torch.float64, device=device) + 0.5) * 2 / max(height, width) - 1, 11)
    y, x = axis(height), axis(width)
    spatial = torch.cat((y[:, None].expand(-1, width, -1), x[None].expand(height, -1, -1)), -1).flatten(0, 1)
    registers = angles(torch.arange(SPECIAL, device=device), 11).repeat(1, 2)
    time = angles(torch.arange(capacity + 1, device=device), 10)
    return phases(time), phases(torch.cat((spatial, registers)))


def temporal_tables(axes, arrivals):
    time, spatial = axes
    first = arrivals[0][0]
    last, count, _ = arrivals[-1]
    time = time[first:last + count]
    grid = torch.cat((time[:, None].expand(-1, len(spatial), -1, -1, -1),
                      spatial[None].expand(len(time), -1, -1, -1, -1)), dim=-2)
    if count > 1:  # the joint prefix attends to all patches before all registers
        return [torch.cat((grid[:, :-SPECIAL].flatten(0, 1), grid[:, -SPECIAL:].flatten(0, 1)))[None]]
    return [grid[start - first:start - first + 1] for start, _, _ in arrivals]


class Block(nn.Module):
    def __init__(self, dim=1024, qk_norm=False):
        super().__init__()
        self.head_dim = dim // 16
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.Module()
        for name in ("q", "k", "v", "proj"):
            setattr(self.attn, name, nn.Linear(dim, dim))
        if qk_norm:
            self.attn.q_norm, self.attn.k_norm = nn.LayerNorm(self.head_dim), nn.LayerNorm(self.head_dim)
        self.qk_norm = qk_norm
        self.ls1, self.ls2 = LayerScale(dim), LayerScale(dim)
        self.mlp = Mlp(dim, dim * 4)

    def forward(self, states, ropes, arrivals, *, history=None, layer=0, iteration=None):
        # Run each chronological arrival at the original shape while the block's weights and state are loaded.
        attention_gate, mlp_gate = self.ls1.gamma.float(), self.ls2.gamma.float()
        for i, (start, count, persistent) in enumerate(arrivals):
            states[i] = self.one_arrival(states[i], ropes[i], history, layer, start, count, persistent, iteration, attention_gate, mlp_gate)
        if history is not None:
            history.commit(layer, arrivals, iteration)
        return states

    def one_arrival(self, x, rope, history, layer, start, count, persistent, iteration, attention_gate, mlp_gate):
        attn = self.attn
        interleaved = history is not None and iteration is None
        def norm_rope(q, k, group):
            for projected, name in ((q, "q_norm"), (k, "k_norm")):
                if projected is None or rope is None:
                    continue
                norm = getattr(attn, name) if self.qk_norm else None
                ops.rounded_norm_rope_(projected, rope, norm, interleaved=interleaved)

        options = {}
        if interleaved:
            options["kv_prefix"] = history.global_prefix(layer, start, count, persistent)
        elif iteration is not None and (start or persistent):
            bank = history.camera.get(layer)
            offset = iteration * history.capacity
            if start:
                options["kv_prefix"] = tuple(t[None, offset:offset + start] for t in bank)
            if persistent:
                rows = slice(offset + start, offset + start + count)
                options["kv_window"] = (*[t[None, rows] for t in bank], 0)
        elif not self.qk_norm:
            options["fused_quant"] = lambda q, k, group, core, settings: ops.split_half_norm_rope_quant_(q, k, rope, None, None, core, settings)

        attention_kit.qkv_attention([self.norm1(x).to(torch.bfloat16)], attn.q, attn.k, attn.v, 16, self.head_dim, norm_rope,
                                    out_proj=attn.proj, residual=x, gate=attention_gate, **options)
        ops.mlp([self.norm2(x).to(torch.bfloat16)], self.mlp.fc1, self.mlp.fc2, "gelu_erf", residual=x, gate=mlp_gate)
        check_abort()
        return x


class DinoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(16, 1024)
        self.cls_token = nn.Parameter(torch.empty(1, 1, 1024))
        self.storage_tokens = nn.Parameter(torch.empty(1, 4, 1024))
        self.mask_token = nn.Parameter(torch.empty(1, 1024))  # released masked-image-training token
        self.rope_embed = nn.Module()
        self.rope_embed.register_buffer("periods", torch.empty(16, dtype=torch.float32))
        self.blocks = nn.ModuleList(Block() for _ in range(24))
        self.norm = nn.LayerNorm(1024)

    def forward(self, pixels, positions, arrivals):
        if "dino" not in positions:
            positions["dino"] = spatial_table(pixels.shape[-2] // 16, pixels.shape[-1] // 16, self.rope_embed.periods.float())
        activations = []
        for group in pixels.split([count for _, count, _ in arrivals]):
            x = self.patch_embed.proj(group).flatten(2).transpose(1, 2)
            activations.append(torch.cat((self.cls_token.expand(len(x), -1, -1), self.storage_tokens.expand(len(x), -1, -1), x), 1).float())
        ropes = [positions["dino"]] * len(arrivals)
        for block in self.blocks:
            activations = block(activations, ropes, arrivals)
        return [self.norm(x[:, SPECIAL:]) for x in activations]


class Aggregator(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = DinoEncoder()
        self.camera_token = nn.Parameter(torch.empty(1, 2, 1, 1024))
        self.register_token = nn.Parameter(torch.empty(1, 2, 4, 1024))
        self.frame_blocks = nn.ModuleList(Block(qk_norm=True) for _ in range(24))
        self.global_blocks = nn.ModuleList(Block(qk_norm=True) for _ in range(24))

    def forward(self, images, arrivals, history, positions, project):
        height, width = images.shape[-2:]
        mean, std = (images.new_tensor(values).view(1, 3, 1, 1) for values in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        patches = self.patch_embed((images - mean) / std, positions, arrivals)
        def per_frame(template, start, count):
            return torch.cat((template[:, int(start != 0)], template[:, 1].expand(count - 1, -1, -1)))
        states = [torch.cat((per_frame(self.camera_token, start, count), per_frame(self.register_token, start, count), patch), 1).float()
                  for (start, count, _), patch in zip(arrivals, patches)]
        del patches
        if "frame" not in positions:
            periods = 100 ** (torch.arange(16, dtype=torch.float32, device=images.device) / 16)
            positions["frame"] = spatial_table(height // 16, width // 16, periods)
        spatial = [positions["frame"]] * len(arrivals)
        if "temporal" not in positions:
            positions["temporal"] = temporal_axes(history.capacity, height // 16, width // 16, images.device)
        temporal = temporal_tables(positions["temporal"], arrivals)
        patch_count = height * width // 256
        features = []
        for layer, (local, global_block) in enumerate(zip(self.frame_blocks, self.global_blocks)):
            states = local(states, spatial, arrivals)
            packed = [torch.cat((x[:, SPECIAL:].flatten(0, 1), x[:, :SPECIAL].flatten(0, 1)))[None] for x in states]
            packed = global_block(packed, temporal, arrivals, history=history, layer=layer)
            merged = []
            for out, (_, count, _) in zip(packed, arrivals):
                patches, special = out[0].split((count * patch_count, count * SPECIAL))
                merged.append(torch.cat((special.reshape(count, SPECIAL, -1), patches.reshape(count, patch_count, -1)), 1))
            del out, patches, special
            del packed
            if layer in (4, 11, 17, 23):
                # The depth head starts with LayerNorm and a 1x1 projection. Retain the smaller projected maps,
                # one view at a time at exactly the dtype/shape of its normal forward.
                index = len(features)
                features.append([project(index, torch.cat((a[None, SPECIAL:], b[None, SPECIAL:]), -1), height // 16, width // 16)
                                 for first, second in zip(states, merged) for a, b in zip(first.unbind(), second.unbind())])
                if layer == 23:
                    camera_tokens = [torch.cat((a[:, 0], b[:, 0]), -1)[None] for a, b in zip(states, merged)]
            states = merged
        return camera_tokens, features


class CameraHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.ModuleList(Block(2048) for _ in range(4))
        self.token_norm, self.trunk_norm = nn.LayerNorm(2048), nn.LayerNorm(2048)
        self.empty_pose_tokens = nn.Parameter(torch.empty(1, 1, 9))
        self.embed_pose = nn.Linear(9, 2048)
        self.poseLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(2048, 6144))
        self.adaln_norm = nn.LayerNorm(2048, elementwise_affine=False, eps=1e-6)
        self.pose_branch = Mlp(2048, 1024, 9)

    def forward(self, tokens, history, arrivals):
        tokens = [self.token_norm(t) for t in tokens]
        predictions = [None] * len(arrivals)
        ropes = [None] * len(arrivals)
        for iteration in range(4):
            states = []
            for t, previous in zip(tokens, predictions):
                pose = self.empty_pose_tokens.expand(1, t.shape[1], -1) if previous is None else previous
                shift, scale, gate = self.poseLN_modulation(self.embed_pose(pose.to(torch.bfloat16))).float().chunk(3, -1)
                states.append(t + gate * (self.adaln_norm(t) * (1 + scale) + shift))
            for i, block in enumerate(self.trunk):
                states = block(states, ropes, arrivals, history=history, layer=i, iteration=iteration)
            for i, x in enumerate(states):
                delta = self.pose_branch(self.trunk_norm(x).to(torch.bfloat16)).float()
                predictions[i] = delta if predictions[i] is None else predictions[i] + delta
        codes = torch.cat(predictions, dim=1)
        return torch.cat((codes[..., :7], codes[..., 7:].relu()), -1)[0]


class LingBotMap(nn.Module):
    # MMGP splits adapters by projection name. The camera trunk's QKV is twice as wide.
    split_linear_modules_map = {key: {"mapped_modules": ["q", "k", "v"], "split_sizes": [width] * 3}
                                for key, width in (("qkv", 1024), ("camera_qkv", 2048))}

    def __init__(self):
        super().__init__()
        self.aggregator = Aggregator()
        self.camera_head = CameraHead()
        self.depth_head = DPTHead(2048, 2, 16, 256, [256, 512, 1024, 1024])

    def preprocess_loras(self, model_type, state_dict):
        mapped = convert_lora_keys(state_dict, dict(self.named_modules()), split_linear_modules_map=QKV_SPLIT_MAP)
        return {key.replace(".attn.qkv.", ".attn.camera_qkv.") if key.startswith("diffusion_model.camera_head.") else key: v
                for key, v in mapped.items()}

    def forward(self, images, arrivals, history, positions):
        history.prepare()
        with torch.autocast(images.device.type, dtype=torch.bfloat16):
            camera_tokens, features = self.aggregator(images, arrivals, history, positions, self.depth_head.project_tokens)
            codes = self.camera_head(camera_tokens, history, arrivals)
            def position(h, w, channels, aspect):
                key = h, w, channels
                if key not in positions:
                    positions[key] = uv_embedding_axes(h, w, channels, aspect, images.device, torch.bfloat16)
                return positions[key]
            outputs = []
            for frame in range(len(images)):
                rows = slice(frame, frame + 1)
                raw = self.depth_head([tap[frame] for tap in features], images[rows], rows, SPECIAL, position, preprojected=True)[0].float()
                outputs.append((raw[0].exp(), raw[1].exp().add_(1)))
                check_abort()
        return codes.float(), outputs
