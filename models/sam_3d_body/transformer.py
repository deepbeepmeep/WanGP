# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-body, b5c765a.
"""One image backbone, two promptable decoders. Keep camera and pose feedback in float even with 16-bit projections."""
from collections import OrderedDict
import math

import torch
from torch import nn
import torch.nn.functional as F

from mmgp import cuda_graphs
from models.trellis2.dinov3 import DINOv3Embeddings, DINOv3GatedMLP, DINOv3MLP
from models.worldmirror.transformer import LayerScale
from shared import attention_kit
from shared.attention import pay_attention
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort

from .pose import regress, project


class Attention(nn.Module):
    def __init__(self, query, context, inner):
        super().__init__()
        self.q_proj = nn.Linear(query, inner)
        self.k_proj = nn.Linear(context, inner)
        self.v_proj = nn.Linear(context, inner)
        self.proj = nn.Linear(inner, query)

    def forward(self, query, key, value):
        # The decoder adds positional features before Q/K projections only. V always sees the unmodified normalized input.
        qkv = [layer(x).unflatten(-1, (8, 64)) for layer, x in zip((self.q_proj, self.k_proj, self.v_proj), (query, key, value))]
        return self.proj(pay_attention(qkv).flatten(2))


class ImageBlock(nn.Module):
    def __init__(self, dino):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(1280), nn.LayerNorm(1280)
        self.attn = Attention(1280, 1280, 1280)
        self.heads = 20 if dino else 16
        if dino:
            self.ls1, self.ls2 = LayerScale(1280), LayerScale(1280)
        self.mlp = (DINOv3GatedMLP if dino else DINOv3MLP)(1280, 5120)

    def forward(self, x, rope):
        attn = self.attn

        def rotate(q, k, group):
            if rope is not None:
                for t in (q, k):
                    if t is not None:
                        ops.rounded_norm_rope_(t, rope)

        def quant(q, k, group, core, settings):
            return ops.split_half_norm_rope_quant_(q, k, rope, None, None, core, settings)

        dino = rope is not None
        attention_kit.qkv_attention([self.norm1(x)], attn.q_proj, attn.k_proj, attn.v_proj, self.heads, 1280 // self.heads, rotate,
                                    out_proj=attn.proj, residual=x, gate=self.ls1.gamma.float() if dino else None, fused_quant=quant if dino else None)
        if dino:
            ops.mlp([self.norm2(x)], self.mlp.gate_proj, self.mlp.down_proj, "swiglu", up=self.mlp.up_proj, residual=x, gate=self.ls2.gamma.float())
        else:
            ops.mlp([self.norm2(x)], self.mlp.up_proj, self.mlp.down_proj, "gelu_erf", residual=x)
        return x


class Backbone(nn.Module):
    def __init__(self, dino):
        super().__init__()
        self.dino = dino
        if dino:
            self.embeddings = DINOv3Embeddings(1280, 16, 4)
            self.register_buffer("periods", torch.empty(16))
        else:
            self.embeddings = nn.Module()
            self.embeddings.patch_embeddings = nn.Conv2d(3, 1280, 16, 16, padding=2)
            self.pos_embed = nn.Parameter(torch.empty(1, 769, 1280))
        self.blocks = nn.ModuleList(ImageBlock(dino) for _ in range(32))
        self.norm = nn.LayerNorm(1280)

    def forward(self, pixels, advance):
        rope = None
        if self.dino:
            x = self.embeddings(pixels)
            a = (torch.arange(32, device=x.device, dtype=torch.float32) + .5) / 16 - 1
            coords = torch.stack(torch.meshgrid(a, a, indexing="ij"), -1).flatten(0, 1)
            phase = (2 * math.pi * coords[..., None] / self.periods.float()).flatten(1)
            phase = F.pad(phase, (0, 0, 5, 0))
            rope = torch.stack((phase.cos(), phase.sin()), -1)[None, :, None]
        else:
            x = self.embeddings.patch_embeddings(pixels).flatten(2).transpose(1, 2)
            x = (x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]).contiguous()
        with cuda_graphs.scope():
            for block in self.blocks:
                x = block(x, rope)
                check_abort()
                advance()
        x = self.norm(x)
        if self.dino:
            x = x[:, 5:]
        return x.transpose(1, 2).reshape(len(x), 1280, 32, -1).contiguous()


class FFN(nn.Module):
    def __init__(self, inputs, outputs, activation=nn.ReLU):
        super().__init__()
        # A two-linear prediction head runs between every decoder block. Keep it in the base, outside the layer towers.
        self.up = nn.Linear(inputs, 1024)
        self.act = activation()
        self.down = nn.Linear(1024, outputs)

    def forward(self, x):
        return self.down(self.act(self.up(x)))


class DecoderBlock(nn.Module):
    def __init__(self, first):
        super().__init__()
        self.first = first
        for name in ("ln_pe_1", "ln_pe_2", "ln1", "ln2_1", "ln2_2", "ln3"):
            setattr(self, name, nn.LayerNorm(1280 if name.endswith("_2") else 1024, eps=1e-6))
        self.self_attn = Attention(1024, 1024, 512)
        self.cross_attn = Attention(1024, 1280, 512)
        self.ffn = FFN(1024, 1024, nn.GELU)

    def forward(self, x, context, pos, dense):
        pos = self.ln_pe_1(pos)
        a = self.self_attn
        v = self.ln1(x)
        if self.first:
            attention_kit.qkv_attention([v], a.q_proj, a.k_proj, a.v_proj, 8, 64, lambda q, k, group: None, out_proj=a.proj, residual=x)
        else:
            q = v + pos
            x = x + a(q, q, v)
        v = self.ln2_2(context)
        x = x + self.cross_attn(self.ln2_1(x) + pos, v + self.ln_pe_2(dense), v)
        ops.mlp([self.ln3(x)], self.ffn.up, self.ffn.down, "gelu_erf", residual=x)
        return x


class ChannelNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class Fourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.empty(2, 640))

    def forward(self, coords):
        phase = ((2 * coords - 1) @ self.positional_encoding_gaussian_matrix.float()) * (2 * math.pi)
        return torch.cat((phase.sin(), phase.cos()), -1).to(self.positional_encoding_gaussian_matrix.dtype)


class PromptEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pe_layer = Fourier()
        self.invalid_point_embed = nn.Embedding(1, 1280)
        self.no_mask_embed = nn.Embedding(1, 1280)
        self.register_buffer("points", torch.empty(70, 1280))
        layers = []
        for dim in (4, 16, 64, 256):
            layers.extend((nn.Conv2d(dim // 4, dim, 2, 2), ChannelNorm(dim, eps=1e-6), nn.GELU()))
        layers.append(nn.Conv2d(256, 1280, 1))
        self.mask_downscaling = nn.Sequential(OrderedDict((f"stage{i}", layer) for i, layer in enumerate(layers)))

    def forward(self, x, mask):
        if mask is None:
            return x + self.no_mask_embed.weight.view(1, -1, 1, 1)
        features = self.mask_downscaling(mask.to(x))
        return x + (features if x.shape[-1] == 32 else features[..., 4:-4])


class Camera(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1379, 1280, 1, bias=False)
        self.norm = ChannelNorm(1280, eps=1e-6)

    def forward(self, features, rays):
        rays = F.interpolate(rays, size=features.shape[-2:], mode="bilinear", antialias=True, align_corners=False).movedim(1, -1)
        rays = F.pad(rays, (0, 1), value=1.)
        bands = torch.linspace(1., 32., 16, device=rays.device)
        phase = (rays[..., None] * bands).flatten(-2) * math.pi
        code = torch.cat((rays, phase.sin(), phase.cos()), -1).movedim(-1, 1)
        return self.norm(self.conv(torch.cat((features, code.to(features)), 1))).contiguous()


class Transformer(nn.Module):
    split_linear_modules_map = {"qkv": {"mapped_modules": ["q_proj", "k_proj", "v_proj"], "split_sizes": [1280] * 3}}

    def __init__(self, dino):
        super().__init__()
        self.backbone = Backbone(dino)
        self.prompt_encoder = PromptEncoder()
        self.prompt_to_token = nn.Linear(1280, 1024)
        self.hand_pe_layer = Fourier()
        self.hand_box_embedding = nn.Embedding(2, 1024)
        self.bbox_embed = nn.Sequential(OrderedDict(up=nn.Linear(1024, 1024), relu=nn.ReLU(), hidden=nn.Linear(1024, 1024),
                                                   relu2=nn.ReLU(), down=nn.Linear(1024, 4)))
        for suffix in ("", "_hand"):
            decoder = nn.Module()
            decoder.layers = nn.ModuleList(DecoderBlock(i == 0) for i in range(6))
            decoder.norm_final = nn.LayerNorm(1024, eps=1e-6)
            setattr(self, "decoder" + suffix, decoder)
            for name, size in (("pose", 519), ("camera", 3)):
                head = nn.Module()
                head.proj = FFN(1024, size)
                setattr(self, "head_" + name + suffix, head)
                setattr(self, "init_" + name + suffix, nn.Embedding(1, size))
            for name, layer in (("init_to_token_mhr", nn.Linear(525, 1024)), ("prev_to_token_mhr", nn.Linear(522, 1024)),
                                ("ray_cond_emb", Camera()), ("keypoint_embedding", nn.Embedding(70, 1024)),
                                ("keypoint3d_embedding", nn.Embedding(70, 1024)), ("keypoint_feat_linear", nn.Linear(1280, 1024)),
                                ("keypoint_posemb_linear", FFN(2, 1024)), ("keypoint3d_posemb_linear", FFN(3, 1024))):
                setattr(self, name + suffix, layer)

    def preprocess_loras(self, model_type, state_dict):
        from .mapping import aliases
        modules = dict(self.named_modules())
        return convert_lora_keys(state_dict, modules, module_aliases=aliases(modules, self.backbone.dino),
                                 split_linear_modules_map=self.split_linear_modules_map)

    def forward(self, pixels, mask, advance):
        return self.prompt_encoder(self.backbone(pixels, advance), mask)

    def decode(self, features, crop, hand, advance, previous=None, prompt=None):
        def branch(name):
            return getattr(self, name + ("_hand" if hand else ""))

        count = features.size(0)
        decoder = branch("decoder")
        image = branch("ray_cond_emb")(features, crop.rays(self.backbone.dino))
        context = image.flatten(2).transpose(1, 2)
        xy = (torch.arange(32, device=image.device, dtype=torch.float32) + 0.5) / 32
        grid = torch.stack(torch.meshgrid(xy, xy, indexing="xy"), -1)
        if not self.backbone.dino:
            grid = grid[:, 4:-4]
        dense = (self.hand_pe_layer if hand else self.prompt_encoder.pe_layer)(grid.reshape(1, -1, 2))
        init_pose, camera = branch("init_pose").weight, branch("init_camera").weight
        initial = torch.cat((init_pose, camera), -1).expand(count, -1)
        first = branch("init_to_token_mhr")(torch.cat((crop.condition().to(initial), initial), -1))[:, None]
        prev = branch("prev_to_token_mhr")(initial if previous is None else previous.to(initial))[:, None]
        if prompt is None:
            points = self.prompt_encoder.invalid_point_embed.weight.expand(count, 1, -1)
        else:
            coords, ids = prompt
            points = self.prompt_encoder.pe_layer(coords) + self.prompt_encoder.points[ids]
        prompts = self.prompt_to_token(points)
        fixed = torch.cat((self.hand_box_embedding.weight, branch("keypoint_embedding").weight, branch("keypoint3d_embedding").weight))
        tokens = torch.cat((first, prev, prompts, fixed.expand(count, -1, -1)), 1)
        pos = torch.zeros_like(tokens)
        pos[:, 1:-142] = tokens[:, 1:-142]
        for index, layer in enumerate(decoder.layers):
            with cuda_graphs.scope():
                tokens = layer(tokens, context, pos, dense)
            normed = decoder.norm_final(tokens)
            raw = branch("head_pose").proj(normed[:, 0]).float() + init_pose.float()
            cam = branch("head_camera").proj(normed[:, 0]).float() + camera.float()
            body = regress(self.rig, raw, hand)
            project(self.rig, body, crop, cam, hand)
            check_abort()
            advance()
            if index == 5:
                break
            xy = body.crop_points
            valid = ((xy.abs() <= .5).all(-1) & (body.depth >= 1e-5)).unsqueeze(-1)
            pos[:, -140:-70] = branch("keypoint_posemb_linear")(xy.to(tokens)) * valid
            coords = xy * 2
            if not self.backbone.dino:
                coords[..., 0] *= 4 / 3
            sampled = F.grid_sample(image.float(), coords[:, :, None], align_corners=False).squeeze(-1).transpose(1, 2)
            tokens[:, -140:-70] += branch("keypoint_feat_linear")((sampled * valid).to(tokens))
            centered = body.points - body.points[:, 9:11].mean(1, keepdim=True)
            pos[:, -70:] = branch("keypoint3d_posemb_linear")(centered.to(tokens))
        if not hand and previous is None:
            body.boxes = self.bbox_embed(normed[:, -142:-140]).float().sigmoid()
            body.previous = torch.cat((raw[:, :-72], torch.zeros_like(raw[:, -72:]), cam), 1)
        return body
