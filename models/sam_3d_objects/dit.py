# Copyright (c) Meta Platforms, Inc. and affiliates. SAM License (see LICENSE).
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
# Inference port of facebookresearch/sam-3d-objects, f91db41.
"""SAM 3D sparse structure/pose mixture of transformers and structured latent flow."""
import torch
from torch import nn
import torch.nn.functional as F

from models.hi3d.dit import (CrossAttention, FeedForward, SelfAttention, SparseConv3d, SparsePlan,
                             TimestepEmbedder, fused_split_map)
from shared import attention_kit
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort
from .conditioning import Condition, Points


LATENTS = {"shape": 8, "6drotation_normalized": 6, "translation": 3, "scale": 3, "translation_scale": 1}


def position(coords, width, dtype):
    size = width // 6
    frequencies = 10000 ** (-torch.arange(size, device=coords.device, dtype=torch.float32) / size)
    phase = coords.float()[..., None] * frequencies
    x = torch.cat((phase.sin(), phase.cos()), -1).flatten(1)
    return F.pad(x, (0, width - x.shape[1])).to(dtype)


class Stream(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm3 = (nn.LayerNorm(1024, eps=1e-6, elementwise_affine=False) for _ in range(2))
        self.norm2 = nn.LayerNorm(1024, eps=1e-6)
        self.self_attn = SelfAttention(1024, 16)
        self.cross_attn = CrossAttention(1024, 1024, 16)
        self.mlp = FeedForward(1024, 4096)

    def finish(self, x, context, shift, scale, gate):
        cross = self.cross_attn
        if context is None:
            x.add_(cross.null_output(x.dtype))
        else:
            attention_kit.cross_qkv_attention([self.norm2(x)[None]], [context], cross.to_q, cross.to_k, cross.to_v,
                16, 64, lambda q, k, group: None, out_proj=cross.to_out, residual=x[None],
                fused_quant=lambda q, k, group, core, settings: ops.split_half_norm_rope_quant_(q, k, None, None, None, core, settings))
        h = ops.norm_modulate([x], self.norm3, shift, scale, [(0, len(x), 0)])
        ops.mlp([h], self.mlp.mlp[0], self.mlp.mlp[2], "gelu", residual=x, gate=gate[0])
        return x


class Block(nn.Module):
    # Both towers update the same input tensors they return. Distinguish their projections
    # and the unconditional branch when sharing a recording across identical layers.
    cuda_graph_replay_outputs = "inputs"

    def cuda_graph_replay_key(self, x, pose, emb, context):
        return (self.pose is not None, context is None, self.shape.norm2.eps,
                self.shape.self_attn.heads, self.shape.self_attn.head_dim)

    def __init__(self, with_pose):
        super().__init__()
        self.shape = Stream()
        self.pose = Stream() if with_pose else None
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(1024, 6144))

    def joint(self, x, pose, streams, gate, spans):
        a, b = self.shape.self_attn, self.pose.self_attn
        n = len(x)

        def norms(attr, heads):
            return [(0, n, getattr(a, attr).heads(heads)), (n, n + len(pose), getattr(b, attr).heads(heads))]

        def normalize(q, k, group):
            for start, stop, attn in ((0, n, a), (n, n + len(pose), b)):
                ops.interleaved_norm_rope_(None if q is None else q[:, start:stop], None if k is None else k[:, start:stop],
                                           None, attn.q_rms_norm.heads(group.q), attn.k_rms_norm.heads(group.kv))

        def quant(q, k, group, core, settings):
            return ops.split_half_norm_rope_quant_(q, k, None, norms("q_rms_norm", group.q), norms("k_rms_norm", group.kv),
                                                  core, settings, interleaved=True)

        y = attention_kit.joint_qkv_attention(streams, 16, 64, normalize, fused_quant=quant,
                                             out_proj=a.to_out, residual=x, gate=gate, segments=spans, out_stream=0)
        pose.addcmul_(b.to_out(y.reshape_as(pose)), gate.to(pose.dtype))

    def forward(self, x, pose, emb, context):
        shift, scale, gate, *mlp = self.adaLN_modulation(emb).float().chunk(6, dim=-1)
        spans = [(0, len(x), 0)]
        h = ops.norm_modulate([x], self.shape.norm1, shift, scale, spans)
        if pose is None:
            self.shape.self_attn.attend([h[None]], None, x, gate, spans)
        else:
            p = ops.norm_modulate([pose], self.pose.norm1, shift, scale, [(0, len(pose), 0)])
            streams = [([t[None]], (a.to_q, a.to_k, a.to_v)) for t, a in
                       ((h, self.shape.self_attn), (p, self.pose.self_attn))]
            del h, p
            self.joint(x, pose, streams, gate, spans)
            self.pose.finish(pose, context, *mlp)
        return self.shape.finish(x, context, *mlp), pose


class Latent(nn.Module):
    def __init__(self, channels, length):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.empty(length, 1024))
        self.input_layer, self.out_layer = nn.Linear(channels, 1024), nn.Linear(1024, channels)

    def encode(self, x):
        return self.input_layer(x.to(self.pos_emb.dtype)) + self.pos_emb

    def decode(self, x):
        return self.out_layer(F.layer_norm(x, (1024,))).float()


class Tower(nn.Module):
    def __init__(self, with_pose):
        super().__init__()
        self.t_embedder = TimestepEmbedder(1024)
        self.blocks = nn.ModuleList(Block(with_pose) for _ in range(24))

    def run_blocks(self, x, pose, t, context, guided):
        # Run both CFG predictions while each block's weights are resident. The zero-context attention is constant.
        branches = [(x, pose, context)]
        if guided:
            branches.append((x.clone(), None if pose is None else pose.clone(), None))
        for block in self.blocks:
            branches = [(*block(h, p, t, ctx), ctx) for h, p, ctx in branches]
            check_abort()
        return branches


class Structure(Tower):
    def __init__(self):
        super().__init__(True)
        self.d_embedder = TimestepEmbedder(1024)
        self.latent_mapping = nn.ModuleDict({k: Latent(c, 4096 if k == "shape" else 1) for k, c in LATENTS.items()})

    def forward(self, x, time, context, guided):
        t = self.t_embedder(time, context.dtype) + self.d_embedder(torch.zeros_like(time), context.dtype)
        shape, *pose = [layer.encode(x[k]) for k, layer in self.latent_mapping.items()]
        outputs = []
        for h, p, _ in self.run_blocks(shape, torch.cat(pose), t, context, guided):
            outputs.append({k: layer.decode(y) for (k, layer), y in zip(self.latent_mapping.items(), (h, *p.split(1)))})
        return outputs


class ResBlock(nn.Module):
    def __init__(self, a, b, down=False, up=False):
        super().__init__()
        self.down, self.up = down, up
        self.norm1 = nn.LayerNorm(a, eps=1e-6)
        self.norm2 = nn.LayerNorm(b, eps=1e-6, elementwise_affine=False)
        self.conv1, self.conv2 = SparseConv3d(a, b), SparseConv3d(b, b)
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(1024, b * 2))
        self.skip_connection = nn.Linear(a, b) if a != b else nn.Identity()

    def forward(self, x, emb, plan):
        if self.down:
            x = plan.pool(x)
        level = plan.coarse if self.down else plan.fine
        rows = plan.inverse if self.up else None
        scale, shift = self.emb_layers(emb).chunk(2, dim=1)
        skip = self.skip_connection(x)
        h = self.conv1(F.silu(self.norm1(x), inplace=True), level, rows)
        h = ops.norm_modulate([h], self.norm2, shift, scale, [(0, len(h), 0)])
        h = self.conv2(F.silu(h, inplace=True), level)
        return h.add_(skip.index_select(0, rows) if self.up else skip)


class Detail(Tower):
    def __init__(self):
        super().__init__(False)
        self.input_layer = nn.Linear(8, 128)
        self.input_blocks = nn.ModuleList((ResBlock(128, 128), ResBlock(128, 1024, down=True)))
        self.out_blocks = nn.ModuleList((ResBlock(2048, 128, up=True), ResBlock(256, 128)))
        self.out_layer = nn.Linear(128, 8)

    @staticmethod
    def plan(coords):
        plan = SparsePlan(coords, 64)
        plan.position = position(plan.coarse.coords, 1024, torch.bfloat16)
        return plan

    def forward(self, x, time, context, guided, plan):
        t = self.t_embedder(time, context.dtype)
        h = self.input_layer(x["slat"].to(context.dtype))
        skips = []
        for block in self.input_blocks:
            h = block(h, t, plan)
            skips.append(h)
            check_abort()
        outputs = []
        for h, _, _ in self.run_blocks(h + plan.position, None, t, context, guided):
            for block, skip in zip(self.out_blocks, reversed(skips)):
                h = block(torch.cat((h, skip), dim=1), t, plan)
                check_abort()
            outputs.append({"slat": self.out_layer(F.layer_norm(h, (128,))).float()})
        return outputs


def aliases(modules):
    """Distinguish the identically named layers of the two released generators by stage."""
    mapping = {}
    for key in modules:
        if not key.startswith(("ss.blocks.", "slat.blocks.")):
            continue
        stage, _, index, *parts = key.split(".")
        if not parts:
            continue
        prefix = f"{stage}.blocks.{index}."
        if parts[0] in ("pose", "shape"):
            stream = "shape" if parts.pop(0) == "shape" else "6drotation_normalized"
            if not parts:
                continue
            if stage == "ss":
                pos = 2 if parts[0] == "self_attn" else 1
                parts.insert(pos, stream)
        source = prefix + ".".join(parts)
        pairs = [(source, key)]
        if key.endswith(".self_attn.to_q"):
            pairs.append((source.replace(".to_q", ".to_qkv"), key + "kv"))
        elif key.endswith(".cross_attn.to_k"):
            pairs.append((source + "v", key + "v"))
        for src, dst in pairs:
            mapping[src] = dst
            mapping[src.replace(stage + ".", stage + "._base_models.generator.reverse_fn.backbone.", 1)] = dst
    return mapping


class Transformer(nn.Module):
    split_linear_modules_map = {**fused_split_map(1024), "qkv": {"mapped_modules": ["q", "k", "v"], "split_sizes": [512] * 3}}

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(1024, eps=1e-6)
        self.points = Points()
        self.ss_condition = Condition((1024, 1024, 512))
        self.slat_condition = Condition((1024, 1024))
        self.ss = Structure()
        self.slat = Detail()

    def preprocess_loras(self, model_type, state_dict):
        modules = dict(self.named_modules())
        return convert_lora_keys(state_dict, modules, split_linear_modules_map=self.split_linear_modules_map, module_aliases=aliases(modules))

    def forward(self, features, xyz, layout_only=False):
        dino = self.norm(torch.cat((features[:, :1], features[:, 5:]), 1))
        ss = self.ss_condition(dino[:2], dino[2:], self.points(xyz))
        if layout_only:
            return ss, None
        raw = F.layer_norm(features.float(), (1024,)).to(features.dtype)
        return ss, self.slat_condition(raw[:2], raw[2:])
