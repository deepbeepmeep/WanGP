# ActionMeshV2 motion diffusion model, inference port of facebook/ActionMeshV2 (actionmeshv2/models/motion_diffusion.py and layers.py).
# Copyright (c) Meta Platforms, Inc. and affiliates. Licensed under the FAIR Noncommercial Research License (LICENSE in this folder).
# 21 DiT blocks with U-Net-like skips over the deformation nodes of a window of frames (one token per node and frame, plus one flow-step
# token per frame): self-attention of all frames with rotary embeddings of the frame index, cross-attention of each frame to its own
# video features, feed-forward, cross-attention of all tokens to the identity of the asset.
# Modified by DeepBeepMeep for WanGP: inference only, without diffusers; the shared attention kit and FFN; 16-bit weights beside the FP32
# residual stream, embeddings and velocity head of upstream; the guidance branches run one after the other inside each block; the
# unconditional branch (video features at zero) reduced to its exact cross-attention output, the output projection's bias.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
import math

import torch
import torch.nn.functional as F
from mmgp import cuda_graphs
from torch import nn

from shared import attention_kit
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort

QK_EPS = 1e-6


class FP32LayerNorm(nn.LayerNorm):
    """Normalized in FP32, whatever the dtype of the weights, returned in dtype."""

    def forward(self, x, dtype=torch.float32):
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps).to(dtype)


def fp32_linear(layer, x):
    """A linear of the model's FP32 ends (its inputs and the velocity), on weights stored in 16 bits. The layer is not called: MMGP rounds the
    FP32 inputs of a model's direct children to the weights' dtype."""
    return F.linear(x.float(), layer.weight.float(), layer.bias.float())


class FP32Linear(nn.Linear):
    """fp32_linear as a layer, for the ones that MMGP loads on their own when they run (their numbered names make them blocks)."""

    def forward(self, x):
        return fp32_linear(self, x)


def sinusoid(x, count):
    """[sin, cos] (..., 2 * count) FP32 of the values x at count frequencies, from 1 down to 1 / 10000 (excluded)."""
    frequencies = torch.exp(-math.log(10000) * torch.arange(count, dtype=torch.float32, device=x.device) / count)
    angles = x[..., None].float() * frequencies
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def frame_rope(frames, tokens, head_dim, device):
    """Rotary table (1, frames * tokens, 1, head_dim / 2, 2) cos / sin FP32 of the frame index, shared by the tokens of a frame."""
    frequencies = 1.0 / 10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    phases = torch.outer(torch.arange(frames, dtype=torch.float32, device=device), frequencies).repeat_interleave(tokens, dim=0)
    return torch.stack([phases.cos(), phases.sin()], dim=-1)[None, :, None]


class Attention(nn.Module):
    """Self- or cross-attention with RMS-normalized q and k, (batch, tokens, dim)."""

    def __init__(self, dim, heads, context_dim=None):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context_dim or dim, dim, bias=False)
        self.to_v = nn.Linear(context_dim or dim, dim, bias=False)
        self.norm_q, self.norm_k = nn.RMSNorm(self.head_dim, eps=QK_EPS), nn.RMSNorm(self.head_dim, eps=QK_EPS)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])

    def forward(self, x_list, context=None, rope=None):
        """x handed off in x_list. context: keys and values of the cross-attention; rope: the rotary table of the self-attention."""
        def norms(query, key, group):
            ops.interleaved_norm_rope_(query, key, rope, self.norm_q, self.norm_k)

        def fused_quant(query, key, group, core, settings):
            return ops.split_half_norm_rope_quant_(query, key, rope, self.norm_q, self.norm_k, core, settings, interleaved=True)

        projections = self.to_q, self.to_k, self.to_v, self.heads, self.head_dim, norms
        if context is None:
            return attention_kit.qkv_attention(x_list, *projections, fused_quant=fused_quant, out_proj=self.to_out[0])
        return attention_kit.cross_qkv_attention(x_list, [context], *projections, fused_quant=fused_quant, out_proj=self.to_out[0])


class FeedForward(nn.Module):
    """GELU feed-forward with the keys of the released checkpoint: net.0.proj and net.2."""

    def __init__(self, dim, inner_dim):
        super().__init__()
        self.net = nn.ModuleList([nn.Module(), nn.Identity(), nn.Linear(inner_dim, dim)])
        self.net[0].proj = nn.Linear(dim, inner_dim)

    def forward(self, x_list):
        return ops.mlp(x_list, self.net[0].proj, self.net[2], "gelu_erf")


class MotionBlock(nn.Module):
    def __init__(self, dim, heads, video_dim, identity_dim, mlp_ratio, skip):
        super().__init__()
        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.skip_norm = FP32LayerNorm(dim, eps=1e-5) if skip else None
        self.norm_self = FP32LayerNorm(dim, eps=1e-5)
        self.self_attn = Attention(dim, heads)
        self.norm_video = FP32LayerNorm(dim, eps=1e-5)
        self.video_attn = Attention(dim, heads, video_dim)
        self.norm_ff = FP32LayerNorm(dim, eps=1e-5)
        self.ff = FeedForward(dim, int(dim * mlp_ratio))
        self.norm_identity = FP32LayerNorm(dim, eps=1e-5)
        self.identity_attn = Attention(dim, heads, identity_dim)

    def cuda_graph_replay_key(self, *args, **kwargs):
        """One CUDA graph recording serves the blocks of a kind (with or without skip), per guidance branch: what their kernels take besides
        tensors."""
        if kwargs or type(self) is not MotionBlock:
            return None
        attentions = self.self_attn, self.video_attn, self.identity_attn
        return (self.skip_linear is not None, self.norm_self.eps, *((one.heads, one.head_dim, one.norm_q.eps, one.norm_k.eps) for one in attentions))

    def forward(self, x, rope, video, identity, skip=None):
        """x (1, frames * tokens, dim) FP32, updated in place and returned; video (frames, video tokens, video_dim), or None for the
        unconditional branch; identity (1, identity tokens, identity_dim); skip: the output of the matching first-half block."""
        dtype = self.norm_self.weight.dtype
        if self.skip_linear is not None:
            x.copy_(self.skip_norm(self.skip_linear(torch.cat([skip, x.to(dtype)], dim=-1))))
        x.add_(self.self_attn([self.norm_self(x, dtype)], rope=rope))
        if video is None:  # its keys and values are zero: the attention leaves the bias of its output projection
            x.add_(self.video_attn.to_out[0].bias)
        else:
            x.add_(self.video_attn([self.norm_video(x, dtype).view(video.shape[0], -1, x.shape[-1])], video).view_as(x))
        x.add_(self.ff([self.norm_ff(x, dtype)]))
        return x.add_(self.identity_attn([self.norm_identity(x, dtype)], identity))


class MotionDiffusionModel(nn.Module):
    """Flow velocity of the nodes of a window of frames."""

    def __init__(self, node_dim=9, num_layers=21, width=2048, num_heads=16, mlp_ratio=4.0, video_dim=1024, identity_dim=64, index_frequencies=128):
        super().__init__()
        self.width, self.head_dim, self.half, self.index_frequencies = width, width // num_heads, num_layers // 2, index_frequencies
        self.flow_step_embedder = nn.Module()
        self.flow_step_embedder.linear_1 = FP32Linear(width, 4 * width)
        self.flow_step_embedder.linear_2 = FP32Linear(4 * width, width)
        self.node_proj_in = nn.Linear(2 * node_dim, width)
        self.node_index_embedder = nn.Module()
        self.node_index_embedder.linear = nn.Linear(2 * index_frequencies, width)
        self.identity_map = nn.Linear(identity_dim, identity_dim, bias=False)
        self.blocks = nn.ModuleList([MotionBlock(width, num_heads, video_dim, identity_dim, mlp_ratio, layer > num_layers // 2) for layer in range(num_layers)])
        self.norm_out = FP32LayerNorm(width, eps=1e-5)
        self.node_proj_out = nn.Linear(width, node_dim)
        # It holds no weights itself: its lock keeps MMGP from rounding the FP32 nodes, flow steps and identity to the weights' dtype
        self._lock_dtype = torch.float32

    def preprocess_loras(self, model_type, state_dict):
        return convert_lora_keys(state_dict, dict(self.named_modules()))

    def forward(self, nodes, nodes_ref, flow_step, identity, videos):
        """nodes (frames, nodes, 9) FP32: the noisy nodes, positions in the model's units; nodes_ref (nodes, 9): the reference nodes;
        flow_step (frames,) in [0, 1000], 0 for a frame given without noise; identity (1, tokens, identity_dim); videos: the video
        features of each guidance branch, (frames, video tokens, video_dim) in the weights' dtype, or None without video. Returns one FP32
        velocity (frames, nodes, 9) per branch."""
        frames, count = nodes.shape[:2]
        dtype = self.norm_out.weight.dtype
        x = fp32_linear(self.node_proj_in, torch.cat([nodes, nodes_ref[None].expand(frames, -1, -1)], dim=-1))
        x = x + fp32_linear(self.node_index_embedder.linear, sinusoid(torch.arange(count, device=x.device), self.index_frequencies))
        flow = self.flow_step_embedder.linear_1(sinusoid(flow_step, self.width // 2))
        flow = self.flow_step_embedder.linear_2(F.gelu(flow))
        x = torch.cat([flow[:, None], x], dim=1).view(1, -1, self.width)
        identity = F.linear(identity.float(), self.identity_map.weight.float()).to(dtype)
        rope = frame_rope(frames, count + 1, self.head_dim, x.device)
        states, skips = [x, *(x.clone() for _ in videos[1:])], [[] for _ in videos]
        del x, flow
        with cuda_graphs.scope():
            for layer, block in enumerate(self.blocks):
                for branch, video in enumerate(videos):
                    states[branch] = block(states[branch], rope, video, identity, skips[branch].pop() if layer > self.half else None)
                    if layer < self.half:
                        skips[branch].append(states[branch].to(dtype))  # read by a 16-bit projection only
                check_abort()
        velocities = []
        while states:
            x = states.pop(0).view(frames, count + 1, self.width)[:, 1:]
            velocities.append(fp32_linear(self.node_proj_out, FP32LayerNorm.forward(self.norm_out, x)))  # as fp32_linear: not the hooked module
        return velocities
