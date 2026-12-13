# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Editing refiner: a learned 2x latent upscaler (FP32) and one t = 0.5 refinement step of a DiT over the new frame, with the previous
output frame (re-encoded at the output size) as a clean prefix frame. The AdaLN modulations of t = 0 (prefix) and t = 0.5 (new frame) are
stored precomputed (FP32) in the WanGP checkpoint."""
import torch
from torch import nn
from torch.nn import functional as F

from shared import attention_kit
from shared.kernels import ops
from .editing_backbone import GatedMLP, ModulationTable, modulate as modulate_rows, modulated as modulated_rows


class RMSNorm(nn.Module):
    eps = 1e-6

    def __init__(self, size, affine=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=torch.bfloat16)) if affine else None

    def forward(self, x):
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
        if self.weight is not None:
            value = value * self.weight.float()
        return value.to(x.dtype)


def modulate(x, tables, prefix, residual=None):
    """BF16 rms(x) * modulation, the first prefix tokens with the t = 0 row and the others with the t = 0.5 row of tables ((shifts,
    scales - 1), each (2, dim)); added to residual (FP32 sum, one BF16 rounding) when given."""
    return modulate_rows(x, tables, prefix, residual) if prefix else modulate_rows(x, tuple(t[1:] for t in tables), 0, residual)


def modulated(x, tables, prefix):
    """modulate(x, tables, prefix) for an input that only linears read: an mmgp RowSource (editing_backbone.modulated), else the tensor."""
    return modulated_rows(x, tables, prefix) if prefix else modulated_rows(x, tuple(t[1:] for t in tables), 0)


class RefinerAttention(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.q_proj, self.k_proj, self.v_proj, self.x_proj = (nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16) for _ in range(4))
        self.q_layernorm, self.k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)

    def forward(self, x_list, rope):
        """Attention of the tokens x (tokens, dim), handed off in x_list, rope the (1, tokens, 1, pairs, 2) split-half table (WanGP channel
        order): per-head RMSNorm and rotation in FP32, rounded once (as released), fused with the attention's INT8 quantization where it runs."""
        tokens = x_list[0].shape[0]
        norm_rope = lambda query, key, group: ops.split_half_norm_rope_(query, key, rope, None, self.q_layernorm, self.k_layernorm)
        fused = lambda query, key, group, core, settings: ops.split_half_norm_rope_quant_(query, key, rope, self.q_layernorm, self.k_layernorm, core, settings)
        output = attention_kit.qkv_attention(x_list, self.q_proj, self.k_proj, self.v_proj, self.heads, self.head_dim, norm_rope, fused_quant=fused, out_proj=self.x_proj)
        return output.view(tokens, -1)


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, ffn):
        super().__init__()
        self.self_attention = RefinerAttention(hidden, heads)
        self.x_mlp = GatedMLP(hidden, ffn)
        self.x_modulation_offset = ModulationTable(2, 4, hidden)

    def forward(self, video, prefix, rope):
        """video (rows, dim) updated in place."""
        shifts, scales = self.x_modulation_offset.rows()  # (2, 4, dim): t = 0 (prefix rows), t = 0.5; (scale, gate, mlp scale, mlp gate)
        scale, gate, mlp_scale, mlp_gate = ((shifts[:, k], scales[:, k]) for k in range(4))
        attended = self.self_attention([modulated(video, scale, prefix)], rope)
        modulate(attended, gate, prefix, video)
        attended = None
        return modulate(self.x_mlp(modulated(video, mlp_scale, prefix)), mlp_gate, prefix, video)


class FinalLayer(nn.Module):
    def __init__(self, hidden, channels):
        super().__init__()
        self.linear = nn.Linear(hidden, channels, dtype=torch.bfloat16)
        self.norm = RMSNorm(hidden, affine=False)
        self.scale_offset = ModulationTable(2, hidden)

    def forward(self, video, prefix):
        return self.linear(modulate(video, self.scale_offset.rows(), prefix))


class UpscaleBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)

    def forward(self, x):
        return F.silu(x + self.norm2(self.conv2(F.silu(self.norm1(self.conv1(x))))))


class SpatialUpsampler(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4 * channels, 3, padding=1)

    def forward(self, x):
        return F.pixel_shuffle(self.conv(x), 2)


class LatentUpscaler(nn.Module):
    def __init__(self, in_channels, channels, blocks):
        super().__init__()
        self.initial_conv = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, channels)
        self.res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.upsampler = SpatialUpsampler(channels)
        self.post_upsample_res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.final_conv = nn.Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, x):
        batch, _, frames, _, _ = x.shape
        hidden = F.silu(self.initial_norm(self.initial_conv(x)))
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden = self.upsampler(hidden.transpose(1, 2).flatten(0, 1))
        hidden = hidden.unflatten(0, (batch, frames)).transpose(1, 2)
        for block in self.post_upsample_res_blocks:
            hidden = block(hidden)
        skip = F.interpolate(x.transpose(1, 2).flatten(0, 1), size=hidden.shape[-2:], mode="bilinear", align_corners=False)
        return self.final_conv(hidden) + skip.unflatten(0, (batch, frames)).transpose(1, 2)


class ViduS3EditingRefiner(nn.Module):
    _offload_hooks = ["upscale"]
    _lock_dtype = torch.float32  # holds no weights itself: keeps MMGP from rounding the FP32 latents it receives to BF16

    def __init__(self, config):
        super().__init__()
        hidden, heads, depth, ffn, channels = config["hidden_size"], config["num_attention_heads"], config["num_layers"], config["ffn_hidden_size"], config["video_channels"]
        self.num_heads, self.head_dim, self.channels = heads, hidden // heads, channels
        self.patch_embed = nn.Sequential(nn.Linear(channels, hidden, dtype=torch.bfloat16), RMSNorm(hidden))
        self.vidu_blocks = nn.ModuleList(RefinerBlock(hidden, heads, ffn) for _ in range(depth))
        self.final_layer = FinalLayer(hidden, channels)
        self.upscaler = LatentUpscaler(channels, config["upscaler_channels"], config["upscaler_blocks"]).float()
        for module in self.upscaler.modules():  # the upscaler runs in FP32, as released
            module._lock_dtype = torch.float32
        self._interrupt_check = None

    def upscale(self, window):
        """window [1, channels, frames, height, width] FP32 low-resolution latents -> FP32 latents at twice the size."""
        with torch.autocast(window.device.type, enabled=False):
            return self.upscaler(window.float())

    def forward(self, state, prefix, rope):
        """Velocity (FP32, [1, channels, frames, height, width]) of state [1, channels, frames, height, width] (FP32): the first prefix tokens
        (the clean previous frame) at t = 0, the others at t = 0.5."""
        _, _, frames, height, width = state.shape
        video = self.patch_embed(state[0].permute(1, 2, 3, 0).flatten(0, 2).to(torch.bfloat16))
        for block in self.vidu_blocks:
            video = block(video, prefix, rope)
            if self._interrupt_check is not None and self._interrupt_check():
                return None
        velocity = self.final_layer(video, prefix)
        return velocity.reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0).float()
