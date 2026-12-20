# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Avatar refiner: the Editing refiner's 2x latent upscaler and t = 0.5 refinement step over a chunk's frames (the previous output
frame, re-encoded, as a clean prefix frame), with the chunk's DAC audio tokens as a second stream joined in the same attention."""
import torch
from torch import nn
from mmgp import allocator, cuda_graphs, runtime

from shared import attention_kit
from shared.kernels import ops

from .editing_backbone import GatedMLP, ModulationTable, modulate as modulate_rows, modulated as modulated_rows
from .editing_refiner import FinalLayer, LatentUpscaler, RefinerAttention, RMSNorm


class _PatchNorm(RMSNorm):
    """The preceding projection's output is disposable. Bound the FP32 intermediates without changing the per-row reduction."""
    def forward(self, x):
        norm = super().forward
        attention_kit.rows_(x.unsqueeze(0), lambda rows, first, last: norm(rows))
        return x


class AvatarRefinerAttention(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        linear = lambda: nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.q_proj, self.k_proj, self.v_proj, self.x_proj = linear(), linear(), linear(), linear()
        self.a_q_proj, self.a_k_proj, self.a_v_proj, self.a_proj = linear(), linear(), linear(), linear()
        self.q_layernorm, self.k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)
        self.a_q_layernorm, self.a_k_layernorm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)

    def forward(self, x_list, a_list, rope):
        """Attention of the video tokens x (tokens, dim) and audio tokens a joined, each handed off in its list, rope the joined
        (1, video + audio tokens, 1, pairs, 2) split-half table: per-head RMSNorm of each stream and rotation in FP32, rounded once, in
        place (fused with the attention's INT8 quantization where it runs). The video and audio outputs, each projected."""
        tokens, total = x_list[0].shape[0], x_list[0].shape[0] + a_list[0].shape[0]
        streams = [(x_list, (self.q_proj, self.k_proj, self.v_proj)), (a_list, (self.a_q_proj, self.a_k_proj, self.a_v_proj))]
        norms = ((self.q_layernorm, self.a_q_layernorm), (self.k_layernorm, self.a_k_layernorm))

        def norm_rope(query, key, group):
            for tensor, (video_norm, audio_norm) in zip((query, key), norms):
                if tensor is not None:
                    ops.split_half_norm_rope_(tensor[:, :tokens], None, rope[:, :tokens], None, video_norm, video_norm)
                    ops.split_half_norm_rope_(tensor[:, tokens:], None, rope[:, tokens:], None, audio_norm, audio_norm)

        segments = lambda video_norm, audio_norm: [(0, tokens, video_norm), (tokens, total, audio_norm)]
        fused = lambda query, key, group, core, settings: ops.split_half_norm_rope_quant_(query, key, rope, segments(*norms[0]), segments(*norms[1]), core, settings)
        out = attention_kit.joint_qkv_attention(streams, self.heads, self.head_dim, norm_rope, fused_quant=fused)[0]
        return self.x_proj(out[:tokens].flatten(1)), self.a_proj(out[tokens:].flatten(1))


class AvatarRefinerBlock(nn.Module):
    def __init__(self, hidden, heads, ffn, video_ffn=None, joint=True):
        super().__init__()
        self.self_attention = (AvatarRefinerAttention if joint else RefinerAttention)(hidden, heads)
        self.x_mlp = GatedMLP(hidden, video_ffn or ffn)
        self.a_mlp = GatedMLP(hidden, ffn) if joint else None
        self.x_modulation_offset = ModulationTable(2, 4, hidden)
        self.a_modulation_offset = ModulationTable(4, hidden) if joint else None

    cuda_graph_replay_outputs = "inputs"

    def cuda_graph_replay_key(self, video, audio, span, times, rope):
        attn = self.self_attention
        if type(self) is not AvatarRefinerBlock or type(attn) not in (AvatarRefinerAttention, RefinerAttention):
            return None
        return (attn.heads, attn.head_dim, self.a_mlp is not None, attn.q_layernorm.eps, attn.k_layernorm.eps)

    def forward(self, video, audio, span, times, rope):
        """video (rows, dim) and audio (tokens, dim) updated in place; frames of span tokens, times the modulation row of each frame (0: the
        prefix frame at t = 0, 1: the new frames at t = 0.5)."""
        shifts, scales = self.x_modulation_offset.rows()  # (2, 4, dim): t = 0, t = 0.5; (scale, gate, mlp scale, mlp gate)
        # Gather once per table. Keep each modulation row contiguous for
        # projections that prepare their inputs straight from the residual.
        shifts, scales = (table.transpose(0, 1).index_select(1, times) for table in (shifts, scales))
        rows = lambda k: (shifts[k], scales[k])  # (frames, dim)
        if self.a_mlp is None:
            # The compact student carries its audio state to the next joint
            # block. The image stream uses the standard video-only attention.
            vx = self.self_attention([modulated_rows(video, rows(0), span)], rope[:, :video.shape[0]])
        else:
            a_table = self.a_modulation_offset.rows()
            a_row = lambda k: tuple(t[k:k + 1] for t in a_table)
            vx, ax = self.self_attention([modulated_rows(video, rows(0), span)], [modulate_rows(audio, a_row(0))], rope)
        modulate_rows(vx, rows(1), span, residual=video)
        vx = None
        modulate_rows(self.x_mlp(modulated_rows(video, rows(2), span)), rows(3), span, residual=video)
        if self.a_mlp is not None:
            modulate_rows(ax, a_row(1), residual=audio)
            ax = None
            modulate_rows(self.a_mlp(modulated_rows(audio, a_row(2))), a_row(3), residual=audio)
        return video, audio


class ViduS3AvatarRefiner(nn.Module):
    _offload_hooks = ["upscale"]
    _lock_dtype = torch.float32  # holds no weights itself: keeps MMGP from rounding the FP32 latents it receives to BF16

    def __init__(self, config):
        super().__init__()
        hidden, heads, depth, ffn, channels = config["hidden_size"], config["num_attention_heads"], config["num_layers"], config["ffn_hidden_size"], config["video_channels"]
        self.upscaler = LatentUpscaler(channels, config["upscaler_channels"], config["upscaler_blocks"]).float()
        for module in self.upscaler.modules():  # the upscaler runs in FP32, as released
            module._lock_dtype = torch.float32
        self.num_heads, self.head_dim, self.channels = heads, hidden // heads, channels
        self.audio_interpolation = config["rope_interpolate_factor"]
        self.patch_embed = nn.Sequential(nn.Linear(channels, hidden, dtype=torch.bfloat16), _PatchNorm(hidden))
        self.a_embed = nn.Sequential(nn.Linear(config["dac_channels"], hidden, dtype=torch.bfloat16), RMSNorm(hidden))
        widths = config.get("video_ffn", [ffn] * depth)
        joint = config.get("audio_layers", range(depth))
        self.vidu_blocks = nn.ModuleList(AvatarRefinerBlock(hidden, heads, ffn, width, i in joint) for i, width in enumerate(widths))
        # A window starts at the latent upscaler. Avoid the first speculative
        # wrap from the last transformer block straight back to block zero.
        if self.upscaler.res_blocks:
            runtime.next_block(self.vidu_blocks[-1], self.upscaler.res_blocks[0])
        self.final_layer = FinalLayer(hidden, channels)
        self._interrupt_check = None

    def upscale(self, window, timing=None):
        if timing is not None:
            timing.mark("refinerLoad")  # end of the entry hook, before the upscaler and any streamed blocks
        with torch.autocast(window.device.type, enabled=False):
            return self.upscaler(window.float())

    def _velocity(self, video, times, prefix):
        shifts, scales = self.final_layer.scale_offset.rows()
        hidden = modulate_rows(video, (shifts[times], scales[times]), prefix)
        # The small result leaves the refiner. Keep only the temporary hidden state in graph memory.
        with allocator.normal_allocations():
            return self.final_layer.linear(hidden)

    def forward(self, state, prefix, rope, audio, audio_rope):
        """Velocity (FP32, [1, channels, frames, height, width]) of state (FP32): its first frame (prefix tokens, the previous output frame) at
        t = 0, the others at t = 0.5; audio [tokens, dac channels] (FP32) the chunk's DAC latents."""
        _, _, frames, height, width = state.shape
        # A blocking CPU list upload here drains the previous transformer passes before
        # MMGP can issue the refiner block copies. Build the same indices on the GPU.
        times = torch.ones(frames, dtype=torch.long, device=state.device)
        times[0].zero_()
        # pooled hands the embedding to the first block in its static input buffer when available.
        video = cuda_graphs.pooled(self, self.patch_embed, state[0].permute(1, 2, 3, 0).flatten(0, 2).to(torch.bfloat16))
        audio = self.a_embed(audio.to(torch.bfloat16))
        rope = torch.cat((rope, audio_rope), dim=1)  # the joined attention's table: video tokens, then audio tokens
        for block in self.vidu_blocks:
            video, audio = block(video, audio, prefix, times, rope)
            if self._interrupt_check is not None and self._interrupt_check():
                return None
        velocity = cuda_graphs.pooled(self, self._velocity, video, times, prefix)
        return velocity.reshape(frames, height, width, -1).permute(3, 0, 1, 2).unsqueeze(0).float()
