# Modifications Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from shared.utils.media_control import inference_checkpoint
# Copyright 2025 The MiniMax Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for WanGP: raw-checkpoint names, MMGP QKV splitting/offload, pruned
# AdaLN curves, shared attention backends, chunked FFNs, and early tensor release.

from bisect import bisect_right
from functools import partial
import contextlib
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from shared import attention_kit
from shared.attention import pay_attention, supports_graph_bucket

from .hyperflow import LORA_ADALN_PREFIX, DroppedBlock, row_runs, two_time_rows
from .interrupt import GenerationInterrupted
from shared.kernels import ops as kernels
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.pdd import ParallelHead
from shared.sol_core import Layout as SolLayout
from mmgp import allocator, cuda_graphs, offload, runtime
from .components.packing import (
    BUCKET_ROWS,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    MiniMaxH3PreparedReference,
    bucket_packed_sequence,
    bucket_segments,
    build_packed_sequence,
    build_ref2va_packed_sequence,
    build_row_timesteps,
    patchify_video_latents,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)


VISUAL_COND_TIMESTEP = MINIMAX_H3_KEYFRAME_NOISE_AUG
AUDIO_COND_TIMESTEP = 1.0
CONTROL_ROW_CHUNK = 4096
VSA_HEAD_SPLIT_LEVEL = 2  # VSA attends by groups of 7 heads: the group's projections and tiled copies never hold the whole sequence for all heads


def patchify_video(latent, patch_size=(1, 2, 2)):
    return patchify_video_latents(latent, patch_size)


def unpatchify_video(rows, t, h, w, c=24, patch_size=(1, 2, 2)):
    return unpatchify_video_tokens(rows, t, h * patch_size[1], w * patch_size[2], c, patch_size)


def _keyframe_timesteps(keyframes, rows_per_frame):
    """Condition-row spans of keyframes with their own noise level (softened end images / injected frames); keyframe rows come first."""
    spans, offset = [], 0
    for keyframe in keyframes or ():
        rows = keyframe["latent_frame_count"] * rows_per_frame
        if "timestep" in keyframe:
            spans.append((offset, offset + rows, keyframe["timestep"]))
        offset += rows
    return spans


def _grouped_video_timestep_rows(timestep, timestep_indices, video_slot, video_start, target_video_rows, fixed_rows):
    current_row = int(timestep_indices[video_slot])
    if not fixed_rows:
        return timestep, timestep_indices, current_row, [(video_start, video_start + target_video_rows,
                                                          current_row * 3 + MINIMAX_H3_VIDEO_TAG)]
    timestep_count = timestep.shape[0]
    timestep, remap = torch.unique(torch.cat((timestep, timestep.new_tensor([VISUAL_COND_TIMESTEP]))), sorted=True, return_inverse=True)
    timestep_indices = remap[:timestep_count][timestep_indices]
    current_row, fixed_row = int(timestep_indices[video_slot]), int(remap[-1])
    head_rows = [(0, fixed_rows, fixed_row)]
    block_rows = [(video_start, video_start + fixed_rows, fixed_row * 3 + MINIMAX_H3_VIDEO_TAG)]
    if fixed_rows < target_video_rows:
        head_rows.append((fixed_rows, target_video_rows, current_row))
        block_rows.append((video_start + fixed_rows, video_start + target_video_rows,
                           current_row * 3 + MINIMAX_H3_VIDEO_TAG))
    return timestep, timestep_indices, head_rows, block_rows


def _frame_video_timestep_rows(timestep, timestep_indices, sigma_video, target_video_rows):
    # Embed one timestep per latent frame and broadcast it over that frame's spatial rows.
    timestep_count = timestep.shape[0]
    frame_timesteps = 1.0 - sigma_video.to(device=timestep.device, dtype=torch.float32).flatten()
    timestep, remap = torch.unique(torch.cat((timestep, frame_timesteps)), sorted=True, return_inverse=True)
    timestep_indices = remap[:timestep_count][timestep_indices]
    frame_rows = remap[-frame_timesteps.numel():]
    rows_per_frame = target_video_rows // frame_timesteps.numel()
    head_rows = [(index * rows_per_frame, (index + 1) * rows_per_frame, int(row)) for index, row in enumerate(frame_rows)]
    return timestep, timestep_indices, head_rows


def _modulation_layout(layout, indices, cuts):
    """Cache CPU spans by the packed roles and any extra boundaries where video timing can change."""
    cache = layout.__dict__.setdefault("_modulation_layouts", {})
    key = (indices, cuts)  # build_row_timesteps reuses the same CPU indices for each keyframe layout
    if key not in cache:
        tags = layout.token_tags.clamp_min(0)
        segments = row_runs(indices * 3 + tags, 0, layout.sequence_length)
        starts = sorted({start for start, _, _ in segments}.union(cuts))
        cache[key] = starts, indices[starts], tags[starts], segments
    return cache[key]


def _timestep_plan(layout, sigma_video, sigma_audio, payload, latent_t, rows_per_frame, audio_t, hyperflow, forecasting):
    """Plan AdaLN and both heads on the CPU. Dynamic remaps only need one representative per constant run."""
    length = layout.sequence_length
    video_rows = latent_t * rows_per_frame
    video_start = length - video_rows
    audio_index = video_start - audio_t * 2 + min(layout.num_target_condition_audio_latents, max(audio_t - 1, 0))
    keyframes = _keyframe_timesteps(payload.get("keyframes"), rows_per_frame)
    grouped = payload.get("target_video_order") is not None
    fixed = payload.get("target_video_fixed_rows", 0) if grouped and payload.get("target_video_mask_active") else 0
    per_frame = not grouped and sigma_video.numel() == latent_t and (latent_t > 1 or not forecasting)
    if not (fixed or per_frame or hyperflow):
        # The table has a fixed order even when two roles happen to have equal times.
        # A nearly clean anchor must not set the prefix's noise level.
        video_time = 1.0 - (sigma_video[0] if sigma_video.numel() == 1 else sigma_video.max())
        timestep, indices = build_row_timesteps(
            layout, video_time, 1.0 - sigma_audio.flatten()[0], video_time.clamp_min(VISUAL_COND_TIMESTEP),
            AUDIO_COND_TIMESTEP, keyframe_timesteps=keyframes)
        _, _, _, segments = _modulation_layout(layout, indices, ())
        if grouped:  # an inactive mask still uses the first target row for the whole video
            segments = [seg for seg in segments if seg[0] < video_start]
            segments.append((video_start, length, int(indices[video_start]) * 3 + MINIMAX_H3_VIDEO_TAG))
        return timestep, None, int(indices[video_start]), int(indices[audio_index]), segments

    # These variants sort by actual times. Read the small schedule together, before projecting the input.
    schedule = [sigma_video, sigma_audio.flatten()[:1]]
    if hyperflow:
        schedule.extend(value.reshape(1) for value in payload["endpoint_sigmas"])
    times = torch.cat(schedule).cpu()
    sigma_video = times[:sigma_video.numel()]
    video_time = float(1.0 - sigma_video.max())
    condition_time = max(video_time, VISUAL_COND_TIMESTEP)
    timestep, indices = build_row_timesteps(
        layout, video_time, float(1.0 - times[sigma_video.numel()]), condition_time, AUDIO_COND_TIMESTEP, keyframe_timesteps=keyframes)
    cuts = ()
    if hyperflow:
        if per_frame:
            cuts = tuple(range(video_start, length, rows_per_frame))
        else:
            cuts = (video_start, video_start + fixed) if 0 < fixed < video_rows else (video_start,)
    starts, rows, tags, _ = _modulation_layout(layout, indices, cuts)
    video_slot = bisect_right(starts, video_start) - 1
    video_head = int(rows[video_slot])
    overrides = []
    if grouped:
        timestep, rows, video_head, overrides = _grouped_video_timestep_rows(
            timestep, rows, video_slot, video_start, video_rows, fixed)
    elif per_frame:
        timestep, rows, video_head = _frame_video_timestep_rows(timestep, rows, sigma_video, video_rows)
        overrides = [(video_start + start, video_start + stop, row * 3 + MINIMAX_H3_VIDEO_TAG) for start, stop, row in video_head]
    endpoints = None
    if hyperflow:
        pinned = [(start, stop, value) for start, stop, row in overrides if (value := float(timestep[row // 3])) != video_time]
        timestep, endpoints, rows = two_time_rows(
            layout, timestep, rows, (1.0 - float(times[-2]), 1.0 - float(times[-1])), condition_time, keyframes, pinned, row_starts=starts)
    # Equal times can merge neighboring spans. Keep explicit frame and mask overrides separate on the single-time path.
    bounds = starts + [length]
    segments = [(bounds[a], bounds[b], row) for a, b, row in row_runs(rows * 3 + tags, 0, len(starts))]
    if hyperflow:
        runs = [(bounds[a + video_slot] - video_start, bounds[b + video_slot] - video_start, row)
                for a, b, row in row_runs(rows, video_slot, len(starts))]
        video_head = runs[0][2] if len(runs) == 1 else runs
    elif overrides:
        segments = [seg for seg in segments if seg[0] < video_start] + overrides
    return timestep, endpoints, video_head, int(rows[bisect_right(starts, audio_index) - 1]), segments


def pack_audio(latent):
    return latent[0].permute(1, 2, 0).reshape(-1, latent.shape[1]).contiguous()


def unpack_audio(rows, ch=2):
    return unpack_audio_tokens(rows, rows.shape[0] // ch).permute(1, 0, 2).unsqueeze(0)


def get_linear_split_map(inner_size, num_attention_heads=56, attention_head_dim=128, qkv_layout="interleaved"):
    # interleaved rows (heads, q/k/v, head_dim): MMGP keeps the fused weight and computes q, k and v from it in place (row views)
    if qkv_layout not in ("interleaved", "grouped"):
        raise ValueError(f"Unsupported MiniMax H3 QKV layout {qkv_layout!r}")
    return {"qkv_proj": {"mapped_modules": ["q_proj", "k_proj", "v_proj"], "split_sizes": [inner_size] * 3, "num_attention_heads": num_attention_heads,
                         "attention_head_dim": attention_head_dim, "interleaved": qkv_layout == "interleaved"}}


def _take(x_list):
    x = x_list[0]
    x_list.clear()
    return x


def _to_dtype(x_list, dtype):
    x = _take(x_list)
    return x if x.dtype == dtype else x.to(dtype)


def _rope_table(angles, dtype):
    return torch.stack((angles.cos(), angles.sin()), dim=-1).unsqueeze(0).unsqueeze(2).to(dtype)


class TimeEmbedder(nn.Module):
    def __init__(self, freq_dim, hidden, out, dtype=None, device=None):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = nn.Linear(freq_dim, hidden, bias=True, dtype=dtype, device=device)
        self.proj_out = nn.Linear(hidden, out, bias=True, dtype=dtype, device=device)

    def forward(self, timestep):
        half = self.freq_dim // 2
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timestep.device) / half)
        angles = timestep.to(torch.float32).unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return self.proj_out(F.silu(self.proj_in(embedding)))


class RotaryEmbedding(nn.Module):
    def __init__(self, freq_dim, theta=10000.0, device=None):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, 2 * freq_dim, 2, dtype=torch.float32, device=device) / (2 * freq_dim)))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, position_ids, device):
        positions = position_ids.to(device=device, dtype=torch.float32)
        frequencies = positions.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        return torch.cat(frequencies.unbind(dim=1), dim=-1)


class MLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=None, device=None):
        super().__init__()
        self.fc1 = nn.Linear(hidden, 2 * ffn, bias=False, dtype=dtype, device=device)
        self.fc2 = nn.Linear(ffn, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x_list, residual=None, gate=None, segments=None, lora_rows=None):
        """fc2(swiglu(fc1(x))) by chunks (kernels.mlp), written over x; with a residual, added to it per segment (start, stop, row)
        scaled by gate[row] and written there. lora_rows: the rows of the model's own LoRA (an mmgp offload.InternalLoraRows)."""
        if residual is None:
            return kernels.mlp(x_list, self.fc1, self.fc2, "swiglu", lora_rows=lora_rows)
        return kernels.mlp(x_list, self.fc1, self.fc2, "swiglu", residual=residual, segments=[(start, stop, gate[row]) for start, stop, row in segments], lora_rows=lora_rows)


class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, eps, sol_attention=None, vdn=False, vsa=False, dtype=None, device=None):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.sol_attention = sol_attention
        inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden, 3 * inner, bias=False, dtype=dtype, device=device)
        self.qkv_interleaved = False  # rows of an unsplit qkv_proj (heads, q/k/v, head_dim) rather than (q/k/v, heads, head_dim)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.out_proj = nn.Linear(inner, hidden, bias=False, dtype=dtype, device=device)
        if vsa:  # FastH3's trained VSA compression gate: one value per token and head channel
            self.gate_proj = nn.Linear(hidden, inner, bias=False, dtype=dtype, device=device)
        if vdn:
            from .vdn_attention import VDNHybridAttention
            self.vdn = VDNHybridAttention(hidden, heads, head_dim, dtype=dtype, device=device)

    def _norm_rope_(self, query, key, rope, packed_rope, allow_fusion):
        kernels.split_half_norm_rope_(query, key, rope, packed_rope, self.q_norm, self.k_norm, allow_fusion=allow_fusion)

    def _out_projection(self, attention_list, seq_len, residual, gate, segments, lora_rows=None):
        return kernels.project(self.out_proj, [_take(attention_list).reshape(seq_len, -1)], residual, gate, segments, lora_rows)

    def forward(self, x_list, rope=None, transformer_options=None, residual=None, gate=None, segments=None, input_again=None, lora_rows=None,
                attention_mask=None, history=None):
        if history is not None:
            from .yimu import history_attention
            return history_attention(self, x_list, residual, gate, segments, rope, *history)
        solar = self.__dict__.get("solar")  # SolarWM's passes (solarwm.SolarHistory): its camera, window and history
        if lora_rows is not None and (solar is not None or hasattr(self, "vdn")):
            raise NotImplementedError("A LoRA on a range of rows is not supported with VDN or SolarWM")
        if solar is not None:
            return solar(self, x_list, residual, gate, segments)
        x = _take(x_list)
        seq_len = x.rows() if isinstance(x, offload.RowSource) else x.shape[0]  # a RowSource (1, rows, dim): attention_kit.EXTREME_LOW_VRAM
        packed_rope = None
        indexed = kernels.is_indexed_rope(rope)
        if isinstance(rope, tuple) and not indexed:
            rope, packed_rope = rope
        # several images of one layout have their rows one after the other; the rope table covers one of them
        batch = 1 if rope is None else seq_len // (len(rope[1]) if indexed else rope.shape[1])
        tokens = seq_len // batch
        use_veda = hasattr(self, "veda") and self.veda.policy.enabled and self.veda.layer not in self.veda.policy.full_layers
        use_vsa = hasattr(self, "vsa") and self.vsa.policy.enabled
        allow_fusion = not hasattr(self, "vdn")
        split_qkv = hasattr(self, "q_proj")
        if isinstance(x, offload.RowSource) and not (split_qkv and not hasattr(self, "vdn") and batch == 1):
            x = x.materialize().view(seq_len, -1)  # read whole by the paths other than the kit's
        vdn_input = x if hasattr(self, "vdn") else None
        if split_qkv and not hasattr(self, "vdn"):
            x_list, x = [x.view(batch, tokens, x.shape[-1]) if batch > 1 else x], None
            # VSA: q, k, v and the gate are projected by head groups from one prepared input, so the tiled copies stay bounded
            # the kit applies out_proj: with the heads split, it reads each group's output as its weight format allows (INT8: one byte)
            output = attention_kit.qkv_attention(x_list, self.q_proj, self.k_proj, self.v_proj, self.heads, self.head_dim,
                                                    lambda query, key, group: self._norm_rope_(query, key, rope, packed_rope, allow_fusion),
                                                    fused_quant=(lambda query, key, group, core, settings:
                                                                 kernels.split_half_norm_rope_quant_(query, key, rope, self.q_norm, self.k_norm, core, settings,
                                                                                                     valid_rows=attention_mask)) if allow_fusion else None,
                                                    sample_query=(lambda q, ids, core: kernels.norm_rope_query_sample(q, ids, rope, self.q_norm, core)) if allow_fusion else None,
                                                    attention_fn=self.vsa if use_vsa else self.veda if use_veda else None,
                                                    attention_mask=attention_mask,
                                                    right_padded=attention_mask is not None,
                                                    sol_tau=self.sol_attention.tau if self.sol_attention is not None else None,
                                                    sage3_layout=("joint", self.sol_attention.sink_tokens) if self.sol_attention is not None else None,
                                                    sol3_prefix_tokens=self.sol_attention.sink_tokens if self.sol_attention is not None else 0,
                                                    sol_blocks=self.sol_attention.blocks if self.sol_attention is not None else None,
                                                    extra_proj=self.gate_proj if use_vsa else None, head_split_level=VSA_HEAD_SPLIT_LEVEL if use_vsa else None,
                                                    loop_heads=not use_vsa and not use_veda,
                                                    out_proj=self.out_proj, residual=residual, gate=gate, segments=segments, lora_rows=lora_rows)
            return output if residual is not None else output.view(seq_len, -1)
        vsa_gate = [self.gate_proj(x).view(1, seq_len, self.heads, self.head_dim)] if use_vsa else None
        if split_qkv and hasattr(self, "vdn"):  # VDN projects q, k and v when it needs them: its linear branch reads them raw
            x_list, x, vdn_input = [x], None, None
            return self.vdn(x_list, (self.q_proj, self.k_proj, self.v_proj), lambda query, key: self._norm_rope_(query, key, rope, packed_rope, False),
                            self.out_proj, input_again)
        x_list, x = [x], None
        qkv = kernels.project(self.qkv_proj, x_list, lora_rows=lora_rows)
        if self.qkv_interleaved:
            query, key, value = qkv.view(batch, tokens, self.heads, 3, self.head_dim).unbind(3)
        else:
            query, key, value = qkv.split(self.heads * self.head_dim, dim=-1)
            query = query.view(batch, tokens, self.heads, self.head_dim)
            key = key.view(batch, tokens, self.heads, self.head_dim)
            value = value.view(batch, tokens, self.heads, self.head_dim)
        value = value.clone()
        del qkv
        if hasattr(self, "vdn"):  # fused q/k/v projection: k gets storage of its own, normalized in place
            x_handoff, qkv = [vdn_input], [query, key.contiguous(), value]
            vdn_input = query = key = value = None
            return self.vdn(x_handoff, qkv, lambda query, key: self._norm_rope_(query, key, rope, packed_rope, False), self.out_proj)
        self._norm_rope_(query, key, rope, packed_rope, allow_fusion)
        qkv_list = [query, key, value]
        del query, key, value
        if use_vsa:
            attention = self.vsa(qkv_list, attention_kit.HeadGroup(range(self.heads), range(self.heads), None), vsa_gate)
            vsa_gate = None
        elif use_veda:
            attention = self.veda(qkv_list, attention_kit.HeadGroup(range(self.heads), range(self.heads), None))
        else:
            attention = pay_attention(qkv_list, recycle_q=True, attention_mask=attention_mask,
                                      sage3_layout=("joint", self.sol_attention.sink_tokens) if self.sol_attention is not None else None,
                                      sol3_prefix_tokens=self.sol_attention.sink_tokens if self.sol_attention is not None else 0,
                                      sol_tau=self.sol_attention.tau if self.sol_attention is not None else None,
                                      sol_blocks=self.sol_attention.blocks if self.sol_attention is not None else None)
        attention_list, attention = [attention], None
        return self._out_projection(attention_list, seq_len, residual, gate, segments, lora_rows)


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, eps, qk_eps, dtype=None, device=None):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, dtype=dtype, device=device)
        self.norm2 = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device)

    def forward(self, x_list):
        hidden = _take(x_list)
        hidden = self.attn([self.norm1(hidden)], residual=hidden)
        return kernels.mlp([self.norm2(hidden)], self.mlp.fc1, self.mlp.fc2, "swiglu", residual=hidden)


class TokenRefiner(nn.Module):
    def __init__(self, layers, hidden, heads, head_dim, ffn, eps, qk_eps, out_eps, dtype=None, device=None):
        super().__init__()
        self.blocks = nn.ModuleList([RefinerBlock(hidden, heads, head_dim, ffn, eps, qk_eps,
                                                   dtype=dtype, device=device) for _ in range(layers)])
        self.final_norm = nn.RMSNorm(hidden, eps=out_eps, dtype=dtype, device=device)
        self._interrupt = False

    def forward(self, x_list):
        hidden = _take(x_list)
        for block in self.blocks:
            if self._interrupt:
                raise GenerationInterrupted
            hidden = block([hidden])
        return self.final_norm(hidden)


class AdalnProj(nn.Module):
    def __init__(self, time_dim, hidden, expand, modalities=3, apply_silu=True, dtype=None, device=None):
        super().__init__()
        self.hidden = hidden
        self.expand = expand
        self.modalities = modalities
        self.apply_silu = apply_silu
        self.linear = nn.Linear(time_dim, expand * modalities * hidden, bias=True, dtype=dtype, device=device)

    def forward(self, temb):
        offset = None
        if temb.shape[-1] != self.linear.in_features:  # HyperFlow LoRA on pruned curves: the rows' AdaLN offsets follow their curve
            temb, offset = temb.split((self.linear.in_features, temb.shape[-1] - self.linear.in_features), dim=-1)
        if self.apply_silu:
            temb = F.silu(temb)
        output = self.linear(temb.to(self.linear.weight.dtype))
        if offset is not None:
            output = output.add_(offset.to(output.dtype))
        return output.view(-1, self.expand * self.hidden).chunk(self.expand, dim=-1)


def _norm_modulate(norm, hidden, shift_scale, segments):
    # Hidden is the borrowed residual; only the normalized result is disposable.
    shift, scale = shift_scale
    shift_scale.clear()
    return kernels.norm_modulate([hidden], norm, shift, scale, segments)


def _norm_modulate_rows(norm, hidden, shift_scale, segments, shape=None):
    """_norm_modulate as an mmgp RowSource made by ranges of rows of hidden (rows, dim), of the given shape ((1, rows, dim) for the
    attention kit), for an FFN that reads it chunk by chunk (kernels.mlp) or an attention that makes it again by head group: never
    whole beside the residual (kernels.norm_modulate_rows, its INT8 form made in one pass for the attention)."""
    shift, scale = shift_scale
    shift_scale.clear()
    return kernels.norm_modulate_rows(hidden, norm, shift, scale, segments, shape)


def _gated_residual(hidden_list, gate_list, branch_list, segments):
    hidden = _take(hidden_list)
    gate, branch = gate_list[0].to(hidden.dtype), _take(branch_list)
    gate_list.clear()
    return kernels.gated_residual_(hidden, [branch], gate, segments=segments, round_branch=True)


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, time_dim, eps, qk_eps, apply_silu=True,
                 adaln_dtype=None, sol_attention=None, vdn=False, vsa=False, dtype=None, device=None):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, sol_attention=sol_attention, vdn=vdn, vsa=vsa, dtype=dtype, device=device)
        self.norm2 = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(time_dim, hidden, 6, apply_silu=apply_silu,
                                    dtype=adaln_dtype or dtype, device=device)

    def cuda_graph_replay_key(self, *args, **kwargs):
        # A bucket mask is a graph input shared by all layers. Signatures and per-row LoRAs use different outputs or state.
        attn, proj = self.attn, self.adaln_proj
        if (len(args) != 4 or (kwargs and kwargs.keys() not in ({"attention_mask"}, {"history"})) or type(self) is not DiTBlock or hasattr(self, "control") or not hasattr(attn, "q_proj")
                or (attn.sol_attention is not None and attn.sol_attention.blocks is not None)
                or any(hasattr(attn, mode) for mode in ("vdn", "vsa", "veda", "solar"))):
            return None
        return (attn.heads, attn.head_dim, self.norm1.eps, self.norm2.eps, attn.q_norm.eps, attn.k_norm.eps,
                proj.apply_silu, proj.modalities, proj.expand, proj.hidden,
                None if attn.sol_attention is None else (attn.sol_attention.sink_tokens, attn.sol_attention.tau))

    @staticmethod
    def _gated_branch(hidden, gate, branch, segments, signature_stride, signature=None):
        kernels.gated_residual_(hidden, [branch], gate, segments=segments, round_branch=True)
        # Sample the gated branch (gated in place) before it is released; never materialize a full block residual copy.
        sampled = branch.reshape(-1)[::signature_stride]
        if signature is None:
            signature = sampled.clone()
        else:
            signature.add_(sampled)
        return hidden, signature

    def forward(self, x_list, temb, segments, rope, residual_signature_elements=0, lora_rows=None, attention_mask=None, history=None):
        residual_list = [_take(x_list)]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)
        gate_msa, gate_mlp = kernels.residual_gate_pair(gate_msa, gate_mlp, residual_list[0])
        if lora_rows is not None:  # (adapter, first row, last row + 1, multiplier) of a LoRA the model applies itself (mmgp offload.own_lora) and the rows it applies to
            if residual_signature_elements or hasattr(self.attn, 'vdn'):
                raise NotImplementedError("A LoRA on a range of rows is not supported with VDN or the first block cache")
            lora_rows = offload.InternalLoraRows(self.attn.out_proj, *lora_rows)
        if not residual_signature_elements and not hasattr(self.attn, 'vdn'):
            # The attention and the FFN add their outputs to the residual themselves, on and off the INT8 kernels' fused path (a
            # LoRA, 16-bit weights): the attention by parts of rows where the kit keeps out_proj's input by head groups, the FFN chunk
            # by chunk (with a LoRA, its output pass and the update in one kernel), so that no whole branch sits beside the residual.
            # Extreme low VRAM: the attention's and the FFN's inputs given by ranges of rows (RowSources), never whole beside the
            # residual: the attention makes its input again for each head group, the FFN chunk by chunk as it reads it (more kernels
            # in a block's graph: the FFN alone 33 nodes on H3 at 1080p 15 s)
            extreme, residual = attention_kit.extreme_low_vram(), residual_list[0]
            h_list = [_norm_modulate_rows(self.norm1, residual, [shift_msa, scale_msa], segments, (1, *residual.shape)) if extreme
                      else _norm_modulate(self.norm1, residual, [shift_msa, scale_msa], segments)]
            if attention_mask is not None:
                # Mask before the bias-free projections too. AdaLN and residual updates can
                # make unused rows nonzero and contaminate the attention quantizers.
                # Only this suffix can contain unused rows. Keep its shape fixed on replay.
                first = max(0, attention_mask.numel() - (BUCKET_ROWS - 1))
                ignored = ~attention_mask.view(-1, 1)[first:]
                if extreme:
                    source = h_list.pop()
                    def fill(start, stop):
                        rows = source.fill(start, stop)
                        if stop > first:
                            begin = max(first, start)
                            rows[..., begin - start:, :].masked_fill_(ignored[begin - first:stop - first], 0)
                        return rows
                    h_list.append(offload.RowSource(source.shape, source.dtype, source.device, fill))
                else:
                    h_list[0][first:].masked_fill_(ignored, 0)
            if lora_rows is not None:
                hidden = self.attn(h_list, rope=rope, residual=residual_list[0], gate=gate_msa, segments=segments, lora_rows=lora_rows)
                h_list = [(_norm_modulate_rows if extreme else _norm_modulate)(self.norm2, hidden, [shift_mlp, scale_mlp], segments)]
                return self.mlp(h_list, residual=hidden, gate=gate_mlp, segments=segments, lora_rows=lora_rows)
            hidden = self.attn(h_list, rope=rope, residual=residual_list[0], gate=gate_msa, segments=segments, attention_mask=attention_mask, history=history)
            h_list = [(_norm_modulate_rows if extreme else _norm_modulate)(self.norm2, hidden, [shift_mlp, scale_mlp], segments)]
            return self.mlp(h_list, residual=hidden, gate=gate_mlp, segments=segments)
        h_list = [_norm_modulate(self.norm1, residual_list[0], [shift_msa, scale_msa], segments)]
        if not residual_signature_elements:  # VDN computes its input again rather than keeping it (input_again)
            input_again = (lambda: _norm_modulate(self.norm1, residual_list[0], [shift_msa, scale_msa], segments)) if hasattr(self.attn, 'vdn') else None
            residual_list = [_gated_residual(residual_list, [gate_msa], [self.attn(h_list, rope=rope, input_again=input_again)], segments)]
            h_list = [_norm_modulate(self.norm2, residual_list[0], [shift_mlp, scale_mlp], segments)]
            return _gated_residual(residual_list, [gate_mlp], [self.mlp(h_list)], segments)

        hidden = _take(residual_list)
        signature_stride = max(1, math.ceil(hidden.numel() / residual_signature_elements))
        input_again = (lambda: _norm_modulate(self.norm1, hidden, [shift_msa, scale_msa], segments)) if hasattr(self.attn, 'vdn') else None
        branch = self.attn(h_list, rope=rope, input_again=input_again)
        hidden, signature = self._gated_branch(hidden, gate_msa.to(hidden.dtype), branch, segments, signature_stride)
        del branch
        h_list = [_norm_modulate(self.norm2, hidden, [shift_mlp, scale_mlp], segments)]
        branch = self.mlp(h_list)
        hidden, signature = self._gated_branch(hidden, gate_mlp.to(hidden.dtype), branch, segments, signature_stride, signature)
        return hidden, signature


class ControlBlock(DiTBlock):
    """VideoX-Fun ControlNet-Union block attached to the main block it feeds (only one control stream is kept alive)."""

    def __init__(self, hidden, *args, first=False, dtype=None, device=None, **kwargs):
        super().__init__(hidden, *args, dtype=dtype, device=device, **kwargs)
        if first:
            self.before_proj = nn.Linear(hidden, hidden, bias=True, dtype=dtype, device=device)
        self.after_proj = nn.Linear(hidden, hidden, bias=True, dtype=dtype, device=device)


def _chunk_rows(start, stop, chunk=CONTROL_ROW_CHUNK):
    return ((offset, min(stop, offset + chunk)) for offset in range(start, stop, chunk))


PATCH_PROJ_ROWS = 16384  # Bound the FP32 output of each patch projection (4.3 GB unchunked at 1080p, 361 frames).


def _project_into(hidden, indices, projection, rows, dtype):
    """hidden[indices] = projection(rows).to(dtype), by chunks of PATCH_PROJ_ROWS rows (each row on its own)."""
    for start in range(0, rows.shape[0], PATCH_PROJ_ROWS):
        stop = min(rows.shape[0], start + PATCH_PROJ_ROWS)
        projected = projection(rows[start:stop])
        # Packed video/audio indices are distinct. Cast on the scatter store so
        # the graph pool never has to fit a second copy of this projection.
        if (indices.stride(0) != 1 or projected.stride(-1) != 1
                or kernels.scatter_rows_(hidden, indices, projected, first=start) is None):
            hidden.index_copy_(0, indices[start:stop], projected.to(dtype))
        del projected


class InputPreparation(nn.Module):
    def __init__(self, model):
        super().__init__()
        # Reference the hooked projections without registering this stage on the model:
        # checkpoint paths, LoRA names and MMGP weight groups stay unchanged.
        self.video_patch_proj = model.video_patch_proj
        self.audio_patch_proj = model.audio_patch_proj
        self.patch_size = model.patch_size
        self.hidden_size = model.hidden_size

    def forward(self, video_x, audio_x, text_embeds, text_indices, video_indices,
                audio_indices, target_video_order, cond_video, cond_audio, sequence_length, dtype):
        video_rows = patchify_video(video_x.to(torch.float32), self.patch_size)
        if target_video_order is not None:
            video_rows = video_rows.index_select(0, target_video_order)
        audio_rows = pack_audio(audio_x.to(torch.float32))
        if cond_video is not None:
            video_rows = torch.cat((cond_video, video_rows))
        if cond_audio is not None:
            audio_rows = torch.cat((cond_audio, audio_rows))
        hidden = torch.empty((sequence_length, self.hidden_size), device=video_x.device, dtype=dtype)
        hidden.index_copy_(0, text_indices, text_embeds)
        _project_into(hidden, video_indices, self.video_patch_proj, video_rows, dtype)
        del video_rows
        if self.audio_patch_proj is not None:  # H3-Image has no audio stream
            _project_into(hidden, audio_indices, self.audio_patch_proj, audio_rows, dtype)
        return hidden


FINAL_CHUNK_ROWS = 8192  # rows of the final layer per chunk while the attention heads are split


def _prediction_rows(x_list, inverse_order, dtype):
    rows = _take(x_list)
    if inverse_order is not None:
        rows = rows.index_select(0, inverse_order)
    return _to_dtype([rows], dtype)


class FinalLayer(nn.Module):
    def __init__(self, hidden, time_dim, video_dim, audio_dim, eps, apply_silu=True,
                 adaln_dtype=None, pdd_num_steps=None, audio=True, dtype=None, device=None):
        super().__init__()
        self.audio_dim = audio_dim
        self.norm = nn.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(time_dim, hidden, 2, modalities=1, apply_silu=apply_silu,
                                    dtype=adaln_dtype or dtype, device=device)
        if pdd_num_steps is None:
            self.video_out = nn.Linear(hidden, video_dim, bias=True, dtype=torch.float32, device=device)
            self.audio_out = nn.Linear(hidden, audio_dim, bias=True, dtype=torch.float32, device=device) if audio else None
        else:
            self.video_out = ParallelHead(hidden, video_dim, pdd_num_steps, device=device)
            self.audio_out = ParallelHead(hidden, audio_dim, pdd_num_steps, device=device) if audio else None

    def _head(self, h_list, shift, scale, row, output, *, persistent=False):
        hidden = _take(h_list)
        rows = row if isinstance(row, list) else [(0, hidden.shape[0], row)]
        # In Extreme mode only the final result must survive the next graph replay.
        # Write it outside the pool so pooled() need not copy it out of scratch.
        result_scope = allocator.normal_allocations if persistent else contextlib.nullcontext
        whole = hidden.shape[0] * hidden.shape[1] * (scale.element_size() + 4)  # the norm output and its FP32 copy
        if hidden.shape[0] <= FINAL_CHUNK_ROWS or not attention_kit.chunking_needed(hidden.device, whole, ("h3 final", hidden.shape[0], hidden.shape[1])):
            normalized = kernels.norm_modulate([hidden], self.norm, shift, scale, rows, dtype=scale.dtype).to(torch.float32)
            with result_scope():
                return output(normalized)
        # Smart Inputs Chunker: the norm output and its FP32 copy by chunks of rows, where the whole stream's would be the
        # generation's VRAM peak. Same time; cuBLAS sums the FP32 output linear in another order per row count.
        parts = []
        for start in range(0, hidden.shape[0], FINAL_CHUNK_ROWS):
            stop = min(start + FINAL_CHUNK_ROWS, hidden.shape[0])
            spans = [(max(first, start) - start, min(last, stop) - start, index) for first, last, index in rows if first < stop and last > start]
            parts.append(output(kernels.norm_modulate([hidden[start:stop]], self.norm, shift, scale, spans, dtype=scale.dtype).to(torch.float32)))
        with result_scope():
            return torch.cat(parts)

    def forward(self, x_list, temb, video_segment, audio_segment, *, eager=False, video_output=None):
        # Extreme heads run in chunks and PDD heads read a changing sampling plan.
        # The tower's Extreme attention gate has reset. This eager head has no
        # attention and may borrow existing scratch, never start its own pool.
        with cuda_graphs.scope(gated=not eager):
            if eager or isinstance(self.video_out, ParallelHead):
                return cuda_graphs.pooled(self, self._forward, x_list, temb, video_segment, audio_segment,
                                          existing_pool_only=eager, eager=eager, video_output=video_output)
            return cuda_graphs.run(self, x_list, temb, video_segment, audio_segment, method="_forward")

    def _forward(self, x_list, temb, video_segment, audio_segment, *, eager=False, video_output=None):
        hidden = _take(x_list)
        a0, a1, arow = audio_segment
        v0, v1, vrow = video_segment
        shift, scale = self.adaln_proj(temb)
        h_list = [hidden]
        del hidden
        audio_list = [h_list[0][a0:a1]]
        video_list = [_take(h_list)[v0:v1]]
        audio = (video_list[0].new_empty((0, self.audio_dim), dtype=torch.float32) if self.audio_out is None
                 else self._head(audio_list, shift, scale, arow, self.audio_out, persistent=eager))
        # When unpacking here, the concatenated rows are scratch too.
        video = self._head(video_list, shift, scale, vrow, self.video_out, persistent=eager and video_output is None)
        if video_output is not None:
            inverse_order, dtype, shape = video_output
            video = _prediction_rows([video], inverse_order, dtype)
            with allocator.normal_allocations():
                video = unpatchify_video_tokens(video, *shape)
        return video, audio


def _prepared_references(refs):
    prepared = []
    for ref in refs or ():
        kind = ref["kind"]
        if kind == "video_audio":
            kind = "video"
        prepared.append(MiniMaxH3PreparedReference(
            kind=kind,
            has_audio=ref.get("ref_audio_t", 0) > 0,
            num_latent_frames=ref.get("latent_t", 1),
            latent_height=ref.get("latent_h", 0),
            latent_width=ref.get("latent_w", 0),
            num_audio_latents=ref.get("ref_audio_t", 0),
            spatial_context=ref.get("spatial_context"),
            keep=ref.get("keep"),
        ))
    return prepared


class MiniMaxH3Model(nn.Module):
    def preprocess_loras(self, model_type, state_dict):
        from .lora_tables import pop_source_tag

        source_package = pop_source_tag(state_dict)
        grouped_qkv = state_dict.pop("__h3_grouped_qkv__", None) is not None
        for key in [key for key in state_dict if key.startswith(LORA_ADALN_PREFIX)]:  # the HyperFlow LoRA's AdaLN offsets: read by the pipeline
            state_dict.pop(key)
        attention = self.blocks[0].attn
        split_map = get_linear_split_map(self.attention_inner_size, attention.heads, attention.head_dim)
        modules = dict(self.named_modules())
        names = set(modules)
        if self.audio_patch_proj is None:  # H3-Image: audio adapters resolve whatever their naming, and are skipped below
            names |= {"audio_patch_proj", "final_layer.audio_out", "final_layer.audio_out.linear"}
        state_dict = convert_lora_keys(state_dict, names, fused_split_map=split_map, split_linear_modules_map=split_map)
        state_dict = {key.removeprefix("diffusion_model."): value for key, value in state_dict.items()}
        # ComfyUI bundles per-layer backend preferences as uint8 JSON tensors.
        # Keep WanGP's attention selection and leave other unknown keys for MMGP to reject.
        config_suffix = ".comfy_attention.config"
        ignored_configs = [key for key in state_dict if key.endswith(config_suffix)
                           and isinstance(modules.get(key[:-len(config_suffix)]), Attention)]
        for key in ignored_configs:
            state_dict.pop(key)
        if ignored_configs:
            tqdm.write(f"MiniMax H3 LoRA: ignored {len(ignored_configs)} ComfyUI attention configurations; using WanGP's selected attention backend.")
        diffusers_format = any(key.startswith(("transformer_blocks.", "token_refiner.refiner_blocks.",
                                               "time_embedder.linear_", "audio_proj_in.", "proj_in.",
                                               "context_embedder.", "norm_out.", "audio_proj_out.", "proj_out."))
                               for key in state_dict)
        converted = {}
        for key, value in state_dict.items():
            if grouped_qkv and key.endswith(".attn.qkv_proj.lora_B.weight") and attention.qkv_interleaved:
                # Only the unsplit native BF16 layout interleaves heads. MMGP splits grouped LoRA rows directly.
                value = value.reshape(3, attention.heads, attention.head_dim, -1).transpose(0, 1).reshape_as(value).contiguous()
            key = key.replace(".lora_A.turbo.weight", ".lora_A.weight").replace(".lora_B.turbo.weight", ".lora_B.weight")
            if key.startswith("lora_unet_"):
                path, suffix = key[len("lora_unet_"):].split(".", 1)
                key = path.replace("blocks_", "blocks.", 1).replace("_attn_", ".attn.").replace("_mlp_", ".mlp.") + "." + suffix
            if key.startswith("token_refiner_blocks."):
                key = "token_refiner.blocks." + key[len("token_refiner_blocks."):]
            if diffusers_format:
                # FastVideo (YiMu) names the same value-then-gate projection fc_in.
                key = key.replace(".ff.fc_in.", ".ff.net.0.proj.").replace(".ff.fc_out.", ".ff.net.2.")
                key = key.replace(".attn.to_out.lora", ".attn.to_out.0.lora")
                diffusers_fc1 = ".ff.net.0.proj." in key
                for source, target in (("token_refiner.refiner_blocks.", "token_refiner.blocks."),
                                       ("transformer_blocks.", "blocks."),
                                       ("time_embedder.linear_1.", "time_embedder.proj_in."),
                                       ("time_embedder.linear_2.", "time_embedder.proj_out."),
                                       ("audio_proj_in.", "audio_patch_proj."), ("proj_in.", "video_patch_proj."),
                                       ("context_embedder.", "condition_proj."),
                                       ("norm_out.norm.", "final_layer.norm."),
                                       ("norm_out.linear.", "final_layer.adaln_proj.linear."),
                                       ("audio_proj_out.", "final_layer.audio_out."), ("proj_out.", "final_layer.video_out.")):
                    if key.startswith(source):
                        key = target + key[len(source):]
                        break
                for source, target in ((".attn.norm_q.", ".attn.q_norm."), (".attn.norm_k.", ".attn.k_norm."),
                                       (".attn.orig.to_out.0.", ".attn.out_proj."), (".attn.orig.to_q.", ".attn.q_proj."),
                                       (".attn.orig.to_k.", ".attn.k_proj."), (".attn.orig.to_v.", ".attn.v_proj."),
                                       (".attn.to_out.0.", ".attn.out_proj."), (".attn.to_q.", ".attn.q_proj."),
                                       (".attn.to_k.", ".attn.k_proj."), (".attn.to_v.", ".attn.v_proj."),
                                       (".attn.to_gate_compress.", ".attn.gate_proj."),
                                       (".ff.net.0.proj.", ".mlp.fc1."), (".ff.net.2.", ".mlp.fc2.")):
                    key = key.replace(source, target)
                if diffusers_fc1 and key.endswith((".lora_B.weight", ".lora_B.default.weight", ".lora_up.weight",
                                                    ".lora_up.default.weight", ".lora.B.weight", ".lora.B.default.weight",
                                                    ".lora.up.weight", ".lora.up.default.weight")):
                    value = torch.cat(value.chunk(2, dim=0)[::-1], dim=0).contiguous()
            converted[key] = value
        if self.pdd_num_steps or self.step_heads:  # PDD / per-step heads: a base-model head LoRA applies to every head through the base projection
            for wrapper in ("", "diffusion_model.", "transformer."):
                for head in ("final_layer.video_out.", "final_layer.audio_out."):
                    prefix = wrapper + head
                    for key in [key for key in converted if key.startswith(prefix) and not key.startswith(prefix + "linear.")]:
                        converted[prefix + "linear." + key[len(prefix):]] = converted.pop(key)
        from .lora_affine import convert_adaln_loras

        if self.use_adaln_curves or self.endpoint_gate is not None:
            ignored = sorted(key for key in converted if key.startswith(("time_embedder.", "endpoint_time_embedder.")))
            for key in ignored:
                converted.pop(key)
            if ignored:
                tqdm.write("MiniMax H3 LoRA: ignored unsupported pruned timestep tensors: " + ", ".join(ignored))
        if self.dropped_blocks:
            ignored = [key for key in converted if key.startswith("blocks.") and int(key.split(".", 2)[1]) in self.dropped_blocks]
            for key in ignored:
                converted.pop(key)
            if ignored:
                tqdm.write(f"MiniMax H3 LoRA: skipped {len(ignored)} tensors of the blocks this model removed ({', '.join(map(str, self.dropped_blocks))})")
        if self.audio_patch_proj is None:  # H3-Image: no audio stream for these adapters to act on
            ignored = [key for key in converted if key.startswith(("audio_patch_proj.", "final_layer.audio_out."))]
            for key in ignored:
                converted.pop(key)
            if ignored:
                tqdm.write(f"MiniMax H3 LoRA: skipped {len(ignored)} tensors of the audio stream this model does not have")
        if self.endpoint_gate is not None:
            from .hyperflow import convert_adaln_loras as convert_two_time_adaln_loras

            start = time.perf_counter()
            count = convert_two_time_adaln_loras(self, model_type, converted, source_package)
            if count:
                tqdm.write(f"MiniMax H3 LoRA: moved {count} AdaLN adapters onto HyperFlow's two-time AdaLN input in {time.perf_counter() - start:.2f}s (fitted, approximate)")
            return converted

        start = time.perf_counter()
        count, architecture, source_width, target_width = convert_adaln_loras(
            model_type, converted, self.adaln_t_table if self.use_adaln_curves else None,
            self.hybrid_ref2va_blocks, self.ref2va_adaln_t_table if self.hybrid_ref2va_blocks is not None else None,
            source_package=source_package, target_package=self.h3_lora_affine_package, checkpoint_checked=self.h3_lora_map_checked)
        if count:
            source_architecture = source_package.name if source_package is not None else architecture.upper()
            source = f"full AdaLN width {source_width}" if source_width == 2688 else f"{source_architecture} pruned AdaLN width {source_width}"
            target_architecture = "hybrid FL2VA/REF2VA" if self.hybrid_ref2va_blocks is not None else (self.h3_lora_affine_package.name if self.h3_lora_affine_package is not None else architecture.upper())
            target = f"full AdaLN width {target_width}" if target_width == 2688 else f"{target_architecture} pruned AdaLN width {target_width}"
            tqdm.write(f"MiniMax H3 LoRA: converted {count} AdaLN adapters from {source} to {target} in {time.perf_counter() - start:.2f}s")
        if hasattr(self.blocks[0].attn, "q_proj"):
            return converted
        # convert_lora_keys has normalized the factor names. CodecOPSD adapts only K and V in the last block.
        projections = split_map["qkv_proj"]["mapped_modules"]
        for name, attention in modules.items():
            if not isinstance(attention, Attention):
                continue
            down, up = [], {}
            for projection in projections:
                prefix = f"{name}.{projection}"
                a = converted.pop(prefix + ".lora_A.weight", None)
                b = converted.pop(prefix + ".lora_B.weight", None)
                if a is None and b is None:
                    continue
                if a is None or b is None:
                    raise ValueError(f"Incomplete MiniMax H3 LoRA factor pair for {prefix}")
                alpha = converted.pop(prefix + ".alpha", None)
                down.append(a)
                up[projection] = b if alpha is None else b * (float(alpha) / a.shape[0])
            if not down:
                continue
            fused = name + ".qkv_proj"
            if fused + ".lora_A.weight" in converted or fused + ".lora_B.weight" in converted:
                raise ValueError(f"MiniMax H3 LoRA targets both {fused} and its separate projections")
            # A zero-column block keeps the missing projection's output rows zero without adding rank.
            empty = down[0].new_empty((self.attention_inner_size, 0))
            weight = torch.block_diag(*(up.get(projection, empty) for projection in projections))
            if attention.qkv_interleaved:
                weight = weight.reshape(3, attention.heads, attention.head_dim, -1).permute(1, 0, 2, 3).reshape(3 * self.attention_inner_size, -1).contiguous()
            converted[fused + ".lora_A.weight"] = torch.cat(down)
            converted[fused + ".lora_B.weight"] = weight
        return converted

    def __init__(self, hidden_size=5376, num_layers=50, token_refiner_num_layers=2,
                 num_attention_heads=56, attention_head_dim=128, ffn_hidden_size=14336,
                 latents_dim=24, audio_latents_dim=32, patch_size=(1, 2, 2), text_dim=5120,
                 timestep_input_dim=256, time_embed_hidden_size=5376, time_embed_dim=2688,
                 rope_inv_freq_len=16, rope_theta=10000.0, norm_eps=1e-5, qk_norm_eps=1e-5,
                 final_norm_eps=1e-5, sigma_shift_video=12.0, sigma_shift_audio=3.0,
                 adaln_curve_grid=None, adaln_dtype=torch.float32, image_model=None,
                 hybrid_ref2va_blocks=None, pdd_num_steps=None, pdd_block_size=None, vdn=False, vsa=False,
                 control_layers=(), control_in_dim=0, dropped_blocks=(), endpoint_gate=None, step_heads=None, audio_enabled=True,
                 dwd_head=False, dtype=None, device=None, **kwargs):
        super().__init__()
        self._interrupt = False
        self.cache = None
        self.dtype = dtype
        self.hidden_size = hidden_size
        self.attention_inner_size = num_attention_heads * attention_head_dim
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.use_adaln_curves = adaln_curve_grid is not None
        self.h3_lora_affine_package = None
        self.h3_lora_map_checked = False
        self.hybrid_ref2va_blocks = hybrid_ref2va_blocks
        self.pdd_num_steps = pdd_num_steps
        self.pdd_block_size = pdd_block_size
        self.step_heads = step_heads  # H3-Image: one output head per step of its fixed schedule
        video_dim = latents_dim * math.prod(self.patch_size)
        self.video_patch_proj = nn.Linear(video_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        self.audio_patch_proj = nn.Linear(audio_latents_dim, hidden_size, bias=True, dtype=torch.float32, device=device) if audio_enabled else None
        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True, dtype=dtype, device=device)
        if self.use_adaln_curves:
            self.register_buffer("adaln_t_table", torch.empty(adaln_curve_grid, time_embed_dim, dtype=adaln_dtype, device=device))
            if hybrid_ref2va_blocks is not None:
                self.register_buffer("ref2va_adaln_t_table", torch.empty(adaln_curve_grid, time_embed_dim, dtype=adaln_dtype, device=device))
        else:
            self.time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim,
                                              dtype=torch.float32, device=device)
        self.endpoint_gate = endpoint_gate  # HyperFlow: AdaLN reads temb(t, r), r the time each step lands on
        if endpoint_gate is not None:
            self.endpoint_time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim,
                                                       dtype=torch.float32, device=device)
        self.rope = RotaryEmbedding(rope_inv_freq_len, rope_theta, device=device)
        self.token_refiner = TokenRefiner(token_refiner_num_layers, hidden_size, num_attention_heads,
                                          attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps,
                                          final_norm_eps, dtype=dtype, device=device)
        self.sol_attention = SolLayout()
        curve = {"apply_silu": not self.use_adaln_curves,
                 "adaln_dtype": adaln_dtype if self.use_adaln_curves else dtype}
        self.blocks = nn.ModuleList([DroppedBlock() if index in dropped_blocks else
                                     DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
                                              time_embed_dim, norm_eps, qk_norm_eps, **curve,
                                              sol_attention=self.sol_attention, vdn=vdn, vsa=vsa,
                                              dtype=dtype, device=device) for index in range(num_layers)])
        self.dropped_blocks = tuple(dropped_blocks)
        self.own_lora_rows = None  # set at each forward: (adapter, first row, last row + 1, multiplier) of a LoRA the model applies itself (mmgp offload.own_lora) to these rows of the packed sequence only
        self.kept_blocks = [index for index in range(num_layers) if index not in dropped_blocks]
        self.projection_peak_width = 0
        self.final_layer = FinalLayer(hidden_size, time_embed_dim, video_dim, audio_latents_dim, final_norm_eps, **curve,
                                      pdd_num_steps=pdd_num_steps or step_heads, audio=audio_enabled, dtype=dtype, device=device)
        self.control_layers = tuple(control_layers)
        for index, layer in enumerate(self.control_layers):
            self.blocks[layer].control = ControlBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
                                                      time_embed_dim, norm_eps, qk_norm_eps, **curve, first=index == 0,
                                                      sol_attention=self.sol_attention,
                                                      dtype=dtype, device=device)
        fp32_modules = [module for module in (self.video_patch_proj, self.audio_patch_proj, self.final_layer.video_out, self.final_layer.audio_out) if module is not None]
        self.dwd_head = self.dwd_release = None
        if dwd_head:  # pi-H3 Decoding Without Decoder: the last step's video rows go to a pixel head instead of the latent to the VAE
            from .dwd import MiniMaxH3DWDHead
            self.dwd_head = MiniMaxH3DWDHead(hidden_size)
            fp32_modules += [self.dwd_head.adaln_proj, self.dwd_head.refiner.norm_out, self.dwd_head.refiner.proj_out, self.dwd_head.refiner.first_frame_proj_out]
            runtime.next_block(self.dwd_head.refiner.transformer_blocks[-1], None)  # the refiner ends the generation's last step
        if self.control_layers:
            self.control_patch_proj = nn.Linear(control_in_dim * math.prod(self.patch_size), hidden_size, bias=True, dtype=torch.float32, device=device)
            fp32_modules.append(self.control_patch_proj)
        if self.use_adaln_curves:
            adaln_modules = [block.adaln_proj.linear for block in self.blocks] + [self.blocks[layer].control.adaln_proj.linear for layer in self.control_layers]
            for module in (*adaln_modules, self.final_layer.adaln_proj.linear):
                module._lock_dtype = adaln_dtype
        else:
            fp32_modules.append(self.time_embedder)  # the container too: MMGP converts a direct child's float32 arguments to its lock dtype
        if endpoint_gate is not None:
            fp32_modules.append(self.endpoint_time_embedder)
        for module in fp32_modules:
            for submodule in module.modules():
                submodule._lock_dtype = torch.float32
        # These hold no weights themselves: their locks only keep MMGP from converting their float32 arguments to BF16 (the model's
        # sigmas, its latents for the FP32 patch projections, the final layer's FP32 AdaLN input)
        self.final_layer._lock_dtype = torch.float32
        self._lock_dtype = torch.float32

    def preprocess_text_embeds(self, text_states):
        if text_states.shape[-1] == self.hidden_size:
            return text_states
        self.token_refiner._interrupt = self._interrupt
        return self.token_refiner([self.condition_proj(text_states[0])]).unsqueeze(0)

    def _check_interrupt(self):
        inference_checkpoint()
        if self._interrupt:
            raise GenerationInterrupted

    def _layout(self, text_tags, latent_t, latent_h, latent_w, audio_t, payload, bucket=False, graph_bucket=None):
        target_spatial_context = payload.get("target_spatial_context")
        signature = (text_tags.numel(), latent_t, latent_h, latent_w, audio_t, bucket, graph_bucket,
                     payload["fps"], payload.get("audio_time_offset", 0.0),
                     target_spatial_context,
                     payload.get("target_audio_condition_latents", 0),
                     payload.get("target_video_condition_frames", 0),
                     tuple((k["anchor"], k["latent_frame_count"], k.get("frame_index")) for k in payload.get("keyframes") or ()),
                     tuple((k["anchor"], k["latent_frame_count"]) for k in payload.get("audio_keyframes") or ()),
                     tuple((r["kind"], r.get("latent_t"), r.get("latent_h"), r.get("latent_w"), r.get("ref_audio_t"), r.get("spatial_context"), None if r.get("keep") is None else id(r["keep"]))
                           for r in payload.get("refs") or ()))
        if payload.get("layout_signature") == signature:
            return payload["layout"]
        with torch.device("cpu"):
            text_tags = text_tags.cpu()
            video_time_scale = 24.0 / payload["fps"]
            anchors = tuple((keyframe["anchor"], keyframe["latent_frame_count"], keyframe.get("frame_index"))
                            for keyframe in payload.get("keyframes") or ())
            audio_anchors = tuple((keyframe["anchor"], keyframe["latent_frame_count"])
                                  for keyframe in payload.get("audio_keyframes") or ())
            target_audio_condition_latents = payload.get("target_audio_condition_latents", 0)
            target_video_condition_frames = payload.get("target_video_condition_frames", 0)
            if payload.get("refs"):
                layout = build_ref2va_packed_sequence(text_tags, _prepared_references(payload["refs"]), latent_t,
                                                      latent_h, latent_w, audio_t, self.patch_size, video_time_scale,
                                                      keyframe_anchors=anchors, audio_condition_anchors=audio_anchors,
                                                      target_condition_audio_latents=target_audio_condition_latents,
                                                      target_condition_video_frames=target_video_condition_frames,
                                                       target_spatial_context=target_spatial_context, audio_time_offset=payload.get("audio_time_offset", 0.0))
            else:
                layout = build_packed_sequence(text_tags, latent_t, latent_h, latent_w, audio_t, self.patch_size,
                                               anchors, video_time_scale, audio_condition_anchors=audio_anchors,
                                               target_condition_audio_latents=target_audio_condition_latents,
                                               target_condition_video_frames=target_video_condition_frames,
                                               target_spatial_context=target_spatial_context, audio_time_offset=payload.get("audio_time_offset", 0.0))
            if graph_bucket is not None:
                device, dtype, mode = graph_bucket
                attn = self.blocks[self.kept_blocks[0]].attn
                size = layout.sequence_length + (-layout.sequence_length % BUCKET_ROWS)
                bucket = supports_graph_bucket(device, dtype, size, attn.heads, attn.head_dim, mode)
            if bucket:
                # The time planner works in H3's original text-first coordinates.
                payload["time_layout"] = layout
                layout = bucket_packed_sequence(layout)
            else:
                payload.pop("time_layout", None)
        payload.pop("rope", None)
        payload["layout_signature"], payload["layout"] = signature, layout
        return layout

    def _control_stream(self, hidden, control_rows, video_indices):
        # The control stream is the packed sequence with the control embeddings on the video rows, re-based on the main input.
        if control_rows.shape[0] != video_indices.numel():
            raise ValueError(f"MiniMax H3 control rows ({control_rows.shape[0]}) must match the packed video rows ({video_indices.numel()})")
        stream = hidden.clone()
        for start, stop in _chunk_rows(0, video_indices.numel()):
            rows = control_rows[start:stop].to(device=hidden.device, dtype=torch.float32)
            stream.index_copy_(0, video_indices[start:stop], self.control_patch_proj(rows).to(hidden.dtype))
        before_proj = self.blocks[self.control_layers[0]].control.before_proj
        for start, stop in _chunk_rows(0, stream.shape[0]):
            stream[start:stop] = before_proj(stream[start:stop]).add_(hidden[start:stop])
        return stream

    @staticmethod
    def _add_control_skip(hidden, stream, after_proj, row_ranges, scale):
        # Skips are applied in row chunks so no full-sequence skip tensor is ever materialized.
        for first, last in row_ranges:
            for start, stop in _chunk_rows(first, last):
                kernels.linear_residual_(after_proj, [stream[start:stop]], hidden[start:stop], scale)

    def _time_embedding(self, timesteps, table=None, endpoints=None):
        if endpoints is not None:
            current = self.time_embedder(timesteps)
            return current.add_(self.endpoint_time_embedder(endpoints).sub_(current), alpha=self.endpoint_gate)
        if not self.use_adaln_curves:
            return self.time_embedder(timesteps)
        table = self.adaln_t_table if table is None else table
        position = timesteps.clamp(0.0, 1.0) * (table.shape[0] - 1)
        lower = position.floor().long().clamp(max=table.shape[0] - 2)
        return torch.lerp(table[lower], table[lower + 1], (position - lower).unsqueeze(1).to(table.dtype))

    def _batched_input(self, video_x, audio_x, context, payload, layout, dtype):
        """Several images sharing one layout, prompt and references: their packed sequences one after the other, (images * rows, hidden)."""
        device, length = video_x.device, layout.sequence_length
        text_embeds = context[0]
        if text_embeds.shape[-1] != self.hidden_size:
            text_embeds = self.preprocess_text_embeds(context)[0]
        cond_video, cond_audio = payload.get("cond_video_rows"), payload.get("cond_audio_rows")
        text_indices, video_indices, audio_indices = (index.to(device) for index in (layout.text_indices, layout.video_indices, layout.audio_indices))
        hidden = torch.empty(video_x.shape[0] * length, self.hidden_size, dtype=dtype, device=device)
        for item in range(video_x.shape[0]):
            rows = hidden[item * length:(item + 1) * length]
            rows.index_copy_(0, text_indices, text_embeds)
            video_rows = patchify_video(video_x[item:item + 1].to(torch.float32), self.patch_size)
            if cond_video is not None:
                video_rows = torch.cat((cond_video.to(device), video_rows))
            _project_into(rows, video_indices, self.video_patch_proj, video_rows, dtype)
            if self.audio_patch_proj is not None:
                audio_rows = pack_audio(audio_x[item:item + 1].to(torch.float32))
                if cond_audio is not None:
                    audio_rows = torch.cat((cond_audio.to(device), audio_rows))
                _project_into(rows, audio_indices, self.audio_patch_proj, audio_rows, dtype)
            del video_rows
        return hidden

    def _prepare_graph_input(self, video_x, audio_x, context, payload, layout, dtype):
        with cuda_graphs.scope():
            stage = self.__dict__.get("_input_preparation")
            if stage is None:
                stage = self.__dict__["_input_preparation"] = InputPreparation(self)
            if not cuda_graphs.is_enabled(self, stage):
                return None
            text_embeds = context[0]
            if text_embeds.shape[-1] != self.hidden_size:
                text_embeds = self.preprocess_text_embeds(context)[0]
            device = video_x.device
            indices = payload.get("graph_input_indices")
            if indices is None or indices[0] is not layout:
                indices = (layout, *(index.to(device) for index in (layout.text_indices, layout.video_indices, layout.audio_indices)))
                payload["graph_input_indices"] = indices
            optional = [payload.get(name) for name in ("target_video_order", "cond_video_rows", "cond_audio_rows")]
            optional = [None if value is None else value.to(device) for value in optional]
            return cuda_graphs.run(stage, video_x, audio_x, text_embeds, *indices[1:], *optional, layout.sequence_length, dtype, owner=self)

    def forward(self, video_x, audio_x, sigma_video, sigma_audio, context, payload, spectrum=None, first_block_cache=None):
        output_lora_steps = payload.get("output_lora_steps")
        if output_lora_steps is not None:
            offload.set_step_no_for_lora(self, output_lora_steps[0])
        device, dtype = video_x.device, self.dtype or next(self.blocks.parameters()).dtype
        video_dtype, audio_dtype = video_x.dtype, audio_x.dtype
        batch, _, latent_t, latent_h, latent_w = video_x.shape
        if batch > 1 and (spectrum is not None or first_block_cache is not None or payload.get("target_video_order") is not None or payload.get("control_rows") is not None
                          or self.endpoint_gate is not None or payload.get("hyperflow_lora") or hasattr(self, "veda_attention") or hasattr(self, "vsa_attention")
                          or hasattr(self.blocks[0].attn, "vdn")):
            raise ValueError("MiniMax H3 generates several images at once with the standard attention, without step skipping, masks, ControlNet or HyperFlow")
        dwd_two_phase = False
        if self.dwd_head is not None:  # what follows the last block: the head's refiner at the last step, else the next step's first block
            from .dwd import DWD_TWO_PHASE
            dwd_two_phase = self.dwd_release in DWD_TWO_PHASE
            weighted = [block for block in self.blocks if not isinstance(block, DroppedBlock)]
            runtime.next_block(weighted[-1], self.dwd_head.refiner.transformer_blocks[0] if "dwd_convert" in payload else weighted[0])
        sigma_video = sigma_video.flatten()
        if sigma_video.numel() not in (1, latent_t):
            raise ValueError(f"MiniMax H3 received {sigma_video.numel()} video sigmas for {latent_t} latent frames")
        audio_t = audio_x.shape[-1]
        text_tags = payload["text_token_tags"].view(-1)
        # Use the same layout for eager and recorded steps. MMGP's graph readiness
        # can change after the first step while dynamic preload measures the model.
        mode = offload.shared_state.get("_attention")
        override = os.environ.get("WGP_H3_BUCKET_128")
        attn = self.blocks[self.kept_blocks[0]].attn
        eligible = (batch == 1 and first_block_cache is None and spectrum is None and payload.get("control_rows") is None
                    and not payload.get("reference_lora") and not dwd_two_phase
                    and mode in ("sdpa", "sage", "sage2", "flash")
                    and not any(hasattr(attn, name) for name in ("vdn", "vsa", "veda", "solar")))
        graph_bucket = None
        if (eligible and override is None and mode in ("sage", "sage2") and device.type == "cuda"
                and hasattr(attn, "q_proj") and not torch.is_grad_enabled()):
            graph_bucket = (device, dtype, mode)
        layout = self._layout(text_tags, latent_t, latent_h, latent_w, audio_t, payload,
                              bucket=eligible and override == "1", graph_bucket=graph_bucket)
        bucket = layout.key_mask is not None
        if bucket:
            # Refine only live rows, including with step-dependent PTD adapters. The graph
            # sees a constant encoder width, even on the first step of a new prompt.
            if context[0].shape[-1] != self.hidden_size:
                context = self.preprocess_text_embeds(context)
            pad = layout.text_indices.numel() - text_tags.numel()
            if pad:
                context = [F.pad(context[0], (0, 0, 0, pad))]
        # Preparation precedes the first loaded attention block, where Auto
        # decides. Avoid reserving a graph pool for the hidden state when the
        # mixed tower already exceeds the room, or needed Extreme last step.
        eager_stages = attention_kit.chunker == "extreme" or payload.get("extreme_layout") is layout
        if not eager_stages and self.projection_peak_width and attention_kit.chunker == "auto":
            peak = layout.sequence_length * (self.hidden_size + self.projection_peak_width) * dtype.itemsize
            eager_stages = attention_kit.chunking_needed(device, peak, ("h3 stages", peak))
        # reference compression: the model's own LoRA on the rows of the pruned references' pictures and videos
        reference_lora = payload.get("reference_lora")
        self.own_lora_rows = None
        if reference_lora is not None and layout.reference_visual_span is not None and offload.own_lora_multiplier(self, reference_lora):
            self.own_lora_rows = (reference_lora, *layout.reference_visual_span, offload.own_lora_multiplier(self, reference_lora))
        target_video_order = payload.get("target_video_order")
        target_video_inverse_order = payload.get("target_video_inverse_order")
        video_shape = (latent_t, latent_h, latent_w, self.latents_dim, self.patch_size)
        video_output = (target_video_inverse_order, video_dtype, video_shape)
        grid_h, grid_w = latent_h // self.patch_size[1], latent_w // self.patch_size[2]
        rows_per_frame = grid_h * grid_w
        target_video_rows, target_audio_rows = latent_t * rows_per_frame, audio_t * 2
        video_stop = layout.sequence_length - layout.text_indices.numel() if bucket else layout.sequence_length
        video_start = video_stop - target_video_rows
        audio_start = video_start - target_audio_rows
        forecasting = spectrum is not None and spectrum.forecasting
        lora_offsets = payload.get("hyperflow_lora")
        hyperflow = not forecasting and (self.endpoint_gate is not None or lora_offsets is not None)
        timestep, endpoints, video_head_row, audio_row, segments = _timestep_plan(
            payload["time_layout"] if bucket else layout, sigma_video, sigma_audio, payload, latent_t, rows_per_frame, audio_t, hyperflow, forecasting)
        if bucket:
            segments = bucket_segments(segments, text_tags.numel(), video_stop, layout.sequence_length)
        offset_rows = lora_offsets[0].rows(timestep, endpoints) if hyperflow and lora_offsets is not None else None
        timestep = timestep.to(device, non_blocking=True)
        if endpoints is not None and lora_offsets is None:
            endpoints = endpoints.to(device, non_blocking=True)
        if forecasting:
            temb = self._time_embedding(timestep)
            hidden = spectrum.predict(device, dtype, self._check_interrupt)
            video, audio = self.final_layer([hidden], temb, (target_audio_rows, target_audio_rows + target_video_rows, video_head_row),
                                            (0, target_audio_rows, audio_row), eager=eager_stages,
                                            video_output=video_output if eager_stages else None)
            del temb
            if not eager_stages:
                video = _prediction_rows([video], target_video_inverse_order, video_dtype)
                video = unpatchify_video_tokens(video, *video_shape)
            audio = _to_dtype([audio], audio_dtype)
            return video, unpack_audio(audio)
        hidden = None
        if batch > 1:
            hidden = self._batched_input(video_x, audio_x, context, payload, layout, dtype)
        elif not eager_stages:
            hidden = self._prepare_graph_input(video_x, audio_x, context, payload, layout, dtype)
        if hidden is None:
            video_x = video_x.to(torch.float32)
            video_rows = patchify_video(video_x, self.patch_size)
            video_x= None
            if target_video_order is not None:
                video_rows = video_rows.index_select(0, target_video_order)
            audio_x = audio_x.to(torch.float32)
            audio_rows = pack_audio(audio_x)
            audio_x = None
            cond_video, cond_audio = payload.get("cond_video_rows"), payload.get("cond_audio_rows")
            if cond_video is not None:
                video_rows = torch.cat((cond_video.to(device), video_rows))
            if cond_audio is not None:
                audio_rows = torch.cat((cond_audio.to(device), audio_rows))
            text_embeds = context[0]
            if text_embeds.shape[-1] != self.hidden_size:
                text_embeds = self.preprocess_text_embeds(context)[0]
            # Extreme prepares inputs eagerly, even when the tower replays a graph. Borrow only a free
            # input of that tower. Its idle scratch can hold the patch projections until the next replay.
            with cuda_graphs.scope(enabled=eager_stages, gated=False):
                hidden = cuda_graphs.free_buffer(self, (layout.sequence_length, self.hidden_size), dtype, device) if eager_stages else None
                if hidden is None:
                    hidden = torch.empty(layout.sequence_length, self.hidden_size, dtype=dtype, device=device)
                    project = _project_into
                else:
                    project = partial(cuda_graphs.pooled, self, _project_into)
                hidden.index_copy_(0, layout.text_indices.to(device), text_embeds)
                del text_embeds
                project(hidden, layout.video_indices.to(device), self.video_patch_proj, video_rows, dtype)
                del video_rows
                if self.audio_patch_proj is not None:
                    project(hidden, layout.audio_indices.to(device), self.audio_patch_proj, audio_rows, dtype)
                del audio_rows
        else:
            video_x = audio_x = None

        if batch > 1:  # the same spans in the rows of every image
            segments = [(start + item * layout.sequence_length, stop + item * layout.sequence_length, row) for item in range(batch) for start, stop, row in segments]
        block_offsets = final_temb = None
        if lora_offsets is not None:  # the pruned curve at t, each block's AdaLN offsets of the rows' (t, r) pairs in extra columns
            temb = self._time_embedding(timestep)
            block_offsets, final_offsets = lora_offsets[0].gather(offset_rows, lora_offsets[1], device)
            final_temb = torch.cat((temb, final_offsets.to(temb.dtype)), dim=1)
            del final_offsets
        else:
            temb = self._time_embedding(timestep, endpoints=endpoints)
        ref2va_temb = self._time_embedding(timestep, self.ref2va_adaln_t_table) if self.hybrid_ref2va_blocks is not None else None
        mode = offload.shared_state.get("_attention")
        rope = payload.get("rope")
        if rope is None:
            positions = layout.position_ids
            if not hasattr(self.blocks[0].attn, "vdn"):
                # Both packers leave the target in grid order until the optional permutation below.
                grid = (video_start, latent_t, grid_h, grid_w) if target_video_rows else None
                rope = kernels.indexed_split_half_rope(positions, self.rope.inv_freq, dtype, device, mode, grid=grid)
            if rope is None:
                frequencies = positions.float().unsqueeze(-1) * self.rope.inv_freq.detach().cpu().view(1, 1, -1)
                rope = _rope_table(torch.cat(frequencies.unbind(dim=1), dim=-1), dtype).to(device)
                del frequencies
            if bucket:
                layout.key_mask = layout.key_mask.to(device)
            if target_video_order is not None:
                rows = (rope[1] if kernels.is_indexed_rope(rope) else rope[0])[video_start:video_stop]
                rows.copy_(rows.index_select(0, target_video_order))
                del rows
            payload["rope"] = rope
            del positions
        self.sol_attention.update(layout.video_indices[layout.num_condition_video_rows], payload["attention_sparsity"], mode,
                                  (latent_t, latent_h // self.patch_size[1], latent_w // self.patch_size[2]), device, self)
        if hasattr(self, "veda_attention"):
            self.veda_attention.begin_forward(layout, (latent_t, latent_h // self.patch_size[1], latent_w // self.patch_size[2]), payload, device, dtype)
        if hasattr(self, "vsa_attention"):
            self.vsa_attention.begin_forward(layout, (latent_t, latent_h // self.patch_size[1], latent_w // self.patch_size[2]), payload, device, dtype)
        if not hasattr(self.blocks[0].attn, "vdn"):
            rope = kernels.prepare_split_half_rope(rope)
        if vdn := getattr(self.blocks[0].attn, "vdn", None):
            for block in self.blocks:
                block.attn.vdn.begin_forward(layout, latent_t, latent_h, latent_w, self.patch_size)

        control_rows = payload.get("control_rows")
        control_list = None
        if control_rows is not None:
            control_scale = float(payload["control_scale"])
            # Keep appended conditions, audio, and anchored target frames free of direct control skips. Restoring anchors
            # between denoising steps cannot undo pose features already shared with adjacent frames inside the transformer.
            # The encoder prefix can also contain supplied image/audio embeddings.
            # Apply prefix skips only to text, while retaining the full sequence in control attention.
            control_row_ranges = [(start, stop) for start, stop, row in segments
                                  if start < text_tags.numel() and row % 3 == MINIMAX_H3_TEXT_TAG]
            rows_per_frame, first_frame = target_video_rows // latent_t, 0
            for frame in payload.get("control_anchor_frames", ()):
                if first_frame < frame:
                    control_row_ranges.append((video_start + first_frame * rows_per_frame, video_start + frame * rows_per_frame))
                first_frame = frame + 1
            if first_frame < latent_t:
                control_row_ranges.append((video_start + first_frame * rows_per_frame, layout.sequence_length))
            control_list = [self._control_stream(hidden, control_rows, layout.video_indices.to(device))]

        def run_block(block_index, h_list, residual_signature_elements=0):
            nonlocal control_list
            block = self.blocks[block_index]
            block_temb = ref2va_temb if ref2va_temb is not None and self.hybrid_ref2va_blocks[0] <= block_index <= self.hybrid_ref2va_blocks[1] else temb
            if block_offsets is not None:
                block_temb = torch.cat((temb, block_offsets[block_index].to(temb.dtype)), dim=1)
            control = block.control if control_list is not None and hasattr(block, "control") else None
            if control is not None:
                control_list = [control(control_list, block_temb, segments, rope)]
                self._check_interrupt()
            if bucket:
                output = block(h_list, block_temb, segments, rope, attention_mask=layout.key_mask)
            elif self.own_lora_rows is not None:  # a LoRA on a range of rows: (adapter, first row, last row + 1, multiplier), among the block's arguments (its CUDA graph's key)
                output = block(h_list, block_temb, segments, rope, residual_signature_elements, lora_rows=self.own_lora_rows)
            else:
                output = block(h_list, block_temb, segments, rope, residual_signature_elements) if residual_signature_elements else block(h_list, block_temb, segments, rope)
            if control is not None:
                self._add_control_skip(output[0] if residual_signature_elements else output, control_list[0], control.after_proj, control_row_ranges, control_scale)
                if block_index == self.control_layers[-1]:
                    control_list = None
            return output

        # Smart Inputs Chunker Auto: the extreme mode where the chunked attention would not fit (its inputs given by ranges of rows)
        attn = self.blocks[self.kept_blocks[0]].attn
        extreme = (attention_kit.plan_extreme(attn, device, hidden.dtype, hidden.shape[0], hidden.shape[-1], attn.heads, attn.heads, attn.head_dim,
                                              (attn.q_proj, attn.k_proj, attn.v_proj), attn.out_proj, projection_peak_width=self.projection_peak_width,
                                              graph_heads=bool(self.projection_peak_width) and (attn.sol_attention is None or attn.sol_attention.blocks is None)
                                              and not any(hasattr(attn, mode) for mode in ("vsa", "veda", "solar")))
                   if batch == 1 and hasattr(attn, "q_proj") and not hasattr(attn, "vdn")
                   else contextlib.nullcontext())
        with extreme, cuda_graphs.scope():
            if first_block_cache is None:
                for block_index in self.kept_blocks:
                    self._check_interrupt()
                    h_list = [hidden]
                    hidden = None
                    hidden = run_block(block_index, h_list)
            else:
                self._check_interrupt()
                hidden, signature = run_block(self.kept_blocks[0], [hidden], first_block_cache.MAX_SIGNATURE_ELEMENTS)
                if first_block_cache.should_compute(signature):
                    head_output = first_block_cache.capture_head_output(hidden[audio_start:])
                    for block_index in self.kept_blocks[1:]:
                        self._check_interrupt()
                        h_list = [hidden]
                        hidden = None
                        hidden = run_block(block_index, h_list)
                    first_block_cache.store_tail_residual(hidden[audio_start:], head_output)
                else:
                    first_block_cache.apply_tail_residual(hidden[audio_start:])
                control_list = None

            # Keep the stage after the tower and the next step's input under
            # the same graph policy. Otherwise their pools compete with the
            # eager attention's scratch space for the rest of the generation.
            eager_stages = attention_kit.extreme_low_vram()
            payload["extreme_layout"] = layout if eager_stages else None

        if spectrum is not None:
            spectrum.observe(hidden[audio_start:], target_audio_rows, self._check_interrupt)
        dwd_convert = payload.pop("dwd_convert", None)  # the last step of a DWD model: its head reads the video rows the final layer is about to consume
        dwd_features = None if dwd_convert is None else self.dwd_head.features(hidden[video_start:video_stop], timestep, video_head_row, dtype)
        h_list = [hidden]
        hidden = None
        final_input, length = temb if final_temb is None else final_temb, layout.sequence_length
        if output_lora_steps is not None:
            offload.set_step_no_for_lora(self, output_lora_steps[1])
        unpack_in_head = batch == 1 and eager_stages
        if batch == 1:
            video, audio = self.final_layer(h_list, final_input, (video_start, video_stop, video_head_row), (audio_start, video_start, audio_row),
                                            eager=eager_stages, video_output=video_output if unpack_in_head else None)
            audios = [audio]
        else:  # one image at a time, each reading its rows in place
            rows = _take(h_list)
            outputs = [self.final_layer([rows[item * length:(item + 1) * length]], final_input, (video_start, length, video_head_row), (audio_start, video_start, audio_row))
                       for item in range(batch)]
            rows = None
            video, audios = torch.cat([output[0] for output in outputs]), [output[1] for output in outputs]
            del outputs
        del temb, ref2va_temb, rope, block_offsets, final_temb, final_input
        if not unpack_in_head:
            video = _prediction_rows([video], target_video_inverse_order, video_dtype)
        audio = torch.cat([unpack_audio(_to_dtype([audio], audio_dtype)) for audio in audios])
        if dwd_features is not None:
            if target_video_inverse_order is not None:
                dwd_features = dwd_features.index_select(0, target_video_inverse_order)
            features_list, dwd_features = [dwd_features], None
            payload["dwd_video"] = self.dwd_head.decode(features_list, (latent_t, latent_h // self.patch_size[1], latent_w // self.patch_size[2]), dwd_convert, self._interrupt)
        if not unpack_in_head:
            video = unpatchify_video_tokens(video, *video_shape)
        return video, audio


__all__ = ["AUDIO_COND_TIMESTEP", "Attention", "DiTBlock", "MLP", "MiniMaxH3Model", "TimeEmbedder",
           "VISUAL_COND_TIMESTEP", "get_linear_split_map", "pack_audio", "patchify_video", "unpack_audio",
           "unpatchify_video"]
