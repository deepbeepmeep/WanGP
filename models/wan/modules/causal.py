# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fixed conditioning and rolling per-layer history for causal Wan editors."""
import torch

from shared import attention_kit
from shared.kernels import ops
from .model import WanAttentionBlock


class CausalBlock(WanAttentionBlock):
    # Editors retain the checkpoint's bare modulation parameter, without Wan's linear wrapper.
    cuda_graph_stage_parameters = tuple("modulation" if path == "modulation.weight" else path
                                        for path in WanAttentionBlock.cuda_graph_stage_parameters)

    def cuda_graph_replay_state(self):
        # Both causal editors pass every layer-specific cache as a block input.
        return ()

    def text_attention(self, query, context, bank, tokens, text_lengths=None):
        """One projected conditioning sequence for the entire edit, including write-only blocks."""
        kv = None
        if context is not None:
            cross = self.cross_attn
            k, v = attention_kit.project_many([context], (cross.k, cross.v))
            kv = [cross.norm_k(k).view(1, tokens, self.num_heads, 128), v.view(1, tokens, self.num_heads, 128)]
        return attention_kit.fixed_attention(query, bank[0][None, :tokens], bank[1][None, :tokens], kv,
                                             valid_lengths=text_lengths, padding_mode="repeated" if text_lengths is not None else None)


def normalize_rows(rows, norm):
    """Wan RMSNorm spans all heads. Keep its FP32 reduction and both
    roundings, applying the inverse RMS and the weight in one pass."""
    if rows.dtype == torch.float32 or not rows.is_contiguous() or rows.numel() > (16 << 20):
        return norm(rows)
    return ops.mean_square_scale_(rows, None, norm.eps, norm.weight)


def normalize_qk(query, key, group, attn, rope):
    for i, (value, norm, heads) in enumerate(((query, attn.norm_q, group.q), (key, attn.norm_k, group.kv))):
        if value is None:
            continue
        rows = value.flatten(2)
        if (i == 0 and group.mean_squares is None and rows.dtype != torch.float32 and rows.is_contiguous()
                and rows.numel() <= (16 << 20)):
            ops.mean_square_scale_(rows, None, norm.eps, norm.weight, interleaved_rope=rope[:, -query.shape[1]:])
            query = None
        elif group.mean_squares is None:
            normalized = normalize_rows(rows, norm)
            if normalized is not rows:
                rows.copy_(normalized)
        else:
            channels = slice(heads.start * 128, heads.stop * 128)
            ops.mean_square_scale_(rows, group.mean_squares[i], norm.eps, norm.weight[channels])
    if query is not None:
        ops.rounded_norm_rope_(query, rope[:, -query.shape[1]:], interleaved=True)
