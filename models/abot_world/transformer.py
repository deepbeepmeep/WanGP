# Adapted from AMAP CV Lab's ABot-World Iris, bb5303e, Apache-2.0, and Alibaba Wan2.2.
# Copyright (c) 2026 DeepBeepMeep. See LICENSE and NOTICE.
import torch
from torch import nn

from mmgp import cuda_graphs
from models.wan.modules.causal import CausalBlock
from models.wan.modules.model import Head, sinusoidal_embedding_1d
from .history import IrisHistory
from shared import attention_kit
from shared.kernels import ops
from shared.streaming_graphs import BlockInputs
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort

WIDTH, HEADS, DEPTH = 3072, 24, 30
REF_ROWS = 5 * 16 * 16
KEYS = ("w", "a", "s", "d", "up", "left", "down", "right")


def rotary_table(times, height, width, device):
    """Wan's 22 temporal, 21 vertical and 21 horizontal complex pairs in real storage."""
    axes = (torch.as_tensor(times, device=device), torch.arange(height, device=device), torch.arange(width, device=device))
    bands = []
    for axis, (positions, pairs) in enumerate(zip(axes, (22, 21, 21))):
        theta = positions[:, None] * 10000 ** (-torch.arange(pairs, device=device, dtype=torch.float64) / pairs)
        shape = [1, 1, 1, pairs, 2]
        shape[axis] = len(positions)
        bands.append(torch.stack((theta.cos(), theta.sin()), -1).float().view(shape).expand(len(times), height, width, pairs, 2))
    return torch.cat(bands, dim=3).reshape(1, -1, 1, 64, 2)


class ControlAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(32 * 16**2, WIDTH, 2, stride=2)
        residual = nn.Module()
        residual.conv1 = nn.Conv2d(WIDTH, WIDTH, 3, padding=1)
        residual.conv2 = nn.Conv2d(WIDTH, WIDTH, 3, padding=1)
        self.residual_blocks = nn.ModuleList([residual])

    def forward(self, keys, height, width, like):
        # All pixels and frames receive the same eight bits. After pixel-unshuffle
        # every 2x2 convolution tile is identical. Borders matter only in the residual.
        bits = like.new_tensor([key in keys for key in KEYS])
        tile = bits.repeat_interleave(4 * 16**2).view(1, -1, 1, 1).expand(-1, -1, 2, 2)
        base = self.conv(tile).expand(-1, -1, height, width)
        residual = self.residual_blocks[0]
        return (base + residual.conv2(residual.conv1(base).relu_())).unsqueeze(2)


class IrisBlock(CausalBlock):
    cuda_graph_cache_inputs = slice(3, None)
    _mm_graph_keys = 16  # up to 14 history lengths, plus contiguous and wrapped clean writes

    def __init__(self):
        super().__init__("t2v_cross_attn", WIDTH, 14336, HEADS, cross_attn_norm=True)

    def cuda_graph_replay_key(self, x, modulation, rope, bank, window, runs, context, fixed, ref_rows, cache_only):
        return (self.dim, self.ffn_dim, self.num_heads, self.eps, cache_only, ref_rows, fixed is not None, runs)

    def forward(self, x, modulation, rope, bank, window, runs, context, fixed, ref_rows, cache_only):
        attention = self.self_attn
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (self.modulation + modulation).unbind(1)
        segments = [(0, x.shape[0], 0)]
        if cache_only:
            # Nothing consumes the final clean residual. Only the raw keys and values survive.
            inputs = [ops.norm_modulate([x], self.norm1, shift, scale, segments)]
            for which, rows in enumerate(attention_kit.project_many(inputs, (attention.k, attention.v)), 1):
                if which == 1:
                    rows = attention.norm_k(rows)
                IrisHistory.store(bank, which, rows.view(1, len(x), HEADS, 128), range(HEADS), window, runs)
                del rows
            return x
        rope = rope[:, :window[0] + x.shape[0]]
        query_rope = rope[:, -x.shape[0]:]

        def norm_rope(query, key, group):
            for i, (value, norm, heads) in enumerate(((query, attention.norm_q, group.q), (key, attention.norm_k, group.kv))):
                if value is None:
                    continue
                flat = value.flatten(2)
                if group.mean_squares is None:
                    normalized = norm(flat)
                    if normalized is not flat:
                        flat.copy_(normalized)
                else:
                    channels = slice(heads.start * 128, heads.stop * 128)
                    ops.mean_square_scale_(flat, group.mean_squares[i], norm.eps, norm.weight[channels])
            if query is not None:
                ops.rounded_norm_rope_(query, query_rope, interleaved=True)
            # prefix() rotates the normalized key together with the archived raw keys.

        attention_kit.qkv_attention(
            [ops.norm_modulate([x], self.norm1, shift, scale, segments)], attention.q, attention.k, attention.v,
            HEADS, 128, norm_rope, norm_spans_heads=True, kv_prefix=IrisHistory.prefix(bank, window, runs, rope),
            out_proj=attention.o, residual=x, gate=gate, segments=segments)
        self.cross_attn.add_by_chunks_(x[None, ref_rows:], self.norm3, context, x.dtype,
                                       fixed_layer=fixed)
        ops.mlp([ops.norm_modulate([x], self.norm2, ff_shift, ff_scale, segments)], self.ffn[0], self.ffn[2],
                "gelu", residual=x, gate=ff_gate)
        return x


class IrisTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv3d(48, WIDTH, (1, 2, 2), stride=(1, 2, 2))
        self.act_control_adapter = ControlAdapter()
        self.time_embedding = nn.Sequential(nn.Linear(256, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, 6 * WIDTH))
        self.text_embedding = nn.Sequential(nn.Linear(4096, WIDTH), nn.GELU(approximate="tanh"), nn.Linear(WIDTH, WIDTH))
        self.blocks = nn.ModuleList(IrisBlock() for _ in range(DEPTH))
        self.video_bank = self.text_bank = None
        self.inputs = BlockInputs("Iris Blocks")
        self.head = Head(WIDTH, 48, (1, 2, 2))

    def release_cache(self):
        if self.video_bank is not None:
            self.video_bank.release()
        if self.text_bank is not None:
            self.text_bank.clear()
        self.video_bank = self.text_bank = None

    def preprocess_loras(self, model_type, state_dict):
        return convert_lora_keys(state_dict, dict(self.named_modules()))

    def forward(self, latent, step, text, keys, refs, mask, history, write):
        x = self.patch_embedding(latent)
        _, _, frames, h, w = x.shape
        with cuda_graphs.scope(enabled=history.dynamic):
            control = cuda_graphs.pooled(self, self.act_control_adapter, keys, h, w, x)
        x = (x + control).flatten(2).transpose(1, 2)[0].contiguous()
        del control
        first = history.frames == 0
        if first:
            # Upstream zeroes missing slots after patch projection, retaining their positions.
            tokens = self.patch_embedding(refs).flatten(2).transpose(1, 2) * mask.view(-1, 1, 1)
            x = torch.cat([tokens.flatten(0, 1), x])
        history.prepare(frames, write)
        if history.rope is None:
            ref_rope = rotary_table(range(-1280, 0, 256), 16, 16, x.device)
            video_rope = rotary_table(range(history.capacity + 3), h, w, x.device)
            layout = [((1, REF_ROWS + video_rope.shape[1], 1, 64, 2), torch.float32)]
            history.rope, = cuda_graphs.state_tensors(self, "Iris Positions", layout, x.device)
            torch.cat((ref_rope, video_rope), dim=1, out=history.rope)
        e = self.time_embedding(sinusoidal_embedding_1d(256, x.new_tensor([step], dtype=torch.float32)).to(x.dtype))
        modulation = self.time_projection(e).reshape(1, 6, WIDTH)
        cache = history.conditioning
        cached = cache is not None and not cache[-1].empty()
        context = None if cached else self.text_embedding(text)
        runs = tuple(end - start for start, end in history.writes)
        # Initial writes have a different size at every step. Once full, the
        # ring supplies the write position on the device, including after wrap.
        steady = history.read_window[0] == history.bank.rows
        graph = history.dynamic and (cache is None or cached) and (not write or steady)
        with cuda_graphs.scope(enabled=graph):
            residual, modulation = self.inputs.prepare(self, x.shape, x.dtype, modulation)
            if residual is not None:
                x = residual.copy_(x)
            for index, block in enumerate(self.blocks):
                fixed = None if cache is None else cache[index]
                if cached:
                    # Only pass the planes, not the layer index or the cache owner.
                    fixed = fixed.borrowed()
                cache_only = write and index == DEPTH - 1 and len(x) < attention_kit.MIN_SPLIT_TOKENS
                x = block(x, modulation, history.rope, history.bank.layer(index), history.read_window, runs,
                          context, fixed, REF_ROWS if first else 0, cache_only)
                history.commit_layer(index)
                check_abort()
        if write:
            history.frames += frames
            return
        shift, scale = (self.head.modulation + e[:, None]).unbind(1)
        out = self.head.head(ops.norm_modulate([x], self.head.norm, shift, scale, [(0, x.shape[0], 0)]))
        return out.view(frames, h, w, 2, 2, 48).permute(5, 0, 1, 3, 2, 4).reshape(1, 48, frames, 2*h, 2*w)
