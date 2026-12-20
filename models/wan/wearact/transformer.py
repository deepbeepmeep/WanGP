# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WearAct causal attention on the Wan 2.2 TI2V layers.

Reference for the temporal layout and TokenCat conditioning:
https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/tree/ad677e4549c1ab64da1b2f99315313d883143bf7
"""
import torch
from torch import nn
from mmgp import cuda_graphs, offload, runtime

from ..modules.model import (Head, WanAttentionBlock, frame_modulation, frame_segments,
                             modulate_frames, modulate_frames_rows)
from ..modules.posemb_layers import get_nd_rotary_pos_embed
from shared import attention_kit
from shared.attention import pay_attention
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort


# These heads of the 5B checkpoint attend almost entirely to the two
# current tokens at the same spatial and temporal position. Their scores
# are large but nearly tied. Rounding the keys can flip a whole 32x32 patch.
_PAIRED_HEADS = {8: (5, 12), 19: (6, 16), 21: (15, 21), 23: (3, 16)}


class _PairedValues:
    """Preserve the relative weight of a matching noisy/source patch before Sage packs Q and K.

    Estimate the pair's conditional softmax with their mean query. Both values
    then carry that blend, so Sage still decides the total weight of the pair
    versus every other location. Only current rows participate, never history.
    """
    live_values_only = True

    def __init__(self, paired, tokens):
        self.paired, self.tokens = paired, tokens
        self.pending = {}

    def __call__(self, which, tensor, heads):
        for head in self.paired:
            if head not in heads:
                continue
            target, source = tensor[:, -self.tokens:, head - heads.start].chunk(2, dim=1)
            if which == 1:
                self.pending[head] = target.float() - source.float()
            elif which == 0:
                delta = self.pending.pop(head)
                gap = ((target.float() + source.float()) * delta).sum(dim=-1, keepdim=True)
                self.pending[head] = torch.sigmoid(gap * (0.5 / tensor.shape[-1] ** 0.5))
            else:
                weight = self.pending.pop(head)
                base = source.float()
                mixed = base + weight * (target.float() - base)
                target.copy_(mixed)
                source.copy_(mixed)


def write_rows(chunk, frames, patches):
    """Range changed by a write. Once full, slide the four most recent
    latents in place. Every subsequent block call then has the same layout."""
    if chunk <= 0:
        return 0, frames * patches
    end = 2 + chunk * frames
    if end > 6:
        return 2 * patches, 6 * patches
    return (end - frames) * patches, end * patches


def append_history(garment, history, current, heads, length, patches):
    """Assemble [garment, anchor, rolling history, noisy, source] in temporal order.
    Unpack only this head group's visible video rows, straight into the attention input.
    """
    if not length:
        return torch.cat((garment, current), 1)
    if len(history) == 1:
        return torch.cat((garment, history[0][None, :length, heads], current), 1)
    data, scales = history
    joined = current.new_empty(1, patches + length + current.shape[1], *current.shape[2:])
    joined[:, :patches].copy_(garment)
    attention_kit.dequantize_prefix_into(joined[:, patches:patches + length], data[None, :length, heads],
                                        scales[None, :length, heads])
    joined[:, patches + length:].copy_(current)
    return joined


def store_video(record, current, heads, write):
    start, end = write
    count = current.shape[1]
    # Non-overlapping copies, oldest first. Move compressed rows and their
    # scales directly so the retained frames are never quantized again.
    for pos in range(start, end - count, count):
        for tensor in record:
            tensor[pos:pos+count, heads].copy_(tensor[pos+count:pos+2*count, heads])
    rows = slice(end - count, end)
    if len(record) == 1:
        record[0][None, rows, heads].copy_(current)
    else:
        data, scales = record
        quantize = attention_kit.quantize_q4_into if data.dtype == torch.uint8 else attention_kit.quantize_q8_into
        quantize(current, data[None, rows, heads], scales[None, rows, heads])


class History:
    """One bounded pair of K/V records per layer. MMGP streams them with their blocks."""
    def __init__(self, blocks, name, rows, heads, dtype, precision="bf16"):
        self.name, self.rows = name, rows
        if precision == "bf16":
            self.shapes = [((rows, heads, 128), dtype)] * 2
        else:
            width, storage = (64, torch.uint8) if precision == "q4" else (128, torch.int8)
            self.shapes = [((rows, heads, width), storage), ((rows, heads, 128 // attention_kit.GROUP), torch.float16)] * 2
        self.handles = []
        self.ring = runtime.state_ring(blocks, name, resident="dynamic") if runtime.dynamic_state(blocks) else None

    def open(self, owner, device):
        depth, size = len(owner.blocks), len(self.shapes)
        self.written = 0
        if self.ring is None:
            data = cuda_graphs.state_tensors(owner, self.name, self.shapes * depth, device)
            self.handles = [data[i:i+size] for i in range(0, len(data), size)]
        else:
            self.handles = [None] * depth

    def layer(self, index):
        if self.handles[index] is None:
            self.handles[index] = self.ring.reserve(index, self.shapes)
        return self.handles[index]

    def commit(self, index, start, end, initial):
        if self.ring is None:
            return
        self.written = max(self.written, end)
        skip = slice(self.written, self.rows) if self.written < self.rows else None
        if initial:
            self.ring.store(index, self.handles[index], current=True, rows=slice(0, end), skip=skip)
        else:
            self.ring.update(index, slice(start, end), skip=skip)

    def close(self, owner):
        if not self.handles:
            return
        self.handles = []
        if self.ring is not None:
            self.ring.park()
        else:
            cuda_graphs.park_state(owner, self.name)


def normalize_rows(rows, norm):
    """Wan RMSNorm spans all heads. Keep its FP32 reduction and both
    roundings, applying the inverse RMS and the weight in one pass."""
    if rows.dtype == torch.float32 or not rows.is_contiguous() or rows.numel() > (16 << 20):
        return norm(rows)
    return ops.mean_square_scale_(rows, None, norm.eps, norm.weight)


class WearActBlock(WanAttentionBlock):
    last_block = False

    def _store_text(self, context, bank, text_len):
        cross = self.cross_attn
        bank[0][:text_len].copy_(cross.norm_k(cross.k(context)).view(text_len, self.num_heads, 128))
        bank[1][:text_len].copy_(cross.v(context).view(text_len, self.num_heads, 128))

    def forward(self, x, modulation, context, bank, video, rope, text_len, patches, write, previous=None):
        if previous is None:
            return self._run(x, modulation, context, bank, video, rope, text_len, patches, write)
        # A clean write only attends to its own tokens. Finish this layer of
        # the previous chunk before the new chunk reads it, on the same weights.
        clean, mod, positions, slot = previous
        clean = self._run(clean, mod, None, bank, video, positions, text_len, patches, slot)
        check_abort()
        return self._run(x, modulation, context, bank, video, rope, text_len, patches, None), clean

    def _run(self, x, modulation, context, bank, video, rope, text_len, patches, write):
        attn = self.self_attn
        shift, scale, gate, ff_shift, ff_scale, ff_gate = frame_modulation(self.modulation, modulation)
        tokens = x.shape[1]
        paired = _PAIRED_HEADS.get(self.block_no) if write is None else None
        # A clean pass ends at the final K/V write. Let the kit handle any layout that can split heads.
        cache_only = self.last_block and write is not None and tokens < attention_kit.MIN_SPLIT_TOKENS

        def normalize(query, key, group):
            for i, (value, norm, heads) in enumerate(((query, attn.norm_q, group.q), (key, attn.norm_k, group.kv))):
                if value is None:
                    continue
                rows = value.flatten(2)
                if group.mean_squares is None:
                    normalized = normalize_rows(rows, norm)
                    if normalized is not rows:
                        rows.copy_(normalized)
                else:
                    channels = slice(heads.start * 128, heads.stop * 128)
                    ops.mean_square_scale_(rows, group.mean_squares[i], norm.eps, norm.weight[channels])
            if query is not None:
                ops.rounded_norm_rope_(query, rope[:, -tokens:], interleaved=True)

        @attention_kit.rolling_prefix
        def prefix(which, current, heads, *, pack=None):
            selected = slice(heads.start, heads.stop)
            record = video[:len(video)//2] if which == 1 else video[len(video)//2:]
            garment = bank[which - 1][None, text_len:, selected]
            if write is None:
                length = rope.shape[1] - tokens - patches
                if length:  # The first window has a garment but no video bank yet.
                    joined = attention_kit.join_history(current, heads, (record[0], record[1] if len(record) > 1 else None),
                                                         [slice(0, length)], extra=(bank[which - 1][text_len:], None),
                                                         rope=rope if which == 1 else None, interleaved=True, pack=pack)
                    if joined is not None:
                        return joined
                current = append_history(garment, record, current, selected, length, patches)
            elif context is not None:
                garment.copy_(current)
            else:
                # A clean commit attends only to itself. Store normalized, unrotated
                # keys so each later window can assign its own temporal positions.
                store_video(record, current, selected, write)
            if which == 1 and not cache_only:
                ops.rounded_norm_rope_(current, rope, interleaved=True)
            return current

        inputs = [modulate_frames(x, self.norm1, shift, scale, x.dtype)]
        if cache_only:
            projections = (attn.k, attn.v)
            prepared = offload.prepare_linear_input(inputs, projections) if offload.linear_rows_supported(projections, inputs[0]) else None
            for which, layer in enumerate(projections, 1):
                rows = layer(inputs[0]) if prepared is None else offload.linear_rows(layer, prepared, 0, self.dim)
                if which == 1:
                    rows = normalize_rows(rows, attn.norm_k)
                prefix(which, rows.view(1, tokens, self.num_heads, 128), range(self.num_heads))
                del rows
            if context is not None:
                self._store_text(context, bank, text_len)
            return x

        attention_kit.qkv_attention(
            inputs, attn.q, attn.k, attn.v,
            self.num_heads, 128, normalize, norm_spans_heads=True, kv_prefix=prefix, out_proj=attn.o,
            staged_kqv=_PairedValues(paired, tokens) if paired else None,
            residual=x.view(-1, self.dim), gate=gate[0], segments=frame_segments(1, tokens, gate.shape[1]))

        cross = self.cross_attn
        if context is not None:
            self._store_text(context, bank, text_len)
        qkv = [normalize_rows(cross.q(self.norm3(x).to(x.dtype)), cross.norm_q).view(1, tokens, self.num_heads, 128),
               bank[0][None, :text_len], bank[1][None, :text_len]]
        x.add_(cross.o(pay_attention(qkv, recycle_q=True).flatten(2)))
        # Noisy and source rows share the FFN weights but have separate residual gates.
        ops.frame_mlp([modulate_frames_rows(x, self.norm2, ff_shift, ff_scale, x.dtype)],
                      self.ffn[0], self.ffn[2], "gelu", x, ff_gate)
        return x


class WearActTransformer(nn.Module):
    def __init__(self, dim, ffn_dim, freq_dim, num_heads, num_layers, text_len, eps):
        super().__init__()
        self.dim, self.text_len, self.num_heads, self.freq_dim = dim, text_len, num_heads, freq_dim
        self.patch_embedding = nn.Conv3d(48, dim, (1, 2, 2), stride=(1, 2, 2))
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.text_embedding = nn.Sequential(nn.Linear(4096, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(WearActBlock("t2v_cross_attn", dim, ffn_dim, num_heads, cross_attn_norm=True,
                                                 eps=eps, block_no=index) for index in range(num_layers))
        self.blocks[-1].last_block = True
        self.head = Head(dim, 48, (1, 2, 2), eps)
        self.conditioning = self.history = self.layout = None

    def preprocess_loras(self, model_type, state_dict):
        modules = dict(self.named_modules())
        aliases = {"model." + name: name for name in modules if name}
        return convert_lora_keys(state_dict, modules, module_aliases=aliases)

    def open_cache(self, height, width, device, dtype, precision="bf16", latents_per_update=2):
        if precision not in ("bf16", "int8", "q4"):
            raise ValueError(f"Unknown WearAct KV cache precision '{precision}'")
        if latents_per_update not in (1, 2):
            raise ValueError("WearAct needs one or two latents per update.")
        h, w = height // 32, width // 32
        patches = h * w
        layout = (patches, dtype, device, precision, runtime.dynamic_state(self.blocks))
        if self.layout != layout:
            for cache in (self.conditioning, self.history):
                if cache is not None and cache.ring is not None:
                    cache.ring.release()
            self.conditioning = History(self.blocks, "WearAct Reference", self.text_len + patches, self.num_heads, dtype)
            self.history = History(self.blocks, "WearAct Video", 6 * patches, self.num_heads, dtype, precision)
            self.layout = layout
        self.conditioning.open(self, device)
        self.history.open(self, device)
        cos, sin = get_nd_rotary_pos_embed((-1, 0, 0), (8, h, w), device=device)
        rope = torch.stack((cos[:, ::2], sin[:, ::2]), -1).float().view(1, -1, 1, 64, 2)
        # The blocks read fixed tables in place, including across edits of the same size.
        # (visible prefix including garment, new latents). The five-frame
        # anchor always produces two latents, even for four-frame updates.
        windows = [(1, 2)] + [(n, latents_per_update) for n in range(3, 8, latents_per_update)]
        lengths = [2] + [n + 2 * count for n, count in windows]
        shapes = [((1, n * patches, 1, 64, 2), torch.float32) for n in lengths]
        self.rope, *self.windows = cuda_graphs.state_tensors(self, "WearAct Positions", shapes, device)
        self.rope.copy_(rope[:, :2*patches])
        for table, (n, count) in zip(self.windows, windows):
            # Source and target have identical positions.
            end = (n + count) * patches
            table[:, :end].copy_(rope[:, :end])
            table[:, end:].copy_(rope[:, n*patches:end])
        self.single = torch.cat((self.rope, self.rope[:, patches:]), 1)
        half = self.freq_dim // 2
        times = torch.tensor([0, 1000, 937, 833, 625], device=device, dtype=torch.float64)
        phase = times[:, None] * 10000 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
        self.times = torch.cat((phase.cos(), phase.sin()), dim=1).to(dtype)
        self.step_embeddings = None

    def close_cache(self):
        for cache in (self.conditioning, self.history):
            if cache is not None:
                cache.close(self)
        cuda_graphs.park_state(self, "WearAct Positions")
        self.rope = self.windows = self.single = self.times = self.step_embeddings = None

    def _timing(self, steps):
        # Visit each streamed layer once, keeping the one- and two-row projection shapes.
        clean = self.times[:1]
        rows = [clean if i == 0 else torch.cat((self.times[i:i+1], clean)) for i in steps]
        for layer in self.time_embedding:
            rows = [layer(x) for x in rows]
        return [(e.detach(), self.time_projection(e).reshape(len(e), 6, -1).detach()) for e in rows]

    def _step_embedding(self, step):
        # The same five times recur throughout an edit. Active adapters may change between calls.
        if any(offload.lora_active(layer) for layer in (self.time_embedding[0], self.time_embedding[2], self.time_projection[1])):
            return cuda_graphs.pooled(self, self._timing, (step,))[0]
        if self.step_embeddings is None:
            self.step_embeddings = cuda_graphs.pooled(self, self._timing, range(len(self.times)))
        return self.step_embeddings[step]

    def _embed(self, latent, source):
        x = self.patch_embedding(latent if source is None else torch.cat((latent, source), 2))
        return x.flatten(2).transpose(1, 2).contiguous()

    def _output(self, x, e, frames, h, w):
        shift, scale = (self.head.modulation + e[:1, None]).unbind(1)
        rows = frames * h * w
        out = self.head.head(ops.norm_modulate([x[0, :rows]], self.head.norm, shift, scale, [(0, rows, 0)]))
        return out.view(frames, h, w, 2, 2, 48).permute(5, 0, 1, 3, 2, 4).reshape(1, 48, frames, 2*h, 2*w)

    def forward(self, latent, chunk, step=0, source=None, text=None, previous=None):
        """step indexes the shifted time table. Zero commits the reference or clean latents."""
        frames, h, w = latent.shape[2], latent.shape[3] // 2, latent.shape[4] // 2
        patches = h * w
        write = write_rows(chunk, frames, patches) if step == 0 else None
        full = chunk >= len(self.windows) - 1
        if step == 0:
            rope = self.rope if frames == 2 else self.rope[:, :patches]
        else:
            rope = self.single if chunk == 0 and frames == 1 else self.windows[min(chunk, len(self.windows) - 1)]
        context = self.text_embedding(text) if text is not None else None
        # Share the first four denoising steps. Skip one-off cache writes.
        graph = (step != 0 and frames == 2 or full) if previous is None else chunk >= len(self.windows)
        with cuda_graphs.scope(enabled=graph):
            e, modulation = self._step_embedding(step)
            x = cuda_graphs.pooled(self, self._embed, latent, source if step else None)
            if previous is not None:
                clean = cuda_graphs.pooled(self, self._embed, previous, None)
                _, clean_mod = self._step_embedding(0)
                clean_rope = self.rope if frames == 2 else self.rope[:, :patches]
                previous_write = write_rows(chunk - 1, frames, patches)
            for index, block in enumerate(self.blocks):
                conditioning = self.conditioning.layer(index)
                video = self.history.layer(index) if chunk > 0 or (chunk == 0 and not step) else ()
                if previous is not None:
                    x, clean = block(x, modulation, None, conditioning, video, rope, self.text_len, patches, None,
                                     (clean, clean_mod, clean_rope, previous_write))
                    self.history.commit(index, *previous_write, False)
                else:
                    x = block(x, modulation, context, conditioning, video, rope, self.text_len, patches, write)
                if chunk < 0:
                    self.conditioning.commit(index, 0, self.text_len + patches, True)
                elif write is not None:
                    self.history.commit(index, *write, chunk == 0)
                check_abort()
            if step:
                return cuda_graphs.pooled(self, self._output, x, e, frames, h, w)
