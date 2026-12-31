# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""WearAct causal attention on the Wan 2.2 TI2V layers.

Reference for the temporal layout and TokenCat conditioning:
https://github.com/TaobaoTmall-AlgorithmProducts/WearAct/tree/ad677e4549c1ab64da1b2f99315313d883143bf7
"""
import torch
from torch import nn
from mmgp import cuda_graphs, offload, runtime

from ..modules.causal import CausalBlock, normalize_qk, normalize_rows
from ..modules.model import (Head, frame_modulation, frame_segments,
                             modulate_frames, modulate_frames_rows)
from ..modules.posemb_layers import get_nd_rotary_pos_embed
from shared import attention_kit, kv_history
from shared.streaming_graphs import BlockInputs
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


class WearActBlock(CausalBlock):
    last_block = False
    cache_planes = (), ()

    # Reference, denoise and clean for six history lengths (0, 2..6),
    # and a paired pass when streaming weights.
    _mm_graph_keys = 1 + 2 * 6 + 1
    cuda_graph_cache_inputs = slice(2, None)

    def cuda_graph_replay_key(self, x, modulation, context, bank, video, rope, text_len, window, write, previous=None, text_lengths=None):
        # The four noisy layers with paired heads each have unique kernels.
        # Their clean writes can still share the ordinary template.
        if type(self) is not WearActBlock or previous is not None or (not write and self.block_no in _PAIRED_HEADS):
            return None
        return (self.dim, self.ffn_dim, self.num_heads, self.eps, text_len, write, context is not None,
                self._cache_only(x.size(1), write), self.cache_planes)

    def _cache_only(self, tokens, write):
        return self.last_block and write and tokens < attention_kit.MIN_SPLIT_TOKENS

    def forward(self, x, modulation, context, bank, video, rope, text_len, window, write, previous=None, text_lengths=None):
        bank = kv_history.History.unpack(bank, self.cache_planes[0])
        video = kv_history.History.unpack(video, self.cache_planes[1])
        if previous is None:
            return self._run(x, modulation, context, bank, video, rope, text_len, window, write, text_lengths)
        # A clean write only attends to its own tokens. Finish this layer of
        # the previous chunk before the new chunk reads it, on the same weights.
        clean, mod, positions, previous_window = previous
        clean = self._run(clean, mod, None, bank, video, positions, text_len, previous_window, True, text_lengths)
        check_abort()
        return self._run(x, modulation, context, bank, video, rope, text_len, window, False, text_lengths), clean

    def _run(self, x, modulation, context, bank, video, rope, text_len, window, write, text_lengths):
        attn = self.self_attn
        shift, scale, gate, ff_shift, ff_scale, ff_gate = frame_modulation(self.modulation, modulation)
        tokens = x.shape[1]
        paired = _PAIRED_HEADS.get(self.block_no) if not write else None
        # A clean pass ends at the final K/V write. Let the kit handle any layout that can split heads.
        cache_only = self._cache_only(tokens, write)

        def normalize(query, key, group):
            normalize_qk(query, key, group, attn, rope)

        @attention_kit.rolling_prefix
        def prefix(which, current, heads, *, pack=None):
            record = kv_history.plane(video, which)
            garment = bank[which - 1][text_len:]
            if not write:
                return kv_history.join(record, current, heads, window, prefix=garment,
                                       rope=rope if which == 1 else None, interleaved=True, pack=pack)
            if context is not None:
                garment[:, heads.start:heads.stop].copy_(current[0])
            else:
                # A clean commit attends only to itself. Store normalized, unrotated
                # keys so each later window can assign its own temporal positions.
                kv_history.store(record, current, heads, window)
            if which == 1 and not cache_only:
                ops.rounded_norm_rope_(current, rope, interleaved=True)
            return current

        inputs = [modulate_frames(x, self.norm1, shift, scale, x.dtype)]
        if cache_only:
            projections = (attn.k, attn.v)
            for which, rows in enumerate(attention_kit.project_many(inputs, projections), 1):
                if which == 1:
                    rows = normalize_rows(rows, attn.norm_k)
                prefix(which, rows.view(1, tokens, self.num_heads, 128), range(self.num_heads))
                del rows
            if context is not None:
                self.text_attention(None, context, bank, text_len, text_lengths)
            return x

        attention_kit.qkv_attention(
            inputs, attn.q, attn.k, attn.v,
            self.num_heads, 128, normalize, norm_spans_heads=True, kv_prefix=prefix, out_proj=attn.o,
            staged_kqv=_PairedValues(paired, tokens) if paired else None,
            residual=x.view(-1, self.dim), gate=gate[0], segments=frame_segments(1, tokens, gate.shape[1]))

        cross = self.cross_attn
        q = normalize_rows(cross.q(self.norm3(x).to(x.dtype)), cross.norm_q).view(1, tokens, self.num_heads, 128)
        q = self.text_attention(q, context, bank, text_len, text_lengths)
        x.add_(cross.o(q.flatten(2)))
        del q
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
        self.inputs = BlockInputs("WearAct Residual")
        self.clean_inputs = BlockInputs("WearAct Clean Residual")

    def preprocess_loras(self, model_type, state_dict):
        modules = dict(self.named_modules())
        aliases = {"model." + name: name for name in modules if name}
        return convert_lora_keys(state_dict, modules, module_aliases=aliases)

    def open_cache(self, height, width, device, dtype, precision="bf16", latents_per_update=2, text_tokens=None):
        if precision not in ("bf16", "int8", "q4"):
            raise ValueError(f"Unknown WearAct KV cache precision '{precision}'")
        if latents_per_update not in (1, 2):
            raise ValueError("WearAct needs one or two latents per update.")
        h, w = height // 32, width // 32
        patches = h * w
        self.text_lengths = None if text_tokens is None else torch.tensor([text_tokens], device=device, dtype=torch.int32)
        dynamic = runtime.dynamic_state(self.blocks)
        layout = (patches, dtype, device, precision, dynamic, latents_per_update)
        if self.layout != layout:
            self.release_cache()
            # Bind one address per ring instead of patching K, V and their
            # scales separately on each replay. Only layout metadata is shared.
            self.conditioning = kv_history.History(self.blocks, "WearAct Reference", self.text_len + patches,
                                                   self.num_heads, dtype, whole=dynamic)
            self.history = kv_history.History(self.blocks, "WearAct Video", 6 * patches, self.num_heads, dtype,
                                              precision, fixed=2 * patches, whole=dynamic)
            for block in self.blocks:
                block.cache_planes = self.conditioning.planes, self.history.planes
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

    def release_cache(self):
        self.inputs.release(self)
        self.clean_inputs.release(self)
        for cache in (self.conditioning, self.history):
            if cache is not None:
                cache.release()
        self.conditioning = self.history = self.layout = None

    def close_cache(self):
        for cache in (self.conditioning, self.history):
            if cache is not None:
                cache.close(self)
        self.inputs.park(self)
        self.clean_inputs.park(self)
        self.text_lengths = None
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

    def _embed(self, latent, source, out=None):
        x = self.patch_embedding(latent if source is None else torch.cat((latent, source), 2))
        x = x.flatten(2).transpose(1, 2)
        return x.contiguous() if out is None else out.copy_(x)

    def _prepare(self, latent, source, modulation, buffers, stable):
        residual = None
        if stable:
            rows = latent.size(2) * (latent.size(3) // 2) * (latent.size(4) // 2)
            shape = (1, rows if source is None else 2 * rows, self.dim)
            residual, modulation = buffers.prepare(self, shape, latent.dtype, modulation)
        if residual is None:
            return cuda_graphs.pooled(self, self._embed, latent, source), modulation
        return self._embed(latent, source, residual), modulation

    def _output(self, x, e, frames, h, w):
        shift, scale = (self.head.modulation + e[:1, None]).unbind(1)
        rows = frames * h * w
        out = self.head.head(ops.norm_modulate([x[0, :rows]], self.head.norm, shift, scale, [(0, rows, 0)]))
        return out.view(frames, h, w, 2, 2, 48).permute(5, 0, 1, 3, 2, 4).reshape(1, 48, frames, 2*h, 2*w)

    def forward(self, latent, chunk, step=0, source=None, text=None, previous=None):
        """step indexes the shifted time table. Zero commits the reference or clean latents."""
        frames, h, w = latent.shape[2], latent.shape[3] // 2, latent.shape[4] // 2
        patches = h * w
        # The first update contributes two stationary latents. Later updates
        # rotate only the remaining four, in groups of one or two.
        committed = (2 + (chunk - 1) * frames) * patches if chunk > 0 else 0
        count = frames * patches
        window = self.history.window(committed) if chunk >= 0 else None
        if previous is not None:
            previous_window = self.history.window(committed - count, stable=False)
            changed = self.history.changed(committed - count, count)
        elif not step and chunk >= 0:
            changed = self.history.changed(committed, count)
        full = chunk >= len(self.windows) - 1
        if step == 0:
            rope = self.rope if frames == 2 else self.rope[:, :patches]
        else:
            rope = self.single if chunk == 0 and frames == 1 else self.windows[min(chunk, len(self.windows) - 1)]
        context = self.text_embedding(text) if text is not None else None
        # Dynamic history permits first-call sharing even on the reference
        # and clean writes. A paired pass needs both windows to be full.
        if previous is None:
            graph = self.history.ring is not None or full or (step != 0 and frames == 2)
        else:
            graph = chunk >= len(self.windows)
        with cuda_graphs.scope(enabled=graph):
            e, modulation = self._step_embedding(step)
            x, modulation = self._prepare(latent, source if step else None, modulation,
                                          self.inputs if step else self.clean_inputs, chunk > 0)
            if previous is not None:
                _, clean_mod = self._step_embedding(0)
                clean_rope = self.rope if frames == 2 else self.rope[:, :patches]
                clean, clean_mod = self._prepare(previous, None, clean_mod, self.clean_inputs, True)
            for index, block in enumerate(self.blocks):
                conditioning = self.conditioning.layer(index)
                video = self.history.layer(index) if chunk > 0 or (chunk == 0 and not step) else ()
                if previous is not None:
                    x, clean = block(x, modulation, None, conditioning, video, rope, self.text_len, window, False,
                                     (clean, clean_mod, clean_rope, previous_window), self.text_lengths)
                    self.history.commit(index, *changed, False)
                else:
                    x = block(x, modulation, context, conditioning, video, rope, self.text_len, window, not step, text_lengths=self.text_lengths)
                if chunk < 0:
                    self.conditioning.commit(index, 0, self.text_len + patches, True)
                elif not step:
                    self.history.commit(index, *changed, chunk == 0)
                check_abort()
            if step:
                return cuda_graphs.pooled(self, self._output, x, e, frames, h, w)
