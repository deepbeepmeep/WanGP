# Copyright (c) 2026-2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Causal Wan 1.3B stages for Loxi-Edit.
Attention layout and history semantics from Soul-AILab (Apache 2.0)
https://github.com/Soul-AILab/Loxi-Edit/tree/94e91ee5edc5d67ac985325dc48250caa17b8c24
"""
import torch
from torch import nn
from torch.nn import functional as F
from mmgp import cuda_graphs, offload, runtime

from shared import attention_kit, kv_history
from shared.streaming_graphs import BlockInputs
from shared.kernels import ops
from shared.utils.lora_mapping import convert_lora_keys
from shared.utils.phase_progress import check_abort
from ..modules.causal import CausalBlock, normalize_qk, normalize_rows
from ..modules.model import Head, frame_modulation, modulate_frames, modulate_frames_rows

TIMES = (1000., 937.5, 833.3333, 625., 0.)
WINDOW = 4


def position_tables(owner, h, w, device, window=WINDOW):
    """Spatial and temporal phases plus the visual ID (target 0, driver 1, image 2).
    Reassign times 1..5 after a slide, keeping the image and first target at time zero.
    """
    def angles(length, pairs):
        inv = 10000 ** (-torch.arange(pairs, device=device, dtype=torch.float64) / pairs)
        return torch.arange(length, device=device, dtype=torch.float64)[:, None] * inv

    t = window + 2
    phases = torch.cat((
        angles(t, 22)[:, None, None].expand(t, h, w, 22),
        angles(h, 21)[None, :, None].expand(t, h, w, 21),
        angles(w, 21)[None, None, :].expand(t, h, w, 21),
    ), dim=-1).view(t, h * w, 64)
    ids = angles(3, 64)
    ref = phases[:1] + ids[2]
    driver = phases + ids[1]
    shapes = [((1, count * h * w, 1, 64, 2), torch.float32) for count in (5, *range(5, 5 + window))]
    tables = cuda_graphs.state_tensors(owner, "Loxi Positions", shapes, device)
    for index, table in enumerate(tables):
        stop = index + 2
        order = torch.cat((ref, phases[:stop], driver[stop - (1 if index else 2):stop]))
        table.copy_(torch.stack((order.cos(), order.sin()), -1).view_as(table))
    return tables


class EditBlock(CausalBlock):
    # Two passes for the initial anchors and for each visible history length.
    _mm_graph_keys = 2 * (WINDOW + 1)

    # Residual, modulation, positions and row order are shared across layers.
    # The rest are the layer's fixed bank and writable video ring.
    cuda_graph_cache_inputs = slice(4, None)

    def cuda_graph_replay_key(self, first, bank, video, patches, planes, following=None, text_lengths=None):
        if type(self) is not EditBlock or following is not None:
            return None
        _, _, context, _, _, step, visible = first
        # All layers run the full initial query. Only later updates can
        # shorten the last layer, and only the initial pass projects text.
        return (self.dim, self.ffn_dim, self.num_heads, self.eps, patches, planes,
                step, visible, context is not None, self.final and bool(visible))

    def forward(self, first, bank, video, patches, planes, following=None, text_lengths=None):
        bank = kv_history.History.unpack(bank, planes[0])
        video = kv_history.History.unpack(video, planes[1])
        x = self._run(bank, video, patches, *first, text_lengths)
        if following is None:
            return x
        check_abort()
        return x, self._run(bank, video, patches, *following, text_lengths)

    def _run(self, bank, video, patches, x, modulation, context, rope, window, step, visible, text_lengths):
        attn, cross = self.self_attn, self.cross_attn
        shift, scale, gate, ff_shift, ff_scale, ff_gate = frame_modulation(self.modulation, modulation)
        residual = x
        # Only the target rows feed the prediction head. In the last block
        # keep all K/V, including the driver, but end the queries after the
        # last complete 128-row tile touched by a target. Cutting that tile
        # changes the quantization scales of the final target rows.
        tokens = x.size(1)
        if self.final and visible:
            layers = (attn.q, attn.o, cross.q, cross.o, self.ffn[0], self.ffn[2])
            tokens = attention_kit.query_prefix_rows(x, patches, layers, 128)
        query_rope = rope[:, -x.size(1):][:, :tokens]
        text = bank[0].size(0) - 4 * patches

        def normalize(q, k, group):
            normalize_qk(q, k, group, attn, query_rope)

        @attention_kit.rolling_prefix
        def prefix(which, current, heads, *, pack=None):
            selected = slice(heads.start, heads.stop)
            record = kv_history.plane(video, which)
            start = text + step * 2 * patches
            anchors = bank[which - 1][start:start + 2 * patches]
            if not visible:
                # The first update attends to [image, target 0, target 1, driver 0, driver 1].
                if step:
                    kv_history.store(record, current[:, 2 * patches:3 * patches], heads, window)
                if which == 1:
                    ops.rounded_norm_rope_(current, rope, interleaved=True)
                # The photo and sink keep time zero through every window.
                anchors[:, selected].copy_(current[0, :2 * patches])
                return current

            # Both steps read the same old targets with step-specific image and sink.
            # Only the second step commits. The driver is transient, never a history row.
            joined = kv_history.join(record, current, heads, window, prefix=anchors,
                                     rope=rope[:, 2 * patches:] if which == 1 else None,
                                     rotate=slice(2 * patches, None), interleaved=True, pack=pack)
            if step:
                kv_history.store(record, current[:, :patches], heads, window)
            return joined

        inputs = [modulate_frames(x, self.norm1, shift, scale, x.dtype)]
        if tokens < x.size(1):
            x = x[:, :tokens]
            attend, sources = attention_kit.cross_qkv_attention, ([inputs[0][:, :tokens]], inputs)
        else:
            attend, sources = attention_kit.qkv_attention, (inputs,)
        attend(*sources, attn.q, attn.k, attn.v, self.num_heads, 128, normalize, norm_spans_heads=True,
               kv_prefix=prefix, out_proj=attn.o, residual=x.view(-1, self.dim), gate=gate[0], segments=[(0, tokens, 0)])
        q = normalize_rows(cross.q(self.norm3(x)), cross.norm_q).view(1, tokens, self.num_heads, 128)
        q = self.text_attention(q, context, bank, text, text_lengths)
        x.add_(cross.o(q.flatten(2)))
        del q
        ops.frame_mlp([modulate_frames_rows(x, self.norm2, ff_shift, ff_scale, x.dtype)],
                      self.ffn[0], self.ffn[2], "gelu", x, ff_gate)
        return residual


class Expert(nn.Module):
    """Two steps of one noise stage with independent anchors and shared target history."""

    def __init__(self, config, stage):
        super().__init__()
        dim, heads, eps = config["dim"], config["num_heads"], config["eps"]
        self.dim, self.heads, self.stage = dim, heads, stage
        self.text_len, self.freq_dim = config["text_len"], config["freq_dim"]
        self.patch_embedding = nn.Conv3d(config["in_dim"], dim, (1, 2, 2), stride=(1, 2, 2))
        self.time_embedding = nn.Sequential(nn.Linear(self.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.text_embedding = nn.Sequential(nn.Linear(4096, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(EditBlock("t2v_cross_attn", dim, config["ffn_dim"], heads, cross_attn_norm=True,
                                               eps=eps, block_no=i) for i in range(config["num_layers"]))
        for block in self.blocks:
            block.final = block is self.blocks[-1]
        self.head = Head(dim, config["out_dim"], (1, 2, 2), eps)
        self.bank = self.history = self.layout = None
        self.inputs = BlockInputs("Loxi Residual")

    def preprocess_loras(self, model_type, state_dict):
        modules = dict(self.named_modules())
        return convert_lora_keys(state_dict, modules, module_aliases={"model." + k: k for k in modules if k})

    def open_cache(self, height, width, context, precision, device, window=WINDOW):
        h, w = height // 16, width // 16
        self.patches = p = h * w
        self.window = window
        layout = (p, device, precision, runtime.dynamic_state(self.blocks), window)
        if self.layout != layout:
            self.release_cache()
            self.bank = kv_history.History(self.blocks, "Loxi Anchors", self.text_len + 4 * p, self.heads, torch.bfloat16, whole=True)
            self.history = kv_history.History(self.blocks, "Loxi History", window * p, self.heads, torch.bfloat16, precision,
                                              fixed=0, whole=True)
            self.layout = layout
        self.bank.open(self, device)
        self.history.open(self, device)
        self.rope = position_tables(self, h, w, device, window)
        self.text_lengths = torch.tensor([context.size(1)], device=device, dtype=torch.int32)
        self.context = F.pad(context, (0, 0, 0, self.text_len - context.size(1)))
        half = self.freq_dim // 2
        times = torch.tensor(TIMES[2*self.stage:2*self.stage+2], device=device, dtype=torch.float32)
        phase = times.double()[:, None] * 10000 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
        self.times = torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16()
        self.timing = None

    def release_cache(self):
        self.inputs.release(self)
        for cache in (self.bank, self.history):
            if cache is not None:
                cache.release()
        self.bank = self.history = self.layout = None

    def close_cache(self):
        for cache in (self.bank, self.history):
            if cache is not None:
                cache.close(self)
        cuda_graphs.park_state(self, "Loxi Positions")
        self.inputs.park(self)
        self.rope = self.times = self.timing = self.context = self.text_lengths = None

    def _timing(self):
        e = self.time_embedding(self.times)
        return e, self.time_projection(e).view(2, 6, self.dim)

    def _embed(self, latent, source, ref, out=None):
        inputs = (latent, source) if ref is None else (ref, latent, source)
        x = self.patch_embedding(torch.cat(inputs, dim=2)).flatten(2).transpose(1, 2)
        return x.contiguous() if out is None else out.copy_(x)

    def _output(self, x, e, latent, first):
        _, channels, frames, h, w = latent.shape
        offset = self.patches if first else 0
        count = self.patches * frames
        shift, scale = (self.head.modulation + e[:, None]).unbind(1)
        out = self.head.head(ops.norm_modulate([x[0, offset:offset + count]], self.head.norm, shift, scale, [(0, count, 0)]))
        return out.view(frames, h//2, w//2, 2, 2, channels).permute(5, 0, 1, 3, 2, 4).reshape_as(latent)

    def forward(self, chunk, step, latent, source, ref=None, following=None):
        # A file may pair A's second pass with B's first. B reads each new target
        # only after A has written this layer, with independent residuals and times.
        visible = min(chunk, self.window)
        p = self.patches
        # The dynamic ring lets MMGP share each pass across layers from
        # the initial five frames, before any history has been committed.
        startup = following is None and self.history.ring is not None
        with cuda_graphs.scope(enabled=visible == self.window or startup):
            if self.timing is None or any(offload.lora_active(layer) for layer in
                                          (self.time_embedding[0], self.time_embedding[2], self.time_projection[1])):
                self.timing = self._timing()
            e, mod = self.timing
            context = self.text_embedding(self.context) if not chunk and not step else None
            modulation = mod[step:step+1]
            residual = None
            if chunk:
                residual, modulation = self.inputs.prepare(self, (1, 2 * p, self.dim), latent.dtype, modulation)
            if residual is not None:
                x = self._embed(latent, source, ref, residual)
            else:
                x = cuda_graphs.pooled(self, self._embed, latent, source, ref)
            planes = self.bank.planes, self.history.planes
            window = self.history.window(chunk * p)
            changed = self.history.changed(chunk * p, p) if step else None
            if following is not None:
                y = cuda_graphs.pooled(self, self._embed, *following, None)
                ahead = min(visible + 1, self.window)
                next_window = self.history.window((chunk + 1) * p, stable=False)
            for i, block in enumerate(self.blocks):
                bank = self.bank.layer(i)
                history = self.history.layer(i) if chunk or step else ()
                args = (x, modulation, context, self.rope[visible], window, step, visible)
                if following is not None:
                    next_args = (y, mod[:1], None, self.rope[ahead], next_window, 0, ahead)
                    x, y = block(args, bank, history, p, planes, next_args, self.text_lengths)
                else:
                    x = block(args, bank, history, p, planes, text_lengths=self.text_lengths)
                if chunk == 0:
                    start = self.text_len + 2 * p if step else 0
                    self.bank.commit(i, start, self.text_len + (step + 1) * 2 * p, not step)
                if step:
                    self.history.commit(i, *changed, chunk == 0)
                check_abort()
            if residual is not None and following is None:
                return self._output(x, e[step:step+1], latent, False)
            result = cuda_graphs.pooled(self, self._output, x, e[step:step+1], latent, not chunk)
            if following is not None:
                return result, cuda_graphs.pooled(self, self._output, y, e[:1], following[0], False)
            return result
