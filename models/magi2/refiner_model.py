# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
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
# MAGI-2 1080p refiner transformer (inference/model/magi2_refiner.py, model/refiner_lowmem.py and pipeline/refiner_data_proxy.py of
# SandAI's MAGI-2 inference code, through the comfyui-magi2-native fork), adapted for WanGP: one GPU, MMGP-managed weights,
# joint-pass CFG, tokens kept in upstream's attention order (video in 8x4x4 blocks, then audio, then text: already sorted by
# modality), per-token work by chunks of rows, the residual updated in place, and the grid-window block attention computed
# exactly by gathering each query block's key box (no flex attention, no range kernels).
import math

import torch
from torch import nn

from mmgp import cuda_graphs, offload

from shared import attention_kit, sparge_core
from shared.attention import pay_attention

from shared.kernels import ops
from .preview_model import (AUDIO, ROWS, TEXT, VIDEO, MagiAbortRequested, ModalityLinear, ModalityRMSNorm, PostAdapter, Sequence, _Rope,
                            fourier_rope, get_coords, make_linear, rms_norm, split_modality_weights)

__all__ = ["Magi2RefinerTransformer", "REFINER_CONFIG", "MagiAbortRequested", "pack_refiner_sequence", "refiner_sequence", "refiner_tokens",
           "split_modality_weights", "window_attention"]

REFINER_CONFIG = {"num_layers": 30, "hidden_size": 4096, "heads": 32, "kv_heads": 8, "head_dim": 128, "mm_layers": (0, 1, 28, 29),
                  "video_channels": 48, "audio_channels": 64, "text_channels": 5120, "block_size": (8, 4, 4), "block_radius": (2, 2, 2)}
RING_STEP = 5  # w-blocks whose query blocks run together: the ring holds the keys of 2 * radius + RING_STEP w-blocks (1080p: 9 of 30, -1 GiB;
# 1 w-block per step made 2.5x more attention calls, +35 % for the 2 layers, 5 none)
ATTENTION_BYTES = 1 << 30  # gathered keys + values of one attention call over a batch of query blocks; the Smart Inputs
# Chunker's On / Extreme take a half / a quarter (2 layers at 1080p, 5090: 1 GiB 4.4 s, 512 MiB -0.7 GiB +27 %, 256 MiB -1.0 GiB +116 %)


# ---------------------------------------------------------------------------------------------------------------------------
# Grid-window block attention (data proxy attn_config mode "window", level "block", block_mode "grid")
# ---------------------------------------------------------------------------------------------------------------------------


def block_order(grid, block, device):
    """Row-major (t, h, w) index of each video token in upstream's block order: blocks of block[0] x block[1] x block[2] cells,
    block-row-major, cells row-major inside a block, edge blocks cut to the grid."""
    padded = [-(-n // b) * b for n, b in zip(grid, block)]
    index = torch.full(padded, -1, dtype=torch.int64, device=device)
    index[:grid[0], :grid[1], :grid[2]] = torch.arange(math.prod(grid), device=device).view(grid)
    index = index.view(padded[0] // block[0], block[0], padded[1] // block[1], block[1], padded[2] // block[2], block[2]).permute(0, 2, 4, 1, 3, 5).flatten()
    return index[index >= 0]


class WindowPlan:
    """Which keys each query sees. A video query block (bt, bh, bw) attends the blocks within block_radius of it on every axis,
    clipped to the grid (BlockGridLocalAttn: no shift at the edges), which is the box of cells [b0 * size, min((b1 + 1) * size, n)) per
    axis, plus every audio / text token; audio / text queries attend every token. Query blocks are grouped by (query box, key box)
    sizes so that one batched dense attention call serves each group with gathered keys and no mask."""

    def __init__(self, grid, block, radius, total_tokens, device):
        self.grid = tuple(int(n) for n in grid)
        self.video_tokens = math.prod(self.grid)
        self.order = block_order(self.grid, block, device)  # sequence position -> row-major cell
        self.position = torch.empty_like(self.order)
        self.position[self.order] = torch.arange(self.video_tokens, device=device)  # row-major cell -> sequence position
        self.tail = torch.arange(self.video_tokens, total_tokens, device=device)
        classes, sizes = [], []
        for n, b, r in zip(self.grid, block, radius):
            per_dim, dim_sizes = {}, [min(b, n - i * b) for i in range(-(-n // b))]
            for i, size in enumerate(dim_sizes):
                first, last = max(i - r, 0) * b, min((i + r + 1) * b, n)
                per_dim.setdefault((size, last - first), []).append((i, first))
            classes.append(list(per_dim.items()))
            sizes.append(torch.tensor(dim_sizes, dtype=torch.int64, device=device))
        counts = [s.numel() for s in sizes]
        volume = (sizes[0][:, None, None] * sizes[1][None, :, None] * sizes[2][None, None, :]).flatten()
        starts = volume.cumsum(0) - volume
        self.counts, self.radii, self.volume, self.starts = counts, tuple(radius), volume, starts  # blocks per axis; cells and first position of each block
        strides = (self.grid[1] * self.grid[2], self.grid[2], 1)

        def group(t_class, h_class, w_class):
            ((qt, kt), tb), ((qh, kh), hb), ((qw, kw), wb) = t_class, h_class, w_class
            ids, origin = zip(*[torch.tensor(axis, dtype=torch.int64, device=device).unbind(1) for axis in (tb, hb, wb)])
            blocks = (ids[0][:, None, None] * counts[1] + ids[1][None, :, None]) * counts[2] + ids[2][None, None, :]
            base = origin[0][:, None, None] * strides[0] + origin[1][None, :, None] * strides[1] + origin[2][None, None, :]
            rel = (torch.arange(kt, device=device)[:, None, None] * strides[0] + torch.arange(kh, device=device)[None, :, None] * strides[1]
                   + torch.arange(kw, device=device)[None, None, :]).flatten()
            return qt * qh * qw, rel, starts[blocks.flatten()], base.flatten()

        self.groups = [group(t, h, w) for t in classes[0] for h in classes[1] for w in classes[2]]
        # The query blocks of RING_STEP w-blocks at a time (slabs[j]: w-blocks j * step .. (j + 1) * step - 1) see the key cells of the
        # w-blocks j * step - radius .. (j + 1) * step - 1 + radius: a ring of ring_width cells along w holds the keys of those alone
        # (ring_of_cell: row-major cell -> ring row), each w-block's keys made once, when it enters, overwriting those of the w-block
        # 2 * radius + step before it.
        W, bw = self.grid[2], block[2]
        self.radius, self.w_block, self.w_blocks, self.step = radius[2], bw, counts[2], RING_STEP
        self.ring_width = min(W, (2 * radius[2] + self.step) * bw)
        cells = torch.arange(self.video_tokens, device=device)
        self.ring_of_cell = cells // W * self.ring_width + cells % W % self.ring_width
        self.ring_rows = self.video_tokens // W * self.ring_width
        self.slabs = []
        for first in range(0, self.w_blocks, self.step):
            w_classes = [(size, [entry for entry in entries if first <= entry[0] < first + self.step]) for size, entries in classes[2]]
            self.slabs.append([group(t, h, w) for t in classes[0] for h in classes[1] for w in w_classes if w[1]])

    def block_cells(self, i):
        """Row-major cells of w-block i."""
        W = self.grid[2]
        rows = torch.arange(self.video_tokens // W, device=self.order.device)[:, None] * W
        return (rows + torch.arange(i * self.w_block, min((i + 1) * self.w_block, W), device=rows.device)).flatten()


LIST_ATTENTION = True  # comparison switch: False keeps the grouped attention (gathered keys) where list attention could run


class ListLayout:
    """The window of a WindowPlan as lists of key tiles for shared.sparge_core's list attention (no key gathered), by columns of blocks
    (a w-block and every (t, h) block of it): the turn of column c enters the keys of column c + radius into a ring of 2 * radius + 1
    column slots (each block padded to 128 rows: two key tiles of 64, their valid counts in lens), the audio / text keys after the ring,
    then runs column c's query tiles (one per block, its cells at the start of its 128 rows) by parts of tiles_per_call tiles, each tile
    listing the key tiles of the blocks within block_radius (clipped to the grid) and the tail's. Every array is in column order, so that
    the turns of columns of one shape (all but an edge column) are one CUDA graph loop whose kernels address the turn by a counter:
    `rows` (sequence row of each cell), `ring` (its ring row), `padded` (its row in its part's tiles), `starts` (first cell of each tile),
    `lists` / `counts` per tile. Built once per grid and token count."""

    def __init__(self, plan, tail_tokens, quantized, device, tiles_per_call):
        nt, nh, nw = plan.counts
        rt, rh, rw = plan.radii
        nb = nt * nh
        self.quantized, self.nb, self.columns, self.radius = quantized, nb, nw, rw
        self.slots = slots = min(nw, 2 * rw + 1)
        self.tail_start = slots * nb * 128
        tail_tiles = -(-tail_tokens // 64)
        self.key_rows = self.tail_start + tail_tiles * 64
        arange = lambda *args: torch.arange(*args, device=device)
        th = arange(nb)  # (t, h) of a block in its column: t * nh + h
        count = plan.volume[th[None, :] * nw + arange(nw)[:, None]]  # [nw, nb] cells of each column's blocks
        cells = count.flatten()
        offset = arange(int(cells.sum())) - (cells.cumsum(0) - cells).repeat_interleave(cells)
        tile = arange(nw * nb).repeat_interleave(cells)  # the global tile (column * nb + t * nh + h) of each cell
        self.rows = plan.starts[(tile % nb) * nw + tile // nb].repeat_interleave(1) + offset
        self.ring = (((tile // nb) % slots) * nb + tile % nb) * 128 + offset
        self.padded = (tile % nb % tiles_per_call) * 128 + offset
        self.parts = [(a, min(a + tiles_per_call, nb)) for a in range(0, nb, tiles_per_call)]
        self.tile_first = [0] + cells.cumsum(0).tolist()  # first cell of each global tile
        self.starts = torch.tensor(self.tile_first, dtype=torch.int32, device=device)
        self.column_cells = count.sum(1).tolist()
        text_tiles = arange(tail_tiles) + self.tail_start // 64
        text_lens = (tail_tokens - 64 * arange(tail_tiles)).clamp(max=64).int()
        offsets = torch.stack(torch.meshgrid(arange(-rt, rt + 1), arange(-rh, rh + 1), arange(-rw, rw + 1), indexing="ij"), -1).view(-1, 3)
        key = torch.stack([th.repeat(nw) // nh, th.repeat(nw) % nh, arange(nw).repeat_interleave(nb)], -1)[:, None, :] + offsets[None]
        valid = ((key >= 0) & (key < torch.tensor([nt, nh, nw], device=device))).all(-1)
        ids = (((key[..., 2] % slots) * nb + key[..., 0] * nh + key[..., 1]) * 2).where(valid, 0)
        ids, valid = torch.stack([ids, ids + 1], -1).flatten(1), valid.repeat_interleave(2, 1)
        ids = ids.gather(1, (~valid).int().argsort(dim=1, stable=True))  # each list's valid tiles first
        self.lists = torch.cat([text_tiles.expand(ids.shape[0], -1), ids], 1).int().contiguous()
        self.counts = (tail_tiles + valid.sum(1)).int()

        def lens(window):  # the key tiles' valid counts while these columns occupy their slots
            out = torch.zeros(self.key_rows // 64, dtype=torch.int32, device=device)
            window = torch.as_tensor(window, device=device)
            filled = count[window].flatten()
            tiles = ((window % slots)[:, None] * nb + th[None, :]).flatten() * 2
            out[tiles], out[tiles + 1] = filled.clamp(max=64).int(), (filled - 64).clamp(min=0).int()
            out[self.tail_start // 64:] = text_lens
            return out
        self.lens = [lens(list(range(max(0, c - rw), min(nw, c + rw + 1)))) for c in range(nw)]
        # the loop's turns: columns c from 0 whose entering column c + radius exists and whose window holds columns of column 0's shape;
        # their lens (every slot holding such a column) serve them all (the tiles they list read the same counts)
        uniform = [bool((count[c] == count[0]).all()) for c in range(nw)]
        self.loop_turns = 0
        while self.loop_turns + rw < nw and all(uniform[max(0, self.loop_turns - rw):self.loop_turns + rw + 1]):
            self.loop_turns += 1
        self.loop_lens = lens([0] * 0 + list(range(slots))) if all(uniform[:slots]) else None
        self.uniform_cells = self.column_cells[0]

    def tensors(self):
        return [self.rows, self.ring, self.padded, self.starts, self.lists, self.counts] + self.lens + ([] if self.loop_lens is None else [self.loop_lens])


def _fold(x, kv_heads):
    """[n, heads, d] -> [n * ratio, kv_heads, d]: the query heads sharing a KV head become rows (q head h reads KV head h // ratio)."""
    n, heads, d = x.shape
    return x.view(n, kv_heads, heads // kv_heads, d).transpose(1, 2).reshape(n * (heads // kv_heads), kv_heads, d)


def _unfold(x, heads):
    rows, kv_heads, d = x.shape
    return x.view(rows * kv_heads // heads, heads // kv_heads, kv_heads, d).transpose(1, 2).reshape(-1, heads, d)


def window_attention(q, k, v, plan, budget=ATTENTION_BYTES):
    """q [n, Hq, d], k / v [n, Hkv, d] bf16 in sequence order. The attention output overwrites q (each query is read once, before
    its own block is written)."""
    heads, kv_heads, d = q.shape[1], k.shape[1], q.shape[2]
    for lq, rel, starts, base in plan.groups:
        lk = rel.numel() + plan.tail.numel()
        rows = torch.arange(lq, device=q.device)
        per = max(1, budget // (lk * kv_heads * d * 2 * k.element_size()))
        for first in range(0, starts.numel(), per):
            s, b = starts[first:first + per], base[first:first + per]
            batch = s.numel()
            q_index = (s[:, None] + rows).flatten()
            keys = torch.cat([plan.position[b[:, None] + rel], plan.tail.expand(batch, -1)], dim=1).flatten()
            qkv = [_fold(q.index_select(0, q_index), kv_heads).view(batch, -1, kv_heads, d)]
            qkv += [k.index_select(0, keys).view(batch, lk, kv_heads, d), v.index_select(0, keys).view(batch, lk, kv_heads, d)]
            out = pay_attention(qkv)
            q.index_copy_(0, q_index, _unfold(out.reshape(-1, kv_heads, d), heads))
            del out, keys, q_index
    if plan.tail.numel():
        video = plan.video_tokens
        out = pay_attention([_fold(q[video:], kv_heads).unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)])
        q[video:] = _unfold(out[0], heads)
    return q


# ---------------------------------------------------------------------------------------------------------------------------
# Tokens of one sequence (one CFG branch): video (block order), audio, text. The refiner has no timestep input.
# ---------------------------------------------------------------------------------------------------------------------------


class RefinerSequence(Sequence):
    def __init__(self, sizes, cos, sin, window):
        super().__init__(sizes, sizes[VIDEO], sizes[AUDIO], None, cos, sin)
        self.window = window
        self.rows = sum(sizes)  # rows of the residual: the largest branch's tokens, so that the CFG branches share the graphs' residual buffer
        self.lists = None  # ListLayout: the attention by lists of key tiles, where shared.sparge_core runs it

    def tensors(self):
        """Every tensor the layers read from the sequence: the rope tables and the window plan (CUDA graph state, cuda_graphs.register_state)."""
        plan = self.window
        groups = [t for group in plan.groups + [g for slab in plan.slabs for g in slab] for t in group[1:]]
        return [self.rope, plan.order, plan.position, plan.tail, plan.ring_of_cell] + groups + (self.lists.tensors() if self.lists is not None else [])


def refiner_sequence(model, grid, audio_tokens, text_tokens, device):
    """The token layout of one sequence (CFG branch): window plan and rope tables, which depend on the grid and the token counts only
    (built once per generation, its tensors read in place by CUDA graphs)."""
    cfg = model.config
    sizes = (math.prod(grid), audio_tokens, text_tokens)
    window = WindowPlan(grid, cfg["block_size"], cfg["block_radius"], sum(sizes), device)
    coords = [get_coords(grid, grid, device=device)[window.order]]  # spatial_rope_interpolation "extra": reference shape = shape
    coords.append(get_coords((audio_tokens, 1, 1), ((audio_tokens - 1) // 8 + 1, 1, 1), device=device))
    coords.append(get_coords((text_tokens, 1, 1), (1, 1, 1), (-text_tokens, 0, 0), device))
    rope = torch.stack(fourier_rope(torch.cat(coords), model.pre_adapter.rope.bands.numel()), -1)  # [N, pairs, 2] cos / sin
    seq = RefinerSequence(sizes, rope[..., 0], rope[..., 1], window)
    seq.rope = rope
    # list attention (Triton): INT8 under the Sage attention modes, BF16 under the others; without Triton the grouped attention, as
    # before (a fallback: CUDA graphs are then off, its hundreds of attention batches per layer make graphs larger than they are worth)
    quantized = "sage" in str(offload.shared_state.get("_attention", ""))
    if (LIST_ATTENTION and sparge_core.list_attention_available(torch.device(device), quantized)
            and ops.gather_rms_norm(rope.new_zeros(1, 16, dtype=torch.bfloat16), 1e-6, 1) is not None):  # its row kernels: Triton, kernel policy
        budget = attention_kit.chunker_budget(torch.device(device), ATTENTION_BYTES, ("magi2_refiner", sum(sizes)))
        # query tiles per attention call within the chunker budget (their rows, norm, q in bf16 / int8, output, gate, projection); VRAM first:
        # larger calls save kernels for +0.3-0.5 GiB
        seq.lists = ListLayout(window, audio_tokens + text_tokens, quantized, device, max(1, budget // (128 * cfg["heads"] * cfg["head_dim"] * 24)))
    return seq


def refiner_tokens(model, seq, video_latent, text, audio_latent=None):
    """One sequence's tokens by modality: video_latent [48, T, H, W] fp32 (the noisy refiner latent) in the sequence's block order,
    text [Nt, 5120], audio_latent [L, 64] or None (the shipping configuration has no audio tokens)."""
    audio = torch.zeros(0, model.config["audio_channels"], device=video_latent.device) if audio_latent is None else audio_latent.float()
    return {VIDEO: video_latent.flatten(1).t()[seq.window.order].float(), AUDIO: audio, TEXT: text}


def pack_refiner_sequence(model, video_latent, text, audio_latent=None):
    """(RefinerSequence, tokens by modality) of one sequence (see refiner_sequence / refiner_tokens)."""
    seq = refiner_sequence(model, tuple(video_latent.shape[1:]), 0 if audio_latent is None else audio_latent.shape[0], text.shape[0], video_latent.device)
    return seq, refiner_tokens(model, seq, video_latent, text, audio_latent)


# ---------------------------------------------------------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------------------------------------------------------


def _norm_rope(x, weight, eps, rope):
    """x [n, heads, d] bf16 (a projection's fresh output), rope [n, pairs, 2] FP32 cos / sin: one Triton pass in place where it runs (FP32,
    rounded once), else the PyTorch path below; the same operations either way."""
    if ops.norm_rope_once_(x.unsqueeze(0), weight + 1, eps, rope[None, :, None]) is not None:
        return x
    return _norm_rope_torch(x, weight, eps, rope[..., 0][:, None], rope[..., 1][:, None])


def _norm_rope_torch(x, weight, eps, cos, sin):
    """Per-head RMSNorm (fp32) then RoPE on the first 2 * half channels (split halves), rounded to bf16 for attention."""
    x = rms_norm(x, weight, eps, torch.float32)
    half = cos.shape[-1]
    a, b = x[..., :half], x[..., half:2 * half]
    return torch.cat([a * cos - b * sin, b * cos + a * sin, x[..., 2 * half:]], dim=-1).to(torch.bfloat16)


def _normed_rows(x, positions, weight, eps):
    """x's rows at positions (an index tensor or a slice) RMS-normalized times weight + 1 (MAGI-2's weights are stored minus one), bf16:
    one Triton pass that gathers them (ops.gather_rms_norm, rms_norm's values), else the gather then rms_norm."""
    whole = isinstance(positions, slice)
    count, index, first = (positions.stop - positions.start, None, positions.start) if whole else (positions.numel(), positions, 0)
    out = ops.gather_rms_norm(x, eps, count, index, first, weight, 1.0)
    if out is not None:
        return out
    return rms_norm(x[positions] if whole else x.index_select(0, positions), weight, eps, torch.bfloat16)


class RefinerAttention(nn.Module):
    """Gated GQA self-attention (32 query heads, 8 KV heads), no sinks."""

    def __init__(self, hidden_size, heads, kv_heads, head_dim, modalities):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.pre_norm = ModalityRMSNorm(hidden_size, modalities)
        self.linear_qkv = make_linear(hidden_size, (heads + 2 * kv_heads) * head_dim, modalities)
        self.linear_g = make_linear(hidden_size, heads, modalities)
        self.linear_proj = make_linear(heads * head_dim, hidden_size, modalities)
        self.q_norm = ModalityRMSNorm(head_dim, modalities)
        self.k_norm = ModalityRMSNorm(head_dim, modalities)

    def forward(self, x, seq, round_residual):
        """Adds the attention output to the residual x in place (rounded to bf16 where upstream's FP32 residual is still bf16). The
        query blocks run by steps of w-blocks (WindowPlan.slabs); the keys and values of the video tokens live in a ring holding the
        w-blocks they see alone (WindowPlan.ring_of_cell), each w-block's keys made once, from rows not updated yet (it enters before
        its own queries run), and the audio / text tokens' keys beside it, made first. Each batch of query blocks gets its
        q and gate from its residual rows, attends its gathered keys, and its projected output goes back into those rows. The audio /
        text queries attend every key: each w-block's keys are added to their running attention as it enters (RunningAttention),
        their rows updated last."""
        n, device, bf16 = sum(seq.sizes), x.device, torch.bfloat16
        heads, kv_heads, d = self.heads, self.kv_heads, self.head_dim
        q_width, kv_width = heads * d, kv_heads * d
        plan, multi = seq.window, self.pre_norm.modalities > 1
        video, video_modality = plan.video_tokens, VIDEO if multi else 0
        pre, qn, kn = (m.weight.view(m.modalities, m.dim) for m in (self.pre_norm, self.q_norm, self.k_norm))
        layer = lambda module, modality: module if isinstance(module, nn.Linear) else module.experts[modality]

        def keys_values(modality, positions):  # positions: an index tensor or a slice of x's rows
            qkv = layer(self.linear_qkv, modality)
            prepared = offload.prepare_linear_input([_normed_rows(x, positions, pre[modality], self.pre_norm.eps)], [qkv])
            keys = _norm_rope(offload.linear_rows(qkv, prepared, q_width, q_width + kv_width).view(-1, kv_heads, d), kn[modality], self.k_norm.eps, seq.rope[positions])
            return keys, offload.linear_rows(qkv, prepared, q_width + kv_width, q_width + 2 * kv_width).view(-1, kv_heads, d)

        def queries(modality, rows_index, fold=True):
            qkv, gate_layer = layer(self.linear_qkv, modality), layer(self.linear_g, modality)
            prepared = offload.prepare_linear_input([_normed_rows(x, rows_index, pre[modality], self.pre_norm.eps)], [qkv, gate_layer])
            gate = offload.linear_rows(gate_layer, prepared, 0, heads)
            q = _norm_rope(offload.linear_rows(qkv, prepared, 0, q_width).view(-1, heads, d), qn[modality], self.q_norm.eps, seq.rope.index_select(0, rows_index))
            return (_fold(q, kv_heads) if fold else q), gate

        def update(modality, rows_index, out, gate, folded=True):
            """The attention output of the rows (gate None: already gated) projected and added to them."""
            out = _unfold(out.reshape(-1, kv_heads, d), heads) if folded else out
            if gate is not None:
                out = (out.float() * torch.sigmoid(gate.float()).unsqueeze(-1)).to(bf16)
            out = layer(self.linear_proj, modality)(out.view(-1, q_width))
            if not (round_residual and x.dtype == torch.float32) and ops.scatter_rows_(x, rows_index, out, add=True) is not None:
                return
            rows = x.index_select(0, rows_index)
            rows = (rows.to(bf16) + out).float() if round_residual and x.dtype == torch.float32 else rows.add_(out)
            x.index_copy_(0, rows_index, rows)

        if seq.lists is not None:
            return self._forward_lists(x, seq, keys_values, queries, update)
        k = torch.empty(plan.ring_rows + n - video, kv_heads, d, dtype=bf16, device=device)
        v = torch.empty_like(k)
        tail = slice(plan.ring_rows, k.shape[0])
        for modality, first, last in seq.chunks(multi):
            if last > video:
                first = max(first, video)
                rows = slice(plan.ring_rows + first - video, plan.ring_rows + last - video)
                k[rows], v[rows] = keys_values(modality, slice(first, last))
        tails = []  # audio / text queries: (modality, rows, running attention over every key, gate)
        for modality, first, last in (seq.spans() if multi else [(0, 0, n)]):
            if last > video:
                rows_index = torch.arange(max(first, video), last, device=device)
                q, gate = queries(modality, rows_index)
                tails.append((modality, rows_index, attention_kit.RunningAttention(q), gate))
                tails[-1][2].add(k[tail], v[tail])
        tail_keys = torch.arange(tail.start, tail.stop, device=device)
        budget = attention_kit.chunker_budget(device, ATTENTION_BYTES, ("magi2_refiner", n))
        entered = 0
        for j, slab in enumerate(plan.slabs):
            while entered < min(plan.w_blocks, (j + 1) * plan.step + plan.radius):
                cells = plan.block_cells(entered)
                positions, ring = plan.position[cells], plan.ring_of_cell[cells]
                keys, values = keys_values(video_modality, positions)
                k.index_copy_(0, ring, keys)
                v.index_copy_(0, ring, values)
                for _, _, running, _ in tails:
                    running.add(keys, values)
                del keys, values, positions, ring, cells
                entered += 1
            for lq, rel, starts, base in slab:
                lk = rel.numel() + tail_keys.numel()
                per = max(1, budget // (lk * kv_heads * d * 2 * 2))
                for first in range(0, starts.numel(), per):
                    s, b = starts[first:first + per], base[first:first + per]
                    blocks = s.numel()
                    rows_index = (s[:, None] + torch.arange(lq, device=device)).flatten()
                    keys = torch.cat([plan.ring_of_cell[b[:, None] + rel], tail_keys.expand(blocks, -1)], dim=1).flatten()
                    q, gate = queries(video_modality, rows_index)
                    out = pay_attention([q.view(blocks, -1, kv_heads, d), k.index_select(0, keys).view(blocks, lk, kv_heads, d), v.index_select(0, keys).view(blocks, lk, kv_heads, d)])
                    del q, keys
                    update(video_modality, rows_index, out, gate)
                    del out, gate
        del k, v
        for modality, rows_index, running, gate in tails:
            update(modality, rows_index, running.result(bf16), gate)
        return x

    def _forward_lists(self, x, seq, keys_values, queries, update):
        """The attention of forward() with list attention (ListLayout), by columns of blocks: before turn 0 the keys of the first `radius`
        columns enter the ring (INT8 against one mean per call, that of the first keys: any vector leaves the softmax unchanged; or BF16)
        with the audio / text keys; turn c enters column c + radius, then each part of column c's query tiles attends its key tiles in one
        call, its output gated in the attention's epilogue, projected and added to its rows. While the blocks are captured, the turns of
        columns of one shape are one CUDA graph loop (cuda_graphs.loop): its kernels find the turn's rows by the loop's counter. The audio /
        text queries as in forward()."""
        n, device, bf16 = sum(seq.sizes), x.device, torch.bfloat16
        heads, kv_heads, d = self.heads, self.kv_heads, self.head_dim
        q_width, kv_width = heads * d, kv_heads * d
        lists, multi = seq.lists, self.pre_norm.modalities > 1
        video, modality, quantized = seq.window.video_tokens, VIDEO if multi else 0, lists.quantized
        pre, qn, kn = (m.weight.view(m.modalities, m.dim)[modality] for m in (self.pre_norm, self.q_norm, self.k_norm))
        qkv, gate_layer = (module if isinstance(module, nn.Linear) else module.experts[modality] for module in (self.linear_qkv, self.linear_g))
        proj = self.linear_proj if isinstance(self.linear_proj, nn.Linear) else self.linear_proj.experts[modality]
        ring = (torch.empty(lists.key_rows, kv_heads, d, dtype=torch.int8 if quantized else bf16, device=device),
                torch.empty(kv_heads, lists.key_rows, dtype=torch.float32, device=device) if quantized else None,
                torch.empty(lists.key_rows, kv_heads, d, dtype=torch.float16 if quantized else bf16, device=device))
        nb, rw, step = lists.nb, lists.radius, lists.uniform_cells

        def rows_of(first, count, counter):  # the normed rows of these cells (column order) and their RoPE rows
            at = dict(counter=counter, first=first, step=step)
            return (ops.gather_rms_norm(x, self.pre_norm.eps, count, lists.rows, weight=pre, offset=1.0, **at),
                    ops.gather_rows(seq.rope, lists.rows, count, **at))

        def enter(column, counter=None, mean=None):  # its keys and values into the ring, and the audio / text queries' running attention
            first = lists.tile_first[column * nb]
            normed, rope = rows_of(first, lists.column_cells[column], counter)
            prepared = offload.prepare_linear_input([normed], [qkv])
            del normed
            keys = _norm_rope(offload.linear_rows(qkv, prepared, q_width, q_width + kv_width).view(-1, kv_heads, d), kn, self.k_norm.eps, rope)
            values = offload.linear_rows(qkv, prepared, q_width + kv_width, q_width + 2 * kv_width).view(-1, kv_heads, d)
            del prepared, rope
            mean = (keys.mean(0, dtype=torch.float32) if quantized else None) if mean is None else mean
            sparge_core.list_keys(keys, values, quantized, mean, ring, lists.ring, first, counter, step)
            for _, _, running, _ in tails:
                running.add(keys, values)
            return mean

        def attend(column, counter=None):  # its query tiles, part by part
            lens = lists.loop_lens if counter is not None else lists.lens[column]
            for a, b in lists.parts:
                first = lists.tile_first[column * nb + a]
                count = lists.tile_first[column * nb + b] - first
                normed, rope = rows_of(first, count, counter)
                prepared = offload.prepare_linear_input([normed], [qkv, gate_layer])
                del normed
                gate = offload.linear_rows(gate_layer, prepared, 0, heads)
                q = _norm_rope(offload.linear_rows(qkv, prepared, 0, q_width).view(-1, heads, d), qn, self.q_norm.eps, rope)
                del prepared, rope
                packed = sparge_core.list_queries(q, quantized, (b - a) * 128, lists.padded, first, counter, step)
                del q
                out = torch.empty(count, heads, d, dtype=bf16, device=device)
                sparge_core.list_attend(out, packed, ring, lists.lists, lists.counts, lens, lists.starts, gate, column * nb + a, counter, nb)
                del packed, gate
                ops.scatter_rows_(x, lists.rows, proj(out.view(-1, q_width)), add=True, counter=counter, first=first, step=step)
                del out

        tail_kv = []  # audio / text keys (bf16), stored once the mean is known
        for tail_modality, first, last in seq.chunks(multi):
            if last > video:
                first = max(first, video)
                tail_kv.append((torch.arange(lists.tail_start + first - video, lists.tail_start + last - video, device=device), *keys_values(tail_modality, slice(first, last))))
        tails = []  # audio / text queries: (modality, rows, running attention over every key, gate)
        for tail_modality, first, last in (seq.spans() if multi else [(0, 0, n)]):
            if last > video:
                rows_index = torch.arange(max(first, video), last, device=device)
                q, gate = queries(tail_modality, rows_index)
                tails.append((tail_modality, rows_index, attention_kit.RunningAttention(q), gate))
                for _, keys, values in tail_kv:
                    tails[-1][2].add(keys, values)
        mean = None
        for column in range(min(rw, lists.columns)):
            mean = enter(column, mean=mean)
        for rows, keys, values in tail_kv:
            sparge_core.list_keys(keys, values, quantized, mean, ring, rows)
        del tail_kv
        turns = lists.loop_turns
        if (turns > 1 and lists.loop_lens is not None and cuda_graphs.recording() and cuda_graphs.loop_available(device)
                and cuda_graphs.loop_allocations()):
            counter = torch.empty(1, dtype=torch.int64, device=device)
            with cuda_graphs.loop(turns, counter):  # turns 0 .. turns - 1, recorded once
                enter(rw, counter, mean)
                attend(0, counter)
            first_column = turns
        else:
            first_column = 0
        for column in range(first_column, lists.columns):
            if column + rw < lists.columns:
                enter(column + rw, mean=mean)
            attend(column)
        del ring
        for tail_modality, rows_index, running, gate in tails:
            update(tail_modality, rows_index, running.result(bf16), gate)
        return x


def linear_rows_module(layer, modality):
    return layer if isinstance(layer, nn.Linear) else layer.experts[modality]


def _fill_at(rows, weight, eps, first, step, count):
    """RowSource.fill_at of the FFN's normed input: the rows [first + counter * step, + count) of a CUDA graph loop's turn, in one pass."""
    return lambda counter: ops.gather_rms_norm(rows, eps, count, None, first, weight, 1.0, counter, step)


class RefinerMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, modalities):
        super().__init__()
        self.pre_norm = ModalityRMSNorm(hidden_size, modalities)
        self.up_gate_proj = make_linear(hidden_size, 2 * intermediate_size, modalities)
        self.down_proj = make_linear(intermediate_size, hidden_size, modalities)

    def forward(self, x, seq):
        """Adds the SwiGLU7 FFN output of each modality's rows to the residual x in place, through shared.kernels.ops.mlp: its normed
        input an mmgp RowSource made by chunks of rows just before fc1 reads them (never whole), the update in fc2's epilogue where the
        INT8 backend fuses it."""
        weights = self.pre_norm.weight.view(self.pre_norm.modalities, self.pre_norm.dim)
        spans = seq.spans() if self.pre_norm.modalities > 1 else [(0, 0, sum(seq.sizes))]
        for modality, first, last in spans:
            residual, weight, eps = x[first:last], weights[modality], self.pre_norm.eps
            source = offload.RowSource(residual.shape, torch.bfloat16, x.device, lambda start, stop, rows=residual, weight=weight: _normed_rows(rows, slice(start, stop), weight, eps),
                                       fill_at=lambda first, step, count, rows=residual, weight=weight: _fill_at(rows, weight, eps, first, step, count))
            ops.mlp([source], linear_rows_module(self.up_gate_proj, modality), linear_rows_module(self.down_proj, modality), "swiglu7", residual=residual)
        return x


class RefinerLayer(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        modalities = 3 if index in cfg["mm_layers"] else 1
        hidden = cfg["hidden_size"]
        self.first = index == 0  # upstream's residual is bf16 until the first MLP adds its fp32 output
        self.attention = RefinerAttention(hidden, cfg["heads"], cfg["kv_heads"], cfg["head_dim"], modalities)
        self.mlp = RefinerMLP(hidden, int(hidden * 4 * 2 / 3) // 4 * 4, modalities)
        self._mm_graph_check_once = True  # both CFG branches read the same kinds of tensors: reads checked at the first capture only

    def forward(self, x, seq):
        self.attention(x, seq, self.first)
        return self.mlp(x, seq)


# ---------------------------------------------------------------------------------------------------------------------------
# Adapters, model
# ---------------------------------------------------------------------------------------------------------------------------


class RefinerPreAdapter(nn.Module):
    def __init__(self, width, head_dim, video_channels, audio_channels, text_channels):
        super().__init__()
        self.video_embedder = nn.Linear(video_channels, width, dtype=torch.float32)
        self.text_embedder = nn.Linear(text_channels, width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(audio_channels, width, dtype=torch.float32)
        self.rope = _Rope(head_dim // 8)

    def forward(self, seq, tokens, dtype=torch.float32, out=None):
        """The residual [N, width] (fp32 as upstream, or the dtype given) holding the bf16-rounded embeddings (upstream casts them to bf16),
        written into out when given (the layers' static buffer under CUDA graphs)."""
        x = torch.empty(seq.rows, self.video_embedder.out_features, dtype=dtype, device=seq.rope.device) if out is None else out
        x[sum(seq.sizes):].zero_()  # rows beyond this branch's tokens (seq.rows): never read
        embedders = {VIDEO: self.video_embedder, AUDIO: self.audio_embedder, TEXT: self.text_embedder}
        for modality, first, last in seq.spans():
            source = tokens[modality]
            for start in range(0, last - first, ROWS):
                rows = embedders[modality](source[start:start + ROWS].to(device=x.device, dtype=torch.float32))
                x[first + start:first + start + rows.shape[0]] = rows.to(torch.bfloat16)
                del rows
        return x


class _Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(RefinerLayer(cfg, i) for i in range(cfg["num_layers"]))


class Magi2RefinerTransformer(nn.Module):
    def __init__(self, cfg=REFINER_CONFIG):
        super().__init__()
        self.config = cfg
        width = cfg["hidden_size"]
        self.pre_adapter = RefinerPreAdapter(width, cfg["head_dim"], cfg["video_channels"], cfg["audio_channels"], cfg["text_channels"])
        self.post_adapter = PostAdapter(width, cfg["video_channels"], cfg["audio_channels"])
        self.post_adapter._lock_dtype = torch.float32  # it receives the fp32 residual: MMGP must not round it to bf16
        self.block = _Block(cfg)
        self._interrupt_check = None
        # BF16 residual (upstream: FP32 after the first MLP): half the VRAM (8.4 -> 4.2 GB per CFG branch at 1080p) for a velocity
        # 0.6 % off over the 30 layers, less than Sage2 vs SDPA (0.9 %) (specs/MAGI2_INTEGRATION_20261127.md)
        self.residual_dtype = torch.bfloat16

    def modality_linears(self):
        return [name for name, module in self.named_modules() if isinstance(module, ModalityLinear)]

    def forward(self, sequences, token_lists):
        """Joint pass: every sequence (CFG branch) goes through each layer before the next one. Returns [(video [T*H*W, 48] fp32 in
        row-major (t, h, w) order, audio [Na, 64])]."""
        # the layers are CUDA graphed when the mode is on (the sequences' tensors registered as graph state); the adapters run eagerly on the
        # graph pool's idle memory (cuda_graphs.pooled), the residual they make moving into the layers' static buffer: no second arena of
        # ordinary chunks beside the pool
        with cuda_graphs.scope(all(seq.lists is not None for seq in sequences)):
            # the residual written straight into the layers' static buffer once it exists (no second copy of it: 4 GB at 1080p), else made
            # on the pool's idle memory
            xs = []
            for seq, tokens in zip(sequences, token_lists):
                buffer = cuda_graphs.free_buffer(self, (seq.rows, self.pre_adapter.video_embedder.out_features), self.residual_dtype, seq.rope.device)
                xs.append(self.pre_adapter(seq, tokens, self.residual_dtype, out=buffer) if buffer is not None
                          else cuda_graphs.pooled(self, self.pre_adapter, seq, tokens, self.residual_dtype))
            token_lists.clear()
            for layer in self.block.layers:
                for i, seq in enumerate(sequences):
                    xs[i] = layer(xs[i], seq)
                if self._interrupt_check is not None and self._interrupt_check():
                    raise MagiAbortRequested()
            outputs = []
            for i, seq in enumerate(sequences):
                video, audio = cuda_graphs.pooled(self, self.post_adapter, xs[i], seq)
                xs[i] = None
                ordered = torch.empty_like(video)
                ordered[seq.window.order] = video
                outputs.append((ordered, audio))
        return outputs
