# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Avatar Mini backbone: a causal DiT that animates a portrait from a driving audio, three latent frames (0.5 s) at a time. Each block
runs three streams: the caption (encoded once per caption), the chunk's audio tokens (attending to the audio of the cached chunks and to the
caption) and the video frames being denoised, which attend to the reference images, the cached frames (a sink of the first 4 frames, then a
rolling window of 15), themselves, the chunk's audio and the caption. Keys are cached normalized and unrotated and rotated at each chunk at
their positions in the cache (as released). Single GPU, attention through pay_attention; the AdaLN modulations of the distilled schedule are
stored precomputed in the WanGP checkpoint; q / k channels in the WanGP RoPE order (rotary.ROPE_ORDER)."""
import math
from typing import NamedTuple

import torch
from torch import nn

from mmgp import cuda_graphs, runtime
from shared import attention_kit
from shared.kernels import ops

from .editing_backbone import CaptionEmbedding, GatedMLP, ModulationTable, RMSNorm, attend, modulate, modulated, table_rows
from .rotary import RotaryPhases, apply_rotary, split_half_table, temporal_rotary, video_rotary

TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)  # the distilled Euler schedule (t = 1 noise); x_modulation rows follow it
HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3  # audio tokens of the head frame and of each chunk, latent frames of a chunk
SINK_FRAMES, CACHE_FRAMES = 4, 19
SINK_CHUNKS = 1 + (SINK_FRAMES - 1) // BODY_FRAMES  # the head and the first chunk stay in the cache
WINDOW_CHUNKS = (CACHE_FRAMES - SINK_FRAMES) // BODY_FRAMES  # then the last 5 chunks
AUDIO_CACHE = HEAD_AUDIO + BODY_AUDIO * (SINK_CHUNKS - 1 + WINDOW_CHUNKS)  # audio tokens of the cached chunks
# The caption padded to a multiple of CAPTION_BUCKET tokens and attended in a pass of its own with a key mask, merged with the rest of the
# attention by their log-sum-exp (attention_kit.masked_suffix_attention): the blocks' CUDA graphs then serve every caption up to that size
# (a live direction no longer captures them again). False: the caption attended unpadded with the rest, a graph per caption length.
PADDED_CAPTION = True
CAPTION_BUCKET = 256


def video_table(grids, start, head_dim, device, mode="exp2", pinned=False):
    """The split-half table (WanGP channel order) of video grids [(frames, height, width), ...]."""
    return split_half_table(video_rotary(grids, start, head_dim, device, mode=mode, pinned=pinned))


def audio_table(start, length, head_dim, interpolation, device, mode="exp2", positions=None):
    """The split-half table of audio tokens start .. start + length (or at positions, a list): the released rotation of the first head_dim / 4
    channels (positions divided by interpolation), which the WanGP channel order places in pairs (j, j + 64) for j < head_dim / 8; the other
    pairs unrotated."""
    if positions is None:
        phases = temporal_rotary(start, length, head_dim // 4, device, mode=mode, interpolation=interpolation)
    else:  # as temporal_rotary, at given positions
        position = torch.tensor(positions, device=device, dtype=torch.float32) * (1.0 / interpolation)
        from .rotary import _frequencies
        angles = position[:, None] * _frequencies((head_dim // 4,), mode, device)[0][None]
        phases = RotaryPhases(angles.cos(), angles.sin(), (head_dim // 4,))
        length = len(positions)
    cos = torch.ones((length, head_dim // 2), device=device, dtype=torch.float32)
    sin = torch.zeros_like(cos)
    cos[:, :head_dim // 8], sin[:, :head_dim // 8] = phases.cos, phases.sin
    return torch.stack((cos, sin), dim=-1)[None, :, None].contiguous()


def rotate(x, table):
    """x (tokens, heads, head_dim) rotated by a split-half table, FP32 rounded once to x's dtype (the released apply_rotary)."""
    return apply_rotary(x, RotaryPhases(table[0, :, 0, :, 0], table[0, :, 0, :, 1], (x.shape[-1],)))


class KV(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor


def state_tensors(owner, name, build, device):
    """build(empty) makes a state with empty(shape, dtype) for each of its tensors, always in the same order: its tensors are those of
    cuda_graphs.state_tensors (registered as graph state, the same tensors from one generation to the next for the same shapes, so that the
    CUDA graphs reading them replay; their VRAM given back between generations by cuda_graphs.park_state). Contents undefined."""
    shapes = []
    build(lambda shape, dtype: shapes.append((tuple(shape), dtype)) or torch.empty(shape, dtype=dtype, device="meta"))
    tensors = iter(cuda_graphs.state_tensors(owner, name, shapes, device))
    return build(lambda shape, dtype: next(tensors))


class StepSet:
    """A chunk's buffers (Shared.sets): the RoPE tables of the chunk and of the cache, filled once per chunk, the rows its pass writes in the
    caches and its modulation rows, set for each step (prepare_step), with the video cache rows it keeps (write). Contents undefined until
    then. Its tensors are views of one buffer (flat): a set is copied whole into another (Shared.select)."""
    def __init__(self, frame_rows, shape, empty):
        table = lambda rows: ((1, rows, 1, shape[1] // 2, 2), torch.float32)
        # the video modulation rows of the step (step_rows: scale, gate, mlp scale, mlp gate); every view's bytes are a multiple of 8
        layout = {"video_table": table(BODY_FRAMES * frame_rows), "history_table": table(CACHE_FRAMES * frame_rows), "audio_table": table(BODY_AUDIO),
                  "audio_history_table": table(AUDIO_CACHE), "video_write": ((BODY_FRAMES * frame_rows,), torch.long),
                  "audio_write": ((BODY_AUDIO,), torch.long), "step_rows": ((4,), torch.long)}
        sizes = [math.prod(view_shape) * dtype.itemsize for view_shape, dtype in layout.values()]
        self.flat, offset = empty((sum(sizes),), torch.uint8), 0
        for (name, (view_shape, dtype)), size in zip(layout.items(), sizes):
            setattr(self, name, self.flat[offset:offset + size].view(dtype).view(view_shape))
            offset += size
        self.write = None

    def tensors(self):
        return [self.flat]


class Shared:
    """The buffers the blocks share for a video, registered as the state of their CUDA graphs: the video and audio attention buffers, the
    audio stream's tokens, two StepSets (chunks of even and odd index: a joint pass runs two chunks, block by block, each with its own) and
    the one the blocks read (active: the step's set copied into it before each block call, select(), so that both parities replay the same
    graphs: half the graphs to capture) and with an INT8 cache, q8: the chunk's raw keys and values quantized before they go to their rows."""
    def __init__(self, frame_rows, scratch_rows, audio_rows, hidden, shape, empty, q8=False, caption_rows=0):
        self.scratch = tuple(empty((scratch_rows, *shape), torch.bfloat16) for _ in range(2))
        self.caption_valid = empty((caption_rows,), torch.bool)  # PADDED_CAPTION: the caption's rows (the others are padding)
        self.audio_scratch = tuple(empty((audio_rows, *shape), torch.bfloat16) for _ in range(2))
        self.audio_x = empty((BODY_AUDIO, hidden), torch.bfloat16)  # the audio stream's tokens
        self.sets = (StepSet(frame_rows, shape, empty), StepSet(frame_rows, shape, empty))
        self.active = StepSet(frame_rows, shape, empty)
        rows = BODY_FRAMES * frame_rows
        self.q8 = [] if not q8 else [empty((rows, *shape), torch.int8), empty((rows, shape[0], shape[1] // attention_kit.GROUP), torch.float16)]

    def tensors(self):
        return [*self.scratch, *self.audio_scratch, self.audio_x, *self.sets[0].tensors(), *self.sets[1].tensors(), *self.active.tensors(), *self.q8, self.caption_valid]

    def select(self, parity):
        """The blocks read the StepSet of the chunk of this parity (a copy of a few MB)."""
        self.active.flat.copy_(self.sets[parity].flat)


class VideoCache:
    """The cached frames' raw keys and values of every block ((CACHE_FRAMES + BODY_FRAMES) * frame_rows rows each, the last BODY_FRAMES frames
    spare: where the passes that keep nothing write), 16-bit or q8 (INT8 per token, head and 32 channels, FP16 scales: half the memory).
    With MMGP's VRAM allocator they live in a state ring (mmgp.runtime.state_ring, resident="dynamic"): in VRAM as far as the model's VRAM
    allows, planned with its weights by its dynamic preload, in RAM beyond and fetched with the blocks' weights; otherwise on the GPU. A pass
    reads rows [0, history) and the pass that keeps the chunk writes its rows (write); the blocks receive their tensors as an argument (the
    list the ring rebinds: CUDA graphs adopt them), and commit() records the rows written once the block has run (outside its graph)."""
    def __init__(self, blocks, frame_rows, shape, device, q8=False):
        self.rows, self.cache_rows = (CACHE_FRAMES + BODY_FRAMES) * frame_rows, CACHE_FRAMES * frame_rows
        self.q8, self.frame_rows, self.blocks = q8, frame_rows, len(blocks)
        self.shapes = ([((self.rows, *shape), torch.int8), ((self.rows, shape[0], shape[1] // attention_kit.GROUP), torch.float16)] * 2 if q8
                       else [((self.rows, *shape), torch.bfloat16)] * 2)
        self.ring = runtime.state_ring(blocks, "Vidu S3 Avatar Cache", resident="dynamic") if runtime.dynamic_state(blocks) else None
        self.handles = [None if self.ring is not None else [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self.shapes] for _ in blocks]
        self.stored, self.written, self.write = set(), 0, None

    def state(self):
        """The tensors to register as the state of the blocks' CUDA graphs: those of a cache without ring (read in place, never copied);
        a ring's are adopted by the graphs as their static buffers (the ring may move them)."""
        return [tensor for handles in self.handles for tensor in handles] if self.ring is None else []

    def begin(self, write):
        """A pass starts: write, the rows it keeps (a slice; None: none)."""
        self.write = write
        if write is not None:
            self.written = max(self.written, write.stop)

    def block(self, index):
        """The tensors block index reads and writes during this pass."""
        if self.handles[index] is None:  # its first pass: the tensors its state is computed in
            self.handles[index] = self.ring.reserve(index, self.shapes)
        return self.handles[index]

    def commit(self, index):
        """Block index ran: the rows its pass wrote reach its record (rows never written and the spare rows are never fetched)."""
        if self.ring is None or self.write is None:
            return
        skip = slice(min(self.written, self.cache_rows), self.rows)
        if index in self.stored:
            self.ring.update(index, self.write, skip=skip)
        else:
            self.ring.store(index, self.handles[index], current=True, rows=slice(0, self.written), skip=skip)
            self.stored.add(index)

    def save(self, kept=None):
        """The video's state (the rows written in the blocks stored) copied to RAM (into the RAM kept from its previous save, or new), for
        another video to use the cache meanwhile: restore() writes it back."""
        rows = slice(0, self.written)
        if not self.stored:  # (put aside before its first chunk)
            copy = None if kept is None else kept["copy"]
        elif self.ring is not None:
            copy = self.ring.save(None if kept is None else kept["copy"], rows)
        else:
            copy = kept["copy"] if kept is not None else [[torch.empty(shape, dtype=dtype, device="cpu") for shape, dtype in self.shapes] for _ in range(self.blocks)]
            for index in self.stored:
                for target, source in zip(copy[index], self.handles[index]):
                    target[rows].copy_(source[rows])
        return {"copy": copy, "stored": set(self.stored), "written": self.written}

    def restore(self, kept):
        """The state save() copied comes back (that of the video using the cache meanwhile replaced)."""
        self.stored, self.written, self.write = set(kept["stored"]), kept["written"], None
        if not self.stored:
            return
        if self.ring is not None:
            self.ring.restore(kept["copy"], skip=slice(min(self.written, self.cache_rows), self.rows))
            return
        rows = slice(0, self.written)
        for index in self.stored:
            for target, source in zip(self.handles[index], kept["copy"][index]):
                target[rows].copy_(source[rows])

    def fresh(self):
        """Another video uses the cache (the state of the one using it saved): nothing of it stored yet. The blocks keep the tensors they
        read (the ring's, the ones CUDA graphs adopted)."""
        self.stored, self.written, self.write = set(), 0, None

    def drop(self, kept):
        """The RAM of a state save() copied goes."""
        if self.ring is not None and kept is not None and kept["copy"] is not None:
            kept["copy"].release()

    def park(self):
        """The end of a video, the cache kept for the next one (the same sizes): the ring parked (its VRAM given back, its tensors and the
        CUDA graphs that adopted them kept). False without a ring: released."""
        if self.ring is None:
            self.release()
            return False
        self.ring.park()
        self.handles, self.stored, self.written, self.write = [None] * self.blocks, set(), 0, None
        return True

    def release(self):
        if self.ring is not None:
            self.ring.release()
        self.handles = []


def caption_attention(q, keys, values, rows, caption_valid):
    """The attention of q over keys / values (the blocks' scratch buffers) whose last rows are the caption: with PADDED_CAPTION, the padded
    caption attended in its own pass with its key mask (rows: the keys before it); otherwise all of them at once, the caption unpadded."""
    if PADDED_CAPTION:
        return attention_kit.masked_suffix_attention(q, keys[:rows], values[:rows], keys[rows:], values[rows:], caption_valid, owned=True)
    return attend(q, keys, values)


class AvatarAttention(nn.Module):
    def __init__(self, hidden, heads, last, identities, dtype=torch.bfloat16):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        linear = lambda: nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.q_proj, self.k_proj, self.v_proj, self.x_proj = linear(), linear(), linear(), linear()
        self.a_q_proj, self.a_k_proj, self.a_v_proj, self.a_proj = linear(), linear(), linear(), linear()
        self.c_q_proj, self.c_k_proj, self.c_v_proj = linear(), linear(), linear()
        self.c_proj = None if last else linear()
        norm = lambda: RMSNorm(self.head_dim, dtype=dtype)
        self.q_layernorm, self.k_layernorm, self.a_q_layernorm, self.a_k_layernorm, self.c_q_layernorm, self.c_k_layernorm = (norm() for _ in range(6))
        self.r_embed = nn.Embedding(identities, self.head_dim, dtype=dtype) if identities else None
        # made by the backbone for each video: (raw keys, values) of the cached frames' audio, (keys, values) of the chunk's audio, of the
        # caption and of the reference images, the shared buffers (the cached frames' own: VideoCache, a block argument)
        self.audio_cache = self.audio_kv = self.caption_kv = self.reference_kv = self.shared = None

    def _heads(self, projection, x):
        return projection(x).view(-1, self.heads, self.head_dim)

    def caption(self, c):
        """c: the modulated caption tokens -> the caption output (None for the last block); its keys and values go to caption_kv."""
        ck, cv = self.c_k_layernorm(self._heads(self.c_k_proj, c)), self._heads(self.c_v_proj, c)
        self.caption_kv[0][:len(c)], self.caption_kv[1][:len(c)] = ck, cv
        if self.c_proj is None:
            return (None,)
        cq = self.c_q_layernorm(self._heads(self.c_q_proj, c))
        return (self.c_proj(attend(cq, ck, cv).flatten(1)),)

    def reference(self, r, table, ids):
        """r: the modulated reference tokens (the video stream's weights at t = 0), rotated at frame 0 and marked by their identity
        embeddings (ids: the reference of each token, 1..3) -> (output, keys and values)."""
        rq, rk = rotate(self.q_layernorm(self._heads(self.q_proj, r)), table), rotate(self.k_layernorm(self._heads(self.k_proj, r)), table)
        if self.r_embed is not None:
            identity = self.r_embed(ids)[:, None]
            rq, rk = rq + identity, rk + identity
        rv = self._heads(self.v_proj, r)
        return self.x_proj(attend(rq, rk, rv).flatten(1)), KV(rk, rv)

    def audio(self, a, tokens, history, captions):
        """a: the modulated audio tokens of the chunk. They attend to the cached chunks' audio (history rows of this block's audio cache,
        rotated at their positions), to themselves and to the caption (captions rows); their rotated keys and values go to audio_kv for the
        video, their raw ones to the audio cache rows shared.audio_write (spare rows past the cache when the step keeps nothing). -> (output,)"""
        shared, tables = self.shared, self.shared.active
        keys, values = shared.audio_scratch
        if history:
            ops.rounded_norm_rope_(keys[None, :history], tables.audio_history_table[:, :history], source=self.audio_cache[0][None, :history])
            values[:history] = self.audio_cache[1][:history]
        stop = history + tokens
        raw_key, v = self.a_k_layernorm(self._heads(self.a_k_proj, a)), self._heads(self.a_v_proj, a)
        ops.rounded_norm_rope_(keys[None, history:stop], tables.audio_table[:, :tokens], source=raw_key[None])
        values[history:stop] = v
        self.audio_kv[0][:tokens], self.audio_kv[1][:tokens] = keys[history:stop], v
        keys[stop:stop + captions], values[stop:stop + captions] = self.caption_kv[0][:captions], self.caption_kv[1][:captions]
        q = self._heads(self.a_q_proj, a)
        ops.rounded_norm_rope_(q[None], tables.audio_table[:, :tokens], self.a_q_layernorm)
        out = self.a_proj(caption_attention(q, keys[:stop + captions], values[:stop + captions], stop, shared.caption_valid[:captions]).flatten(1))
        rows = tables.audio_write[:tokens]
        self.audio_cache[0].index_copy_(0, rows, raw_key)
        self.audio_cache[1].index_copy_(0, rows, v)
        return (out,)

    def forward(self, x, references, history, audio_tokens, captions, cache):
        """x: the modulated video tokens of the chunk. Its keys and values attend with those of the references, of the cached frames (history
        rows of this block's cache: its VideoCache tensors, rotated at their positions straight into the shared attention buffer), of the
        chunk's audio and of the caption; the chunk's raw keys and values go to the cache rows shared.video_write (spare rows past the cache
        when the step keeps nothing: one CUDA graph serves every step)."""
        shared, tables = self.shared, self.shared.active
        keys, values = shared.scratch
        tokens = len(x)
        table = tables.video_table[:, :tokens]
        q = self._heads(self.q_proj, x)
        ops.rounded_norm_rope_(q[None], table, self.q_layernorm)  # the norm rounded, then the FP32 rotation (as released)
        raw_key = self.k_layernorm(self._heads(self.k_proj, x))
        v = self._heads(self.v_proj, x)
        start = references
        if references:
            keys[:start], values[:start] = self.reference_kv[0][:start], self.reference_kv[1][:start]
        if history and shared.q8:  # dequantized into the attention buffer, then rotated there
            stop = start + history
            attention_kit.dequantize_q8_into(keys[None, start:stop], cache[0][None, :history], cache[1][None, :history])
            ops.rounded_norm_rope_(keys[None, start:stop], tables.history_table[:, :history])
            attention_kit.dequantize_q8_into(values[None, start:stop], cache[2][None, :history], cache[3][None, :history])
        elif history:
            ops.rounded_norm_rope_(keys[None, start:start + history], tables.history_table[:, :history], source=cache[0][None, :history])
            values[start:start + history] = cache[1][:history]
        current = start + history
        stop = current + tokens
        ops.rounded_norm_rope_(keys[None, current:stop], table, source=raw_key[None])
        values[current:stop] = v
        if self.r_embed is not None:  # the video's identity embedding, on the cached and the chunk's frames
            identity = self.r_embed.weight[0]
            q += identity
            keys[start:stop] += identity
        for kv, rows in ((self.audio_kv, audio_tokens), (self.caption_kv, captions)):
            keys[stop:stop + rows], values[stop:stop + rows] = kv[0][:rows], kv[1][:rows]
            stop += rows
        out = self.x_proj(caption_attention(q, keys[:stop], values[:stop], stop - captions, shared.caption_valid[:captions]).flatten(1))
        rows = tables.video_write[:tokens]
        if shared.q8:
            data, scales = shared.q8
            for source, (target_data, target_scales) in ((raw_key, cache[:2]), (v, cache[2:])):
                attention_kit.quantize_q8_into(source[None], data[None, :tokens], scales[None, :tokens])
                target_data.index_copy_(0, rows, data[:tokens])
                target_scales.index_copy_(0, rows, scales[:tokens])
        else:
            cache[0].index_copy_(0, rows, raw_key)
            cache[1].index_copy_(0, rows, v)
        return out


class AvatarBlock(nn.Module):
    def __init__(self, hidden, heads, ffn, last, identities, dtype=torch.bfloat16):
        super().__init__()
        self.self_attention = AvatarAttention(hidden, heads, last, identities, dtype)
        self.x_mlp, self.a_mlp = GatedMLP(hidden, ffn, dtype), GatedMLP(hidden, ffn, dtype)
        self.c_mlp = None if last else GatedMLP(hidden, ffn, dtype)
        self.norm = RMSNorm(hidden, affine=False)
        # (scale, gate, mlp scale, mlp gate) of the video stream at each schedule time, of the audio and caption streams at t = 0
        self.x_modulation_offset = ModulationTable(len(TIMESTEPS), 4, hidden)
        self.a_modulation_offset = ModulationTable(4, hidden)
        self.c_modulation_offset = ModulationTable(4, hidden)

    def _stream(self, x, table, attention, mlp, *args):
        """x updated in place by attention (given the modulated x and args) and mlp, with table's rows; returns attention's other outputs."""
        out, *rest = attention(modulate(x, table_rows(table, 0)), *args)
        if mlp is not None:
            modulate(out, table_rows(table, 1), residual=x)
            out = None
            modulate(mlp(modulated(x, table_rows(table, 2))), table_rows(table, 3), residual=x)
        return rest

    def caption(self, c):
        self._stream(c, self.c_modulation_offset.rows(), self.self_attention.caption, self.c_mlp)
        return c

    def reference(self, r, table, ids):
        return r, self._stream(r, self.x_modulation_offset.rows(flat=True), self.self_attention.reference, self.x_mlp, table, ids)[0]

    def forward(self, x, references, history, audio_tokens, audio_history, captions, audio, cache):
        """One step of the chunk's video tokens x (updated in place); with audio (the chunk's first step), the audio stream of this block runs
        first on the shared audio tokens (the video attends to its keys). Integers, a flag and the block's video cache tensors (VideoCache)
        besides x, the step's modulation rows read through shared.step_rows and the cache rows written through shared.video_write: two CUDA
        graphs per block (with and without the audio stream) serve every step of a chunk."""
        shared = self.self_attention.shared
        if audio:
            self._stream(shared.audio_x[:audio_tokens], self.a_modulation_offset.rows(), self.self_attention.audio, self.a_mlp, audio_tokens, audio_history, captions)
        table = tuple(rows.index_select(0, shared.active.step_rows) for rows in self.x_modulation_offset.rows(flat=True))
        vx = self.self_attention(modulate(x, table_rows(table, 0)), references, history, audio_tokens, captions, cache)
        modulate(vx, table_rows(table, 1), residual=x)
        vx = None
        modulate(self.x_mlp(modulated(x, table_rows(table, 2))), table_rows(table, 3), residual=x)
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden, channels, dtype=torch.bfloat16):
        super().__init__()
        self.linear = nn.Linear(hidden, channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)
        self.scale_offset = ModulationTable(len(TIMESTEPS), hidden)

    def forward(self, video, step):
        return self.linear(modulate(video, table_rows(self.scale_offset.rows(), step)))


class Rows(NamedTuple):
    """The row counts of a chunk's attention: reference tokens, cached video rows, the chunk's audio tokens, cached audio rows, caption tokens."""
    references: int
    history: int
    audio: int
    audio_history: int
    captions: int


class ViduS3AvatarBackbone(nn.Module):
    _offload_hooks = ["encode_caption", "encode_references"]
    # holds no weights itself: keeps MMGP from rounding its FP32 arguments to BF16 (the RoPE tables; forward rounds its latent itself)
    _lock_dtype = torch.float32

    def __init__(self, config, dtype=torch.bfloat16):
        super().__init__()
        hidden, heads, depth, ffn = config["hidden_size"], config["num_attention_heads"], config["num_layers"], config["ffn_hidden_size"]
        self.hidden, self.num_heads, self.head_dim, self.channels = hidden, heads, hidden // heads, config["video_channels"]
        self.audio_interpolation = config["rope_interpolate_factor"]
        self.patch_embed = nn.Sequential(nn.Linear(self.channels, hidden, dtype=dtype), RMSNorm(hidden, dtype=dtype))
        self.a_embed = nn.Sequential(nn.Linear(config["dac_channels"] + config["speech_channels"], hidden, dtype=dtype), RMSNorm(hidden, dtype=dtype))
        self.c_embed = CaptionEmbedding(config["text_dim"], hidden, dtype)
        self.vidu_blocks = nn.ModuleList(AvatarBlock(hidden, heads, ffn, i == depth - 1, config["reference_embeddings"], dtype) for i in range(depth))
        for block in self.vidu_blocks:  # a chunk's graphs (its steps with and without the audio stream, the last joined with the next chunk's
            block._mm_graph_keys = 16  # first) for each place of the block's weights (a streamed block's two slots, its place when kept in VRAM)
        self.final_layer = FinalLayer(hidden, self.channels, dtype)
        self._interrupt_check = None
        self.shared = self.video_cache = None
        # videos made in turns (open_cache(video=...), use()): video -> its state put aside in RAM (None before it is), and the video whose
        # state the caches hold
        self.videos, self.video = {}, None
        runtime.next_block(self.a_embed[0], self.patch_embed[0])  # the audio embedding, then the video's, then the tower
        runtime.next_block(self.patch_embed[0], self.vidu_blocks[0])

    def _interrupted(self):
        return self._interrupt_check is not None and self._interrupt_check()

    def attended_captions(self, rows):
        """The caption rows the blocks attend for a caption of rows tokens: the padded capacity with PADDED_CAPTION (one shape for every
        caption: one set of CUDA graphs), else the caption's own."""
        return self.capacity[0] if PADDED_CAPTION else rows

    def encode_caption(self, caption):
        """caption [tokens, text dim]: its keys and values in every block (caption_kv); False when interrupted."""
        valid = self.shared.caption_valid
        valid.copy_(torch.arange(len(valid), device=valid.device) < len(caption))
        c = self.c_embed(caption)
        for block in self.vidu_blocks:
            c = block.caption(c)
            if self._interrupted():
                return False
        return True

    def encode_references(self, references):
        """references: latents (1, channels, 1, h, w): their keys and values in every block's reference_kv rows (made by open_cache) -> the
        number of rows, None when interrupted."""
        tokens = self.patch_embed(torch.cat([latent[0, :, 0].flatten(1).T for latent in references]).to(torch.bfloat16))
        grids = [tuple(latent.shape[2:]) for latent in references]
        device = tokens.device
        table = video_table(grids, 0, self.head_dim, device, pinned=True)
        ids = torch.cat([torch.full((math.prod(grid),), index, device=device, dtype=torch.long) for index, grid in enumerate(grids, 1)])
        for block in self.vidu_blocks:
            tokens, kv = block.reference(tokens, table, ids)
            block.self_attention.reference_kv[0][:len(tokens)], block.self_attention.reference_kv[1][:len(tokens)] = kv
            if self._interrupted():
                return None
        return len(tokens)

    def open_cache(self, frame_rows, caption_rows, reference_rows, device, q8=False, video=None):
        """The state of a video: every block's caches (raw keys and values of CACHE_FRAMES frames of frame_rows tokens, in rows: the head, the
        first chunk, then a ring of WINDOW_CHUNKS chunks, a VideoCache, 16-bit or q8; and of their AUDIO_CACHE audio tokens, laid out alike),
        its chunk audio and caption (up to caption_rows tokens) and reference images' (up to reference_rows tokens) keys and values, and the
        shared buffers, registered as the state of the blocks' CUDA graphs. video: its key, when several videos are made in turns (a chunk
        of one, then of another: use() before each chunk): they share these caches (the same sizes), the state of the one waiting put aside
        in RAM."""
        if self.videos:  # other videos are being made: this one takes the caches, the state of the one using them put aside
            if (self.video_cache.frame_rows, self.video_cache.q8) != (frame_rows, q8):
                raise ValueError("Vidu S3 Avatar videos made in turns share their caches: they need the same size and KV cache precision")
            self._put_aside()
            self.video_cache.fresh()
            self.reserve(caption_rows, reference_rows)
            self.videos[video], self.video = None, video
            return
        self.videos, self.video = {video: None}, video
        shape = (self.num_heads, self.head_dim)
        if self.video_cache is not None and (self.video_cache.frame_rows, self.video_cache.q8) != (frame_rows, q8):
            self.video_cache.release()  # the cache of another size: its graphs go
            self.video_cache = None
        if self.video_cache is None:  # kept from the previous video otherwise (park: the CUDA graphs reading it replay)
            self.video_cache = VideoCache(self.vidu_blocks, frame_rows, shape, device, q8)
        rows = lambda count: [((count, *shape), torch.bfloat16)] * 2
        def build(empty):
            for block in self.vidu_blocks:  # spare rows past the cache: where the steps that keep nothing write
                block.self_attention.audio_cache = tuple(empty(*spec) for spec in rows(AUDIO_CACHE + BODY_AUDIO))
                block.self_attention.audio_kv = tuple(empty(*spec) for spec in rows(BODY_AUDIO))
        state_tensors(self, "audio_cache", build, device)
        cuda_graphs.register_state(self, "video_cache", self.video_cache.state())
        self.frame_rows, self.capacity, self._cache_device = frame_rows, (0, 0), device
        self.reserve(caption_rows, reference_rows)

    def reserve(self, caption_rows, reference_rows):
        """Room for a caption of caption_rows tokens and reference images of reference_rows tokens (live instructions can bring longer ones):
        the caption and reference buffers and the shared buffers made larger when needed (their contents are encoded again by the caller), the
        state of the blocks' CUDA graphs registered again."""
        caption_rows, reference_rows = max(caption_rows, self.capacity[0]), max(reference_rows, self.capacity[1])
        if PADDED_CAPTION:
            caption_rows = -(-caption_rows // CAPTION_BUCKET) * CAPTION_BUCKET
        if (caption_rows, reference_rows) == self.capacity:
            return False
        shape, frame_rows = (self.num_heads, self.head_dim), self.frame_rows
        self.shared = None
        for block in self.vidu_blocks:
            block.self_attention.caption_kv = block.self_attention.reference_kv = block.self_attention.shared = None
        def build(empty):
            shared = Shared(frame_rows, reference_rows + (CACHE_FRAMES + BODY_FRAMES) * frame_rows + BODY_AUDIO + caption_rows, AUDIO_CACHE + BODY_AUDIO + caption_rows,
                            self.hidden, shape, empty, self.video_cache.q8, caption_rows)
            pair = lambda count: tuple(empty((count, *shape), torch.bfloat16) for _ in range(2))
            for block in self.vidu_blocks:
                block.self_attention.caption_kv, block.self_attention.reference_kv, block.self_attention.shared = pair(caption_rows), pair(reference_rows), shared
            return shared
        # (other sizes: new tensors, the graphs dropped; the same sizes as the previous video's: its tensors, the graphs kept)
        self.shared = state_tensors(self, "kv_cache", build, self._cache_device)
        self.capacity = (caption_rows, reference_rows)
        return True

    def prepare_step(self, step, video_row=None, audio_row=None, frames=BODY_FRAMES, parity=0):
        """Sets the chunk's StepSet (parity: the chunk index's) for a step: its modulation rows, and the cache rows where its pass writes the
        chunk's raw video and audio keys and values (video_row / audio_row: the chunk's first row in the caches; None: the spare rows, kept
        by nothing; frames: the chunk's frames)."""
        shared = self.shared.sets[parity]
        shared.write = None if video_row is None else slice(video_row, video_row + frames * self.frame_rows)
        shared.step_rows.copy_(torch.arange(4 * step, 4 * step + 4, device=shared.step_rows.device))
        video_row = CACHE_FRAMES * self.frame_rows if video_row is None else video_row
        audio_row = AUDIO_CACHE if audio_row is None else audio_row
        shared.video_write.copy_(torch.arange(video_row, video_row + len(shared.video_write), device=shared.video_write.device))
        shared.audio_write.copy_(torch.arange(audio_row, audio_row + len(shared.audio_write), device=shared.audio_write.device))

    def _put_aside(self):
        """The state of the video using the caches (its cache rows and audio cache rows) copied to RAM, into the RAM it had (or new), for
        another video to use them."""
        if self.video is None:
            return
        kept = self.videos[self.video] or {}
        audio = kept.get("audio") or [tuple(torch.empty((AUDIO_CACHE, *tensor.shape[1:]), dtype=tensor.dtype, device="cpu") for tensor in block.self_attention.audio_cache)
                                      for block in self.vidu_blocks]
        for saved, block in zip(audio, self.vidu_blocks):
            for target, source in zip(saved, block.self_attention.audio_cache):
                target.copy_(source[:AUDIO_CACHE])
        self.videos[self.video], self.video = {"cache": self.video_cache.save(kept.get("cache")), "audio": audio}, None

    def use(self, video):
        """Before a chunk of video (one of the videos made in turns): the caches hold its state. True when they held another video's (put
        aside, the state of video written back): the caller encodes its caption and reference images again (their buffers are shared)."""
        if video is self.video:
            return False
        self._put_aside()
        kept = self.videos[video]
        self.video_cache.restore(kept["cache"])
        for saved, block in zip(kept["audio"], self.vidu_blocks):
            for target, source in zip(block.self_attention.audio_cache, saved):
                target[:AUDIO_CACHE].copy_(source)
        self.video = video
        return True

    def close_cache(self, video=None):
        """The end of a video: the caches give their VRAM back, their tensors and the CUDA graphs reading them kept for the next video of the
        same sizes (cuda_graphs.park_state, VideoCache.park). While other videos made in turns go on, they keep the caches (the RAM of its
        state put aside goes)."""
        kept = self.videos.pop(video, None)
        if kept is not None:
            self.video_cache.drop(kept["cache"])
        if self.video is video:
            self.video = None
        if self.videos:
            return
        cuda_graphs.park_state(self)
        for block in self.vidu_blocks:
            attention = block.self_attention
            attention.audio_cache = attention.audio_kv = attention.caption_kv = attention.reference_kv = attention.shared = None
        if self.video_cache is not None and not self.video_cache.park():
            self.video_cache = None
        self.shared = None

    def forward(self, video, step, rows, audio=None, parity=0):
        """One Euler step of the chunk's frames: video [tokens, channels] (FP32 or BF16) -> velocity (FP32). rows: the chunk's Rows; the cache
        rows its pass writes are set by prepare_step; audio: the chunk's audio features [tokens, 832] at its first step (its audio stream runs
        in this pass, its audio cache rows are written then: no later pass of the chunk reads the audio cache)."""
        velocities = self.forward_items([(video, step, rows, audio, parity)])
        return None if velocities is None else velocities[0]

    def forward_items(self, items):
        """forward() of several steps [(video, step, rows, audio, parity)] of different chunks in one pass over the blocks (a joint pass across
        chunks: a chunk's last step, then the next chunk's first step, which reads the cache rows the first wrote in the same block): each
        block runs them in their order, as if they ran one after the other (the same calls in the same order for every block), its weights
        loaded once; each step reads its chunk's StepSet (parity), set by prepare_step and selected before each block call. At most one step
        runs the audio stream (the shared audio tokens). Returns their velocities (FP32), None when interrupted."""
        cache, states = self.video_cache, []
        for audio in (item[3] for item in items if item[3] is not None):  # the audio first, then the video of every step: a fixed order of
            self.shared.audio_x[:len(audio)] = self.a_embed(audio.to(torch.bfloat16))  # blocks whatever the steps (runtime.next_block)
        for video, step, rows, audio, parity in items:
            states.append([self.patch_embed(video.to(torch.bfloat16)), step, rows, audio is not None, parity])
        for index, block in enumerate(self.vidu_blocks):
            for state in states:
                x, _, rows, audio, parity = state
                cache.begin(self.shared.sets[parity].write)
                self.shared.select(parity)
                state[0] = block(x, rows.references, rows.history, rows.audio, rows.audio_history, rows.captions, audio, cache.block(index))
                cache.commit(index)
            if self._interrupted():
                return None
        return [self.final_layer(x, step).float() for x, step, _, _, _ in states]
