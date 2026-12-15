# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Avatar Mini backbone: a causal DiT that animates a portrait from a driving audio, three latent frames (0.5 s) at a time. Each block
runs three streams: the caption (encoded once per caption), the chunk's audio tokens (attending to the audio of the cached chunks and to the
caption) and the video frames being denoised, which attend to the reference images, the cached frames (a sink of the first 4 frames, then a
rolling window of 15), themselves, the chunk's audio and the caption. Keys are cached normalized and unrotated and rotated at each chunk at
their positions in the cache (as released). Single GPU, attention through pay_attention; the AdaLN modulations of the distilled schedule are
stored precomputed in the WanGP checkpoint; q / k channels in the WanGP RoPE order (rotary.ROPE_ORDER)."""
import math
from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch import nn

from mmgp import cuda_graphs, runtime, transfer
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


def cache_layout(rows, shape, precision):
    """One K or V record. The ring moves whole rows, including their scales."""
    heads, dim = shape
    if precision == "bf16":
        return [((rows, heads, dim), torch.bfloat16)]
    if precision not in ("int8", "q4") or dim % attention_kit.GROUP:
        raise ValueError(f"Unsupported Avatar KV cache {precision} with head dimension {dim}")
    width, dtype = (dim // 2, torch.uint8) if precision == "q4" else (dim, torch.int8)
    return [((rows, heads, width), dtype), ((rows, heads, dim // attention_kit.GROUP), torch.float16)]


class SavedKV:
    """Only live rows in ordinary RAM. Pack on the GPU before the copy and unpack after the return.
    A single plane of staging is reused on the same stream for every layer and for both K and V."""
    def __init__(self, tensor, rows, precision, scratch):
        layers, _, _, heads, dim = tensor.shape
        self.rows, self.precision = rows, precision
        layout = cache_layout(rows, (heads, dim), precision)
        size = sum(math.prod(shape) * dtype.itemsize for shape, dtype in layout)
        self.ram = torch.empty((layers, 2, size), device="cpu", dtype=torch.uint8)
        self._copy(tensor, scratch, saving=True)

    def restore(self, tensor, scratch):
        self._copy(tensor, scratch, saving=False)

    def _copy(self, tensor, scratch, saving):
        if not self.ram.numel():
            return
        gpu = tensor[:len(self.ram), :, :self.rows].flatten(0, 1)
        ram = self.ram.flatten(0, 1)
        if self.precision != "bf16":
            # Keep both planes of a record contiguous for a single transfer including its FP16 scales.
            packed = scratch.view(torch.uint8).view(-1)[:ram.shape[-1]]
            rows, heads, dim = gpu.shape[1:]
            (shape, dtype), (scale_shape, scale_dtype) = cache_layout(rows, (heads, dim), self.precision)
            split = math.prod(shape) * dtype.itemsize
            data = packed[:split].view(dtype).view(1, *shape)
            scales = packed[split:].view(scale_dtype).view(1, *scale_shape)
            quantize = attention_kit.quantize_q4_into if self.precision == "q4" else attention_kit.quantize_q8_into
        for plane, record in zip(gpu, ram):
            if self.precision != "bf16":
                if saving:
                    quantize(plane[None], data, scales)
                    transfer.copy_(record, packed, non_blocking=True)
                else:
                    transfer.copy_(packed, record, non_blocking=True)
                    attention_kit.dequantize_prefix_into(plane[None], data, scales)
            else:
                host = record.view(plane.dtype).view_as(plane)
                target, source = (host, plane) if saving else (plane, host)
                transfer.copy_(target, source, non_blocking=True)
        if saving and tensor.is_cuda:
            torch.cuda.current_stream(tensor.device).synchronize()


class Shared:
    """The buffers the blocks share for a video, registered as the state of their CUDA graphs: the video and audio attention buffers, the
    two StepSets (chunks of even and odd index: a joint pass runs two chunks, block by block, each with its own) and
    the one the blocks read (active: the step's set copied into it before each block call, select(), so that both parities replay the same
    graphs: half the graphs to capture) and staging for a quantized video cache."""
    def __init__(self, frame_rows, scratch_rows, audio_rows, shape, empty, precision="bf16", caption_rows=0):
        # Audio now runs as its own tower. Its attention and video attention never overlap.
        self.scratch = tuple(empty((max(scratch_rows, audio_rows), *shape), torch.bfloat16) for _ in range(2))
        self.caption_valid = empty((caption_rows,), torch.bool)  # PADDED_CAPTION: the caption's rows (the others are padding)
        self.sets = (StepSet(frame_rows, shape, empty), StepSet(frame_rows, shape, empty))
        self.active = StepSet(frame_rows, shape, empty)
        rows = BODY_FRAMES * frame_rows
        # After attention neither K nor V is read again. Use their storage to stage the cache
        # write. The unrotated key and the projected value are separate, still-live tensors.
        self.packed = []
        if precision != "bf16":
            for buffer, (size, dtype) in zip(self.scratch, cache_layout(rows, shape, precision)):
                self.packed.append(buffer.view(dtype).view(-1)[:math.prod(size)].view(size))
        self.quantize = attention_kit.quantize_q4_into if precision == "q4" else attention_kit.quantize_q8_into

    def tensors(self):
        return [*self.scratch, *self.sets[0].tensors(), *self.sets[1].tensors(), *self.active.tensors(), self.caption_valid]

    def select(self, parity):
        """The blocks read the StepSet of the chunk of this parity (a copy of a few MB)."""
        self.active.flat.copy_(self.sets[parity].flat)


class VideoCache:
    """The cached frames' raw keys and values of every block ((CACHE_FRAMES + BODY_FRAMES) * frame_rows rows each, the last BODY_FRAMES frames
    spare: where the passes that keep nothing write), BF16, INT8 or packed Q4 with FP16 scales per 32 channels.
    With MMGP's VRAM allocator they live in a state ring (mmgp.runtime.state_ring, resident="dynamic"): in VRAM as far as the model's VRAM
    allows, planned with its weights by its dynamic preload, in RAM beyond and fetched with the blocks' weights; otherwise on the GPU. A pass
    reads rows [0, history) and the pass that keeps the chunk writes its rows (write); the blocks receive their tensors as an argument (the
    list the ring rebinds: CUDA graphs adopt them), and commit() records the rows written once the block has run (outside its graph)."""
    def __init__(self, blocks, frame_rows, shape, device, precision="bf16"):
        self.rows, self.cache_rows = (CACHE_FRAMES + BODY_FRAMES) * frame_rows, CACHE_FRAMES * frame_rows
        self.precision, self.frame_rows, self.blocks = precision, frame_rows, len(blocks)
        self.shapes = cache_layout(self.rows, shape, precision) * 2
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
        if self.write is None:
            return
        if self.ring is None:
            self.stored.add(index)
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
        self.state = SimpleNamespace(shared=None, audio_cache=None, audio_kv=None, next_audio=None, caption_kv=None, reference_kv=None)

    def _heads(self, projection, x):
        return projection(x).view(-1, self.heads, self.head_dim)

    def reference(self, r, table, ids):
        """r: the modulated reference tokens (the video stream's weights at t = 0), rotated at frame 0 and marked by their identity
        embeddings (ids: the reference of each token, 1..3) -> (output, keys and values)."""
        rq, rk = rotate(self.q_layernorm(self._heads(self.q_proj, r)), table), rotate(self.k_layernorm(self._heads(self.k_proj, r)), table)
        if self.r_embed is not None:
            identity = self.r_embed(ids)[:, None]
            rq, rk = rq + identity, rk + identity
        rv = self._heads(self.v_proj, r)
        return self.x_proj(attend(rq, rk, rv).flatten(1)), KV(rk, rv)

    def forward(self, x, references, history, audio_tokens, captions, cache):
        """x: the modulated video tokens of the chunk. Its keys and values attend with those of the references, of the cached frames (history
        rows of this block's cache: its VideoCache tensors, rotated at their positions straight into the shared attention buffer), of the
        chunk's audio and of the caption; the chunk's raw keys and values go to the cache rows shared.video_write (spare rows past the cache
        when the step keeps nothing: one CUDA graph serves every step)."""
        shared, tables = self.state.shared, self.state.shared.active
        keys, values = shared.scratch
        tokens = len(x)
        table = tables.video_table[:, :tokens]
        q = self._heads(self.q_proj, x)
        ops.rounded_norm_rope_(q[None], table, self.q_layernorm)  # the norm rounded, then the FP32 rotation (as released)
        raw_key = self.k_layernorm(self._heads(self.k_proj, x))
        v = self._heads(self.v_proj, x)
        start = references
        if references:
            keys[:start], values[:start] = self.state.reference_kv[0][:start], self.state.reference_kv[1][:start]
        if history and shared.packed:  # dequantized into the attention buffer, then rotated there
            stop = start + history
            attention_kit.dequantize_prefix_into(keys[None, start:stop], cache[0][None, :history], cache[1][None, :history])
            ops.rounded_norm_rope_(keys[None, start:stop], tables.history_table[:, :history])
            attention_kit.dequantize_prefix_into(values[None, start:stop], cache[2][None, :history], cache[3][None, :history])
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
        for kv, rows in ((self.state.audio_kv, audio_tokens), (self.state.caption_kv, captions)):
            keys[stop:stop + rows], values[stop:stop + rows] = kv[0][:rows], kv[1][:rows]
            stop += rows
        attended = caption_attention(q, keys[:stop], values[:stop], stop - captions, shared.caption_valid[:captions]).flatten(1)
        out = self.x_proj(attended)
        rows = tables.video_write[:tokens]
        if shared.packed:
            data, scales = shared.packed
            for source, (target_data, target_scales) in ((raw_key, cache[:2]), (v, cache[2:])):
                shared.quantize(source[None], data[None, :tokens], scales[None, :tokens])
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

    @staticmethod
    def _stream(x, table, attention, mlp, *args):
        """x updated in place by attention (given the modulated x and args) and mlp, with table's rows; returns attention's other outputs."""
        out, *rest = attention(modulate(x, table_rows(table, 0)), *args)
        if mlp is not None:
            modulate(out, table_rows(table, 1), residual=x)
            out = None
            modulate(mlp(modulated(x, table_rows(table, 2))), table_rows(table, 3), residual=x)
        return rest

    def reference(self, r, table, ids):
        return r, self._stream(r, self.x_modulation_offset.rows(flat=True), self.self_attention.reference, self.x_mlp, table, ids)[0]

    def forward(self, x, references, history, audio_tokens, captions, cache):
        shared = self.self_attention.state.shared
        table = tuple(rows.index_select(0, shared.active.step_rows) for rows in self.x_modulation_offset.rows(flat=True))
        vx = self.self_attention(modulate(x, table_rows(table, 0)), references, history, audio_tokens, captions, cache)
        modulate(vx, table_rows(table, 1), residual=x)
        vx = None
        modulate(self.x_mlp(modulated(x, table_rows(table, 2))), table_rows(table, 3), residual=x)
        return x


class ConditioningBlock(nn.Module):
    """Regroup a loaded block by stream without copying any weight. The checkpoint and the conversion tools keep their original names.
    The three streams share only the per-layer cache record, never a parameter or an offload hook."""
    def __init__(self, source, prefix):
        super().__init__()
        attention = source.self_attention
        self.state = attention.state
        self.heads, self.head_dim = attention.heads, attention.head_dim
        for parent in (source, attention):
            for name, child in list(parent.named_children()):
                if name.startswith(prefix):
                    setattr(self, name, child)
                    delattr(parent, name)

    _heads = AvatarAttention._heads


class ProjectedAudio:
    """Rotated keys and values for a single chunk of a complete line, in block order."""
    def __init__(self):
        self.layers = []


class AudioBlock(ConditioningBlock):
    def forward(self, audio, tokens, history, captions):
        AvatarBlock._stream(audio, self.a_modulation_offset.rows(), self.attend, self.a_mlp, tokens, history, captions)
        return audio

    def attend(self, a, tokens, history, captions):
        """a: the modulated audio tokens of the chunk. They attend to the cached chunks' audio (history rows of this block's audio cache,
        rotated at their positions), to themselves and to the caption (captions rows); their rotated keys and values go to next_audio for the
        video, their raw ones to the audio cache rows shared.audio_write (spare rows past the cache when the step keeps nothing). -> (output,)"""
        shared, tables = self.state.shared, self.state.shared.active
        keys, values = shared.scratch
        if self.a_mlp is not None and history:
            ops.rounded_norm_rope_(keys[None, :history], tables.audio_history_table[:, :history], source=self.state.audio_cache[0][None, :history])
            values[:history] = self.state.audio_cache[1][:history]
        stop = history + tokens
        raw_key, v = self.a_k_layernorm(self._heads(self.a_k_proj, a)), self._heads(self.a_v_proj, a)
        ops.rounded_norm_rope_(keys[None, history:stop], tables.audio_table[:, :tokens], source=raw_key[None])
        values[history:stop] = v
        self.state.next_audio[0][:tokens], self.state.next_audio[1][:tokens] = keys[history:stop], v
        if self.a_mlp is None:
            return (None,)
        keys[stop:stop + captions], values[stop:stop + captions] = self.state.caption_kv[0][:captions], self.state.caption_kv[1][:captions]
        q = self._heads(self.a_q_proj, a)
        ops.rounded_norm_rope_(q[None], tables.audio_table[:, :tokens], self.a_q_layernorm)
        out = self.a_proj(caption_attention(q, keys[:stop + captions], values[:stop + captions], stop, shared.caption_valid[:captions]).flatten(1))
        rows = tables.audio_write[:tokens]
        self.state.audio_cache[0].index_copy_(0, rows, raw_key)
        self.state.audio_cache[1].index_copy_(0, rows, v)
        return (out,)


class CaptionBlock(ConditioningBlock):
    def forward(self, caption):
        AvatarBlock._stream(caption, self.c_modulation_offset.rows(), self.attend, self.c_mlp)
        return caption

    def attend(self, c):
        """c: the modulated caption tokens -> the caption output (None for the last block); its keys and values go to caption_kv."""
        ck, cv = self.c_k_layernorm(self._heads(self.c_k_proj, c)), self._heads(self.c_v_proj, c)
        self.state.caption_kv[0][:len(c)], self.state.caption_kv[1][:len(c)] = ck, cv
        if self.c_proj is None:
            return (None,)
        cq = self.c_q_layernorm(self._heads(self.c_q_proj, c))
        return (self.c_proj(attend(cq, ck, cv).flatten(1)),)

    def __init__(self, source, prefix):
        super().__init__(source, prefix)
        if not hasattr(self, "c_proj"):  # last layer
            self.c_proj = self.c_mlp = None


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
        for block in self.vidu_blocks:
            block._mm_graph_keys = 16  # allow changes of weight and state placement, including dynamic preload
        self.final_layer = FinalLayer(hidden, self.channels, dtype)
        self._interrupt_check = None
        self.shared = self.video_cache = None
        self.parked = None
        # videos made in turns (open_cache(video=...), use()): video -> its state put aside in RAM (None before it is), and the video whose
        # state the caches hold
        self.videos, self.video = {}, None

    def split_streams(self):
        """After loading, before MMGP profiling. The video tower runs three times per chunk, audio once, caption only on change."""
        self.audio_blocks = nn.ModuleList(AudioBlock(block, "a_") for block in self.vidu_blocks)
        self.caption_blocks = nn.ModuleList(CaptionBlock(block, "c_") for block in self.vidu_blocks)
        # No later block reads the final audio or caption residual. Video takes only their K and V.
        last = self.audio_blocks[-1]
        last.a_mlp = last.a_q_proj = last.a_q_layernorm = last.a_proj = None
        last = self.caption_blocks[-1]
        last.c_q_proj = last.c_q_layernorm = None
        runtime.prefer_towers(self, "vidu_blocks", "audio_blocks", "caption_blocks")
        runtime.next_block(self.a_embed[0], self.audio_blocks[0])
        runtime.next_block(self.audio_blocks[-1], self.patch_embed[0])
        runtime.next_block(self.patch_embed[0], self.vidu_blocks[0])
        runtime.next_block(self.vidu_blocks[-1], None)  # either audio or the patch embedding comes next

    def _interrupted(self):
        return self._interrupt_check is not None and self._interrupt_check()

    def attended_captions(self, rows):
        """The caption rows the blocks attend for a caption of rows tokens: the padded capacity with PADDED_CAPTION (one shape for every
        caption: one set of CUDA graphs), else the caption's own."""
        return self.capacity[0] if PADDED_CAPTION else rows

    def encode_caption(self, caption, timing=None):
        """caption [tokens, text dim]: its keys and values in every block (caption_kv); False when interrupted."""
        if timing is not None:
            timing.mark("backboneLoad")  # the MMGP entry hook has restored the base and any preloaded blocks
        self.caption_rows = len(caption)
        valid = self.shared.caption_valid
        valid.copy_(torch.arange(len(valid), device=valid.device) < len(caption))
        c = self.c_embed(caption)
        for block in self.caption_blocks:
            c = block(c)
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
            block.self_attention.state.reference_kv[0][:len(tokens)], block.self_attention.state.reference_kv[1][:len(tokens)] = kv
            if self._interrupted():
                return None
        return len(tokens)

    def open_cache(self, frame_rows, caption_rows, reference_rows, device, precision="bf16", video=None, idle_modes=None):
        """The state of a video: every block's caches (raw keys and values of CACHE_FRAMES frames of frame_rows tokens, in rows: the head, the
        first chunk, then a ring of WINDOW_CHUNKS chunks, a VideoCache; and of their AUDIO_CACHE audio tokens, laid out alike),
        its chunk audio and caption (up to caption_rows tokens) and reference images' (up to reference_rows tokens) keys and values, and the
        shared buffers, registered as the state of the blocks' CUDA graphs. video: its key, when several videos are made in turns (a chunk
        of one, then of another: use() before each chunk): they share these caches (the same sizes), the state of the one waiting put aside
        in RAM."""
        if self.videos:  # other videos are being made: this one takes the caches, the state of the one using them put aside
            if (self.video_cache.frame_rows, self.video_cache.precision) != (frame_rows, precision):
                raise ValueError("Vidu S3 Avatar videos made in turns share their caches: they need the same size and KV cache precision")
            self._put_aside()
            self.video_cache.fresh()
            self.reserve(caption_rows, reference_rows)
            self.audio_rows = self.caption_rows = self.reference_rows = 0
            self.videos[video], self.video = None, video
            return
        self.videos, self.video = {video: None}, video
        self.idle_modes = idle_modes or {}
        self.audio_rows = self.caption_rows = self.reference_rows = 0
        shape = (self.num_heads, self.head_dim)
        if self.video_cache is not None and (self.video_cache.frame_rows, self.video_cache.precision) != (frame_rows, precision):
            self.video_cache.release()  # the cache of another size: its graphs go
            self.video_cache = None
        if self.video_cache is None:  # kept from the previous video otherwise (park: the CUDA graphs reading it replay)
            self.video_cache = VideoCache(self.vidu_blocks, frame_rows, shape, device, precision)
        cuda_graphs.register_state(self, "video_cache", self.video_cache.state())
        self.frame_rows, self.capacity, self._cache_device = frame_rows, (0, 0), device
        self.buffers_kv = {}
        self._bind("audio", AUDIO_CACHE + 3 * BODY_AUDIO)
        self.reserve(caption_rows, reference_rows)

    def _bind(self, kind, rows):
        """One held allocation per stream. The block views address the same storage on every VMM resume."""
        shape = (len(self.vidu_blocks), 2, rows, self.num_heads, self.head_dim)
        tensor, = cuda_graphs.state_tensors(self, kind + "_cache", [(shape, torch.bfloat16)], self._cache_device)
        self.buffers_kv[kind] = tensor
        for block, pair in zip(self.vidu_blocks, tensor):
            state = block.self_attention.state
            if kind == "audio":
                state.audio_cache = pair[:, :AUDIO_CACHE + BODY_AUDIO].unbind()
                state.audio_kv = pair[:, -2 * BODY_AUDIO:-BODY_AUDIO].unbind()
                state.next_audio = pair[:, -BODY_AUDIO:].unbind()
            else:
                setattr(state, kind + "_kv", pair.unbind())

    def _scratch(self):
        caption_rows, reference_rows = self.capacity
        shape, frame = (self.num_heads, self.head_dim), self.frame_rows
        def build(empty):
            return Shared(frame, reference_rows + (CACHE_FRAMES + BODY_FRAMES) * frame + BODY_AUDIO + caption_rows, AUDIO_CACHE + BODY_AUDIO + caption_rows,
                          shape, empty, self.video_cache.precision, caption_rows)
        self.shared = state_tensors(self, "scratch", build, self._cache_device)
        for block in self.vidu_blocks:
            block.self_attention.state.shared = self.shared

    def reserve(self, caption_rows, reference_rows):
        """Room for a caption of caption_rows tokens and reference images of reference_rows tokens (live instructions can bring longer ones):
        the caption and reference buffers and the shared buffers made larger when needed (their contents are encoded again by the caller), the
        state of the blocks' CUDA graphs registered again."""
        caption_rows, reference_rows = max(caption_rows, self.capacity[0]), max(reference_rows, self.capacity[1])
        if PADDED_CAPTION:
            caption_rows = -(-caption_rows // CAPTION_BUCKET) * CAPTION_BUCKET
        if (caption_rows, reference_rows) == self.capacity:
            return False
        if self.shared is not None:
            self._park("scratch")
        for kind, count in (("caption", caption_rows), ("reference", reference_rows)):
            if kind not in self.buffers_kv or self.buffers_kv[kind].shape[2] != count:
                if kind in self.buffers_kv:
                    self._park(kind)
                self._bind(kind, count)
        self.buffers_kv["caption"].zero_()  # padded rows must remain finite even for masked attention
        self.capacity = (caption_rows, reference_rows)
        self._scratch()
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

    def _save(self, switching=False):
        # A speaker change always needs audio history. The last audio layer projects the current chunk only.
        saved = {}
        for kind, rows in (("audio", self.audio_rows), ("caption", self.caption_rows), ("reference", self.reference_rows)):
            mode = self.idle_modes.get(kind, "keep")
            if switching and kind == "audio" and mode == "keep":
                mode = "bf16"
            if mode != "keep":
                tensor = self.buffers_kv[kind]
                saved[kind] = SavedKV(tensor[:-1] if kind == "audio" else tensor, rows, mode, self.shared.scratch[0])
        return saved

    def _park(self, kind):
        if kind == "scratch":
            self.shared = None
        else:
            self.buffers_kv.pop(kind)
        for block in self.vidu_blocks:
            state = block.self_attention.state
            if kind == "scratch":
                state.shared = None
            elif kind == "audio":
                state.audio_cache = state.audio_kv = state.next_audio = None
            else:
                setattr(state, kind + "_kv", None)
        cuda_graphs.park_state(self, "scratch" if kind == "scratch" else kind + "_cache")

    def idle(self, video):
        """Called with the GPU turn held, after the last complete chunk. No step or projected audio is pending.
        MMGP can discard the physical pages once the copies finish. The video ring has its own suspension lifecycle."""
        if video is not self.video or self.parked is not None:
            return
        self.parked = self._save()
        for kind in self.parked:
            self._park(kind)
        if self.idle_modes.get("scratch") == "release":
            self._park("scratch")

    def _remap(self):
        saved, self.parked = self.parked, None
        for kind, count in (("audio", AUDIO_CACHE + 3 * BODY_AUDIO), ("caption", self.capacity[0]), ("reference", self.capacity[1])):
            if kind not in self.buffers_kv:
                self._bind(kind, count)
        if self.shared is None:
            self._scratch()
        return saved

    def _put_aside(self):
        """Keep a waiting speaker's RAM snapshots directly when another speaker takes over the same graph buffers."""
        saved = self._remap() if self.parked is not None else None
        if self.video is None:
            return
        if saved is None:
            saved = self._save(switching=True)
        elif "audio" not in saved:
            saved["audio"] = SavedKV(self.buffers_kv["audio"][:-1], self.audio_rows, "bf16", self.shared.scratch[0])
        kept = self.videos[self.video] or {}
        self.videos[self.video], self.video = {"cache": self.video_cache.save(kept.get("cache")), "saved": saved}, None

    def use(self, video):
        """Restore at the original addresses. Only directions displaced by another speaker without a RAM copy need encoding."""
        missing = set()
        if video is self.video:
            if self.parked is None:
                return missing
            saved = self._remap()
        else:
            self._put_aside()
            kept = self.videos[video]
            self.video_cache.restore(kept["cache"])
            saved = kept.pop("saved")
            self.video = video
            missing = {"caption", "reference"} - saved.keys()
            self.caption_rows = self.reference_rows = 0
        for kind, snapshot in saved.items():
            target = self.buffers_kv[kind]
            snapshot.restore(target, self.shared.scratch[0])
            setattr(self, kind + "_rows", snapshot.rows)
            if kind == "caption":
                target[:, :, snapshot.rows:].zero_()
        valid = self.shared.caption_valid
        valid[:self.caption_rows].fill_(True)
        valid[self.caption_rows:].fill_(False)
        return missing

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
        self.parked, self.buffers_kv = None, {}
        for block in self.vidu_blocks:
            attention = block.self_attention
            attention.state.audio_cache = attention.state.audio_kv = attention.state.next_audio = attention.state.caption_kv = attention.state.reference_kv = attention.state.shared = None
        if self.video_cache is not None and not self.video_cache.park():
            self.video_cache = None
        self.shared = None

    def project_audio(self, chunks):
        """One load of each audio block for a burst. Its cache is updated in time order. The video reads only the resulting
        current-chunk K/V, never the audio history. Copies outside the block graphs keep their input and output addresses stable."""
        runtime.ensure_loaded(self)
        active = self.shared.active
        xs = [self.a_embed(features.to(torch.bfloat16)) for features, _, _ in chunks]
        outputs = [ProjectedAudio() for _ in chunks]
        for block in self.audio_blocks:
            for i, (_, rows, tables) in enumerate(chunks):
                for target, source in zip((active.audio_table, active.audio_history_table, active.audio_write), tables):
                    target.copy_(source)
                xs[i] = block(xs[i], rows.audio, rows.audio_history, rows.captions)
                if self._interrupted():
                    return None
                outputs[i].layers.append(tuple(x[:rows.audio].clone() for x in block.state.next_audio))
        return outputs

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
        runs the audio stream. Returns their velocities (FP32), None when interrupted."""
        cache, states = self.video_cache, []
        for _, _, rows, audio, parity in items:
            self.reference_rows = rows.references
            if audio is None:
                continue
            self.audio_rows = min(AUDIO_CACHE, rows.audio_history + rows.audio)
            if isinstance(audio, ProjectedAudio):
                for block, pair in zip(self.audio_blocks, audio.layers):
                    for target, source in zip(block.state.next_audio, pair):
                        target[:rows.audio].copy_(source)
                continue
            self.shared.select(parity)
            a = self.a_embed(audio.to(torch.bfloat16))
            for block in self.audio_blocks:
                a = block(a, rows.audio, rows.audio_history, rows.captions)
                if self._interrupted():
                    return None
        for video, step, rows, audio, parity in items:
            # Keep the first-step decision out of the video graphs. For a single step, install the entire tower at once.
            # In a joint pass the preceding step must still see its original audio until that block has finished.
            install = None
            if audio is not None:
                pair = self.buffers_kv["audio"]
                current = pair[:, :, -2 * BODY_AUDIO:-BODY_AUDIO][:, :, :rows.audio]
                following = pair[:, :, -BODY_AUDIO:][:, :, :rows.audio]
                if states:
                    install = current, following
                else:
                    current.copy_(following)
            states.append([self.patch_embed(video.to(torch.bfloat16)), step, rows, install, parity])
        for index, block in enumerate(self.vidu_blocks):
            for state in states:
                x, step, rows, install, parity = state
                if install is not None:
                    install[0][index].copy_(install[1][index])
                cache.begin(self.shared.sets[parity].write)
                self.shared.select(parity)
                state[0] = block(x, rows.references, rows.history, rows.audio, rows.captions, cache.block(index))
                cache.commit(index)
            if self._interrupted():
                return None
        return [self.final_layer(x, step).float() for x, step, _, _, _ in states]
