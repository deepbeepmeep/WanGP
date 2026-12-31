# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Avatar Mini backbone: a causal DiT that animates a portrait from a driving audio, three latent frames (0.5 s) at a time. Each block
runs three streams: the caption (encoded once per caption), the chunk's audio tokens (attending to the audio of the cached chunks and to the
caption) and the video frames being denoised, which attend to the reference images, the cached frames (a sink of the first 4 frames, then a
rolling window of 15), themselves, the chunk's audio and the caption. Keys are cached normalized and unrotated and rotated at each chunk at
their positions in the cache (as released). Single GPU, attention through pay_attention; the AdaLN modulations of the distilled schedule are
stored precomputed in the WanGP checkpoint; q / k channels in the WanGP RoPE order (rotary.ROPE_ORDER)."""
import math
from contextlib import nullcontext
from functools import lru_cache
import weakref
from types import SimpleNamespace
from typing import NamedTuple

import psutil
import torch
from torch import nn

from mmgp import cuda_graphs, offload, runtime, transfer
from shared import attention_kit, kv_history
from shared.kernels import ops

from .editing_backbone import CaptionEmbedding, GatedMLP, ModulationTable, RMSNorm, attend, modulate, modulated, segment_, segment_table, table_rows
from .rotary import RotaryPhases, apply_rotary, split_half_table, temporal_rotary, video_rotary

TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)  # the distilled Euler schedule (t = 1 noise); x_modulation rows follow it
MOTION_JUMP = len(TIMESTEPS) + 2  # the optional second pair of modulation rows
UPPER_JUMP = MOTION_JUMP + 2  # optional prior-free portrait pair at the temporal residual scale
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
    return kv_history.record_shapes(rows, *shape, torch.bfloat16, precision)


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
        # Compressed history is read from the ring by attention. Keep only references,
        # live tokens and conditioning here. These planes also stage a full chunk's
        # packed write and a single idle cache transfer after attention has finished.
        if PADDED_CAPTION:
            # The masked pass reads the caption in place. Preserve enough room to
            # stage one idle caption plane, even for an unusually long direction.
            scratch_rows -= caption_rows
            audio_rows -= caption_rows
            if precision != "bf16":
                scratch_rows -= CACHE_FRAMES * frame_rows
            scratch_rows = max(scratch_rows, caption_rows)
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

    def tensors(self):
        return [*self.scratch, *self.sets[0].tensors(), *self.sets[1].tensors(), *self.active.tensors(), self.caption_valid]

    def select(self, parity):
        """The blocks read the StepSet of the chunk of this parity (a copy of a few MB)."""
        self.active.flat.copy_(self.sets[parity].flat)


class VideoCache:
    """Raw keys and values of every block. Packed caches contain only the retained frames,
    with FP16 scales per 32 channels. BF16 index_copy also needs a spare chunk for discarded passes.
    With MMGP's VRAM allocator they live in a state ring (mmgp.runtime.state_ring, resident="dynamic"): in VRAM as far as the model's VRAM
    allows, planned with its weights by its dynamic preload, in RAM beyond and fetched with the blocks' weights; otherwise on the GPU. A pass
    reads rows [0, history) and the pass that keeps the chunk writes its rows (write); the blocks receive their tensors as an argument (the
    list the ring rebinds: CUDA graphs adopt them), and commit() records the rows written once the block has run (outside its graph)."""
    def __init__(self, blocks, frame_rows, shape, device, precision="bf16"):
        self.cache_rows = CACHE_FRAMES * frame_rows
        self.rows = self.cache_rows + (BODY_FRAMES * frame_rows if precision == "bf16" else 0)
        self.precision, self.frame_rows, self.blocks = precision, frame_rows, len(blocks)
        self.shapes = cache_layout(self.rows, shape, precision) * 2
        self.ring = runtime.state_ring(blocks, "Vidu S3 Avatar Cache", resident="dynamic") if runtime.dynamic_state(blocks) else None
        self.handles = [None if self.ring is not None else [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in self.shapes] for _ in blocks]
        self.stored, self.written, self.write = set(), 0, None
        self.commit_guard = nullcontext()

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
        # A pose worker can record a new shape after the opening update.
        # The MMGP ring checks for graph recording across all threads.
        with self.commit_guard:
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


def caption_attention(q, keys, values, rows, caption_kv, caption_valid, packed_history=None):
    """Attend the live scratch rows and a borrowed caption, appended in scratch only for unpadded attention."""
    captions = len(caption_valid)
    ck, cv = caption_kv[0][:captions], caption_kv[1][:captions]
    if PADDED_CAPTION:
        return attention_kit.masked_suffix_attention(q, keys[:rows], values[:rows], ck, cv, caption_valid, owned=True,
                                                      packed_history=packed_history, borrowed_suffix=True)
    keys[rows:rows + captions], values[rows:rows + captions] = ck, cv
    return attend(q, keys[:rows + captions], values[:rows + captions])


@lru_cache(maxsize=None)
def pose_segment(head_dim, device):
    phases = temporal_rotary(1, 1, head_dim, device, mode="exp2")
    segment = segment_table(phases)
    if phases.cos.is_cuda:
        segment = segment._replace(cos=cuda_graphs.register_constant(segment.cos), sin=cuda_graphs.register_constant(segment.sin))
    return segment


class AvatarAttention(nn.Module):
    def __init__(self, hidden, heads, last, identities, dtype=torch.bfloat16):
        super().__init__()
        self.pose_delta = None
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

    def _project(self, x_list, projections):
        """Share a prepared input across a stream's projections, including KV-only final layers."""
        low = self.pose_delta.reduce_qkv(x_list[0]) if self.pose_delta is not None else None
        out = tuple(attention_kit.project_many(x_list, projections))
        if low is not None:
            self.pose_delta.add_qkv(low, out)
        return tuple(y.view(-1, self.heads, self.head_dim) for y in out)

    def _output(self, layer, x):
        out = layer(x)
        return out if self.pose_delta is None else self.pose_delta.output(x, out)

    def reference(self, r, table, ids):
        """r: the modulated reference tokens (the video stream's weights at t = 0), rotated at frame 0 and marked by their identity
        embeddings (ids: the reference of each token, 1..3) -> (output, keys and values)."""
        rq, rk, rv = self._project([r], (self.q_proj, self.k_proj, self.v_proj))
        if ids is None:  # Pose tokens follow the current video grid, then rotate into segment 1.
            for value, norm in ((rq, self.q_layernorm), (rk, self.k_layernorm)):
                ops.rounded_rms_rope_(value[None], table, norm)
                segment_(value, self.state.shared.pose_segment, out=value, low_precision=False)
                value.add_(self.r_embed.weight[0])
        else:
            rq, rk = rotate(self.q_layernorm(rq), table), rotate(self.k_layernorm(rk), table)
        if ids is not None and self.r_embed is not None:
            identity = self.r_embed(ids)[:, None]
            rq, rk = rq + identity, rk + identity
        return self._output(self.x_proj, attend(rq, rk, rv).flatten(1)), KV(rk, rv)

    def forward(self, x_list, references, history, audio_tokens, captions, cache, delta=None, scale=1.):
        """x_list: the modulated video tokens of the chunk. Its keys and values attend with those of the references, of the cached frames (history
        rows of this block's cache: its VideoCache tensors, rotated at their positions straight into the shared attention buffer), of the
        chunk's audio and of the caption; the chunk's raw keys and values go to the cache rows shared.video_write (a run starting at capacity
        discards the write, so one CUDA graph serves every step)."""
        shared, tables = self.state.shared, self.state.shared.active
        keys, values = shared.scratch
        tokens = x_list[0].shape[0]
        table = tables.video_table[:, :tokens]
        # The cache needs K before rotation and attention appends separate audio and caption
        # suffixes. Share the prepared input of all three projections before assembling it.
        projections = (self.q_proj, self.k_proj, self.v_proj)
        source = x_list[0] if delta is not None else None
        q, raw_key, v = self._project(x_list, projections)
        if delta is not None:
            delta.q_proj(source, q, scale)
            delta.k_proj(source, raw_key, scale)
            delta.v_proj(source, v, scale)
            source = None
        identity = self.r_embed.weight[0] if self.r_embed is not None else None
        ops.rounded_rms_rope_(q[None], table, self.q_layernorm, bias=identity)
        direct = bool(history and shared.packed and PADDED_CAPTION)
        start = 0 if direct else references
        if start:
            keys[:start], values[:start] = self.state.reference_kv[0][:start], self.state.reference_kv[1][:start]
        # History and live projections add identity after the rounded rotation.
        packed_history = None
        if direct:
            # The packer reads references and compressed history directly. Only
            # the live projections and audio need assembling in scratch.
            k, ks, v_data, vs = (part[None, :history] for part in cache[:4])
            prefix = attention_kit.KVPrefix(k, ks, None, v_data, vs, None)
            refs = (self.state.reference_kv[0][:references], self.state.reference_kv[1][:references]) if references else 0
            packed_history = (prefix, tables.history_table[:, :history], identity, refs)
        elif history and shared.packed:
            stop = start + history
            attention_kit.rotated_prefix_into(keys[None, start:stop], cache[0][None, :history], cache[1][None, :history],
                                              tables.history_table[:, :history], identity)
            attention_kit.dequantize_prefix_into(values[None, start:stop], cache[2][None, :history], cache[3][None, :history])
        elif history:
            ops.rounded_norm_rope_(keys[None, start:start + history], tables.history_table[:, :history], source=cache[0][None, :history], bias=identity)
            values[start:start + history] = cache[1][:history]
        current = start if packed_history is not None else start + history
        stop = current + tokens
        raw_key = ops.rounded_rms_rope_(raw_key[None], table, self.k_layernorm, bias=identity, rotated=keys[None, current:stop])[0]
        values[current:stop] = v
        kv = self.state.audio_kv
        keys[stop:stop + audio_tokens], values[stop:stop + audio_tokens] = kv[0][:audio_tokens], kv[1][:audio_tokens]
        attended = caption_attention(q, keys, values, stop + audio_tokens, self.state.caption_kv, shared.caption_valid[:captions], packed_history).flatten(1)
        out = self._output(self.x_proj, attended)
        if delta is not None:
            delta.x_proj(attended, out, scale)
        rows = tables.video_write[:tokens]
        if shared.packed:
            for source, (target_data, target_scales) in ((raw_key, cache[:2]), (v, cache[2:])):
                attention_kit.store_cache_run(source, target_data, target_scales, rows, shared.packed)
        else:
            cache[0].index_copy_(0, rows, raw_key)
            cache[1].index_copy_(0, rows, v)
        return out


class AvatarBlock(nn.Module):
    def __init__(self, hidden, heads, ffn, last, identities, dtype=torch.bfloat16, video_ffn=None):
        super().__init__()
        self.self_attention = AvatarAttention(hidden, heads, last, identities, dtype)
        self.x_mlp, self.a_mlp = GatedMLP(hidden, video_ffn or ffn, dtype), GatedMLP(hidden, ffn, dtype)
        self.c_mlp = None if last else GatedMLP(hidden, ffn, dtype)
        self.norm = RMSNorm(hidden, affine=False)
        # (scale, gate, mlp scale, mlp gate) of the video stream at each schedule time, of the audio and caption streams at t = 0
        self.x_modulation_offset = ModulationTable(len(TIMESTEPS), 4, hidden)
        self.a_modulation_offset = ModulationTable(4, hidden)
        self.c_modulation_offset = ModulationTable(4, hidden)

    @staticmethod
    def _stream(x, table, attention, mlp, *args, delta=None):
        """x updated in place by attention (given the modulated x and args) and mlp, with table's rows; returns attention's other outputs."""
        out, *rest = attention(modulate(x, table_rows(table, 0)), *args)
        if mlp is not None:
            modulate(out, table_rows(table, 1), residual=x)
            out = None
            rows = table_rows(table, 2)
            hidden = mlp(modulated(x, rows)) if delta is None else delta.mlp(mlp, modulate(x, rows))
            modulate(hidden, table_rows(table, 3), residual=x)
        return rest

    def reference(self, r, table, ids):
        attention = self.self_attention
        return r, self._stream(r, self.x_modulation_offset.rows(flat=True), attention.reference, self.x_mlp, table, ids, delta=attention.pose_delta)[0]

    # x is the only activation. The remaining tensor arguments are the writable video ring.
    cuda_graph_cache_inputs = slice(1, None)

    def cuda_graph_replay_state(self):
        state = self.self_attention.state
        return (*state.audio_kv, *state.caption_kv, *state.reference_kv)

    def cuda_graph_replay_key(self, x, references=0, history=0, audio_tokens=0, captions=0, cache=None, adapter_scale=0., *, reference_inputs=None, pose=False):
        attn = self.self_attention
        if reference_inputs is not None or type(self) is not AvatarBlock or type(attn) is not AvatarAttention:
            return None
        # PDD deltas are ordinary per-layer parameters. Their gain is a
        # launch scalar, so the base, motion and portrait passes stay distinct.
        return (attn.heads, attn.head_dim, attn.r_embed is not None, attn.q_layernorm.eps, attn.k_layernorm.eps,
                PADDED_CAPTION, bool(attn.state.shared.packed), adapter_scale, pose, attn.pose_delta is not None)

    def forward(self, x, references=0, history=0, audio_tokens=0, captions=0, cache=None, adapter_scale=0., *, reference_inputs=None, pose=False):
        if reference_inputs is not None:
            return self.reference(x, *reference_inputs)
        shared = self.self_attention.state.shared
        if pose:
            # Run the pose stream on the first visit to this block. Only its K/V survive
            # for later steps. The regular reference prefix and video history stay intact.
            _, pair = self.reference(shared.pose[:len(x)], shared.active.video_table[:, :len(x)], None)
            for target, source in zip(self.self_attention.state.reference_kv, pair):
                target[references - len(x):references].copy_(source)
            del pair, source
        table = tuple(rows.index_select(0, shared.active.step_rows) for rows in self.x_modulation_offset.rows(flat=True))
        delta = self.self_attention.pose_delta
        if adapter_scale:
            vx = self.self_attention([modulate(x, table_rows(table, 0))], references, history, audio_tokens, captions, cache, self.pdd, adapter_scale)
        elif delta is not None:
            vx = self.self_attention([modulate(x, table_rows(table, 0))], references, history, audio_tokens, captions, cache)
        else:
            vx = self.self_attention([modulated(x, table_rows(table, 0))], references, history, audio_tokens, captions, cache)
        modulate(vx, table_rows(table, 1), residual=x)
        vx = None
        if adapter_scale:
            modulate(self.pdd.mlp(self.x_mlp, modulate(x, table_rows(table, 2)), adapter_scale, pose=delta), table_rows(table, 3), residual=x)
        elif delta is not None:
            modulate(delta.mlp(self.x_mlp, modulate(x, table_rows(table, 2))), table_rows(table, 3), residual=x)
        else:
            modulate(self.x_mlp(modulated(x, table_rows(table, 2))), table_rows(table, 3), residual=x)
        return x


class ConditioningBlock(nn.Module):
    """Regroup a loaded block by stream without copying any weight. The checkpoint and the conversion tools keep their original names.
    The three streams share only the per-layer cache record, never a parameter or an offload hook."""
    def __init__(self, source, prefix):
        super().__init__()
        self.pose_delta = None
        attention = source.self_attention
        self.state = attention.state
        self.heads, self.head_dim = attention.heads, attention.head_dim
        for parent in (source, attention):
            for name, child in list(parent.named_children()):
                if name.startswith(prefix):
                    setattr(self, name, child)
                    delattr(parent, name)

    _project = AvatarAttention._project
    _output = AvatarAttention._output


class ProjectedAudio:
    """Rotated keys and values for a single chunk of a complete line, in block order."""
    def __init__(self):
        self.layers = []


class AudioBlock(ConditioningBlock):
    def cuda_graph_replay_state(self):
        state = self.state
        return (*state.audio_cache, *state.next_audio, *state.caption_kv)

    def cuda_graph_replay_key(self, audio, tokens, history, captions):
        if type(self) is not AudioBlock or self.a_mlp is None:
            return None
        return (self.heads, self.head_dim, self.a_q_layernorm.eps, self.a_k_layernorm.eps, PADDED_CAPTION, self.pose_delta is not None)

    def forward(self, audio, tokens, history, captions):
        AvatarBlock._stream(audio, self.a_modulation_offset.rows(), self.attend, self.a_mlp, tokens, history, captions, delta=self.pose_delta)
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
        layers = (self.a_k_proj, self.a_v_proj)
        raw_key, v, *query = self._project([a], layers if self.a_mlp is None else (*layers, self.a_q_proj))
        raw_key = ops.rounded_rms_rope_(raw_key[None], tables.audio_table[:, :tokens], self.a_k_layernorm, rotated=keys[None, history:stop])[0]
        values[history:stop] = v
        self.state.next_audio[0][:tokens], self.state.next_audio[1][:tokens] = keys[history:stop], v
        if self.a_mlp is None:
            return (None,)
        q = query.pop()
        ops.rounded_rms_rope_(q[None], tables.audio_table[:, :tokens], self.a_q_layernorm)
        out = self._output(self.a_proj, caption_attention(q, keys, values, stop, self.state.caption_kv, shared.caption_valid[:captions]).flatten(1))
        rows = tables.audio_write[:tokens]
        self.state.audio_cache[0].index_copy_(0, rows, raw_key)
        self.state.audio_cache[1].index_copy_(0, rows, v)
        return (out,)


class CaptionBlock(ConditioningBlock):
    def cuda_graph_replay_state(self):
        return tuple(self.state.caption_kv)

    def cuda_graph_replay_key(self, caption):
        if type(self) is not CaptionBlock or self.c_mlp is None:
            return None
        return (self.heads, self.head_dim, self.c_q_layernorm.eps, self.c_k_layernorm.eps, self.pose_delta is not None)

    def forward(self, caption):
        AvatarBlock._stream(caption, self.c_modulation_offset.rows(), self.attend, self.c_mlp, delta=self.pose_delta)
        return caption

    def attend(self, c):
        """c: the modulated caption tokens -> the caption output (None for the last block); its keys and values go to caption_kv."""
        layers = (self.c_k_proj, self.c_v_proj)
        ck, cv, *query = self._project([c], layers if self.c_proj is None else (*layers, self.c_q_proj))
        ck = self.c_k_layernorm(ck)
        self.state.caption_kv[0][:len(c)], self.state.caption_kv[1][:len(c)] = ck, cv
        if self.c_proj is None:
            return (None,)
        cq = self.c_q_layernorm(query.pop())
        return (self._output(self.c_proj, attend(cq, ck, cv).flatten(1)),)

    def __init__(self, source, prefix):
        super().__init__(source, prefix)
        if not hasattr(self, "c_proj"):  # last layer
            self.c_proj = self.c_mlp = None


class FinalLayer(nn.Module):
    def __init__(self, hidden, channels, dtype=torch.bfloat16):
        super().__init__()
        self.pdd_head = None
        self.motion_head = None
        self.upper_head = None
        self.linear = nn.Linear(hidden, channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)
        self.scale_offset = ModulationTable(len(TIMESTEPS), hidden)

    def forward(self, video, step):
        x = modulate(video, table_rows(self.scale_offset.rows(), step))
        head = self.pdd_head if step == len(TIMESTEPS) else None
        if step == MOTION_JUMP:
            head = self.motion_head
        elif step == UPPER_JUMP:
            head = self.upper_head
        if head is None:
            return self.linear(x)
        if offload.lora_active(self.linear):
            # Keep the original module name for MMGP. A base LoRA applies to
            # every interval, whose weights sum to one on the fused step.
            weight = head.weight - self.linear.weight
            bias = head.bias - self.linear.bias
            return self.linear(x) + torch.nn.functional.linear(x, weight, bias)
        return head(x)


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
        widths = config.get("video_ffn", [ffn] * depth)
        self.schedule = (3, 1) if config.get("video_steps") == 2 else (3, 2, 1)
        self.pdd_blocks = False
        self.temporal_jump = None
        self.motion_scale = None
        self.portrait_key_scale = 1.0
        self.changed_key_scale = None
        self.vidu_blocks = nn.ModuleList(AvatarBlock(hidden, heads, ffn, i == depth - 1, config["reference_embeddings"], dtype, widths[i]) for i in range(depth))
        for block in self.vidu_blocks:
            block._mm_graph_keys = 16  # allow changes of weight and state placement, including dynamic preload
        self.final_layer = FinalLayer(hidden, self.channels, dtype)
        self._interrupt_check = None
        self.shared = self.video_cache = None
        self.parked = None
        # videos made in turns (open_cache(video=...), use()): video -> its state put aside in RAM (None before it is), and the video whose
        # state the caches hold
        self.videos, self.video = {}, None
        self._projected_captions = {}

    def preprocess_loras(self, model_type, state_dict):
        from .avatar_lora import convert
        return convert(self, state_dict)

    def split_streams(self):
        """After loading, before MMGP profiling. Video runs each step, audio once, caption only on change."""
        self.audio_blocks = nn.ModuleList(AudioBlock(block, "a_") for block in self.vidu_blocks)
        self.caption_blocks = nn.ModuleList(CaptionBlock(block, "c_") for block in self.vidu_blocks)
        # No later block reads the final audio or caption residual. Video takes only their K and V.
        last = self.audio_blocks[-1]
        last.a_mlp = last.a_q_proj = last.a_q_layernorm = last.a_proj = None
        last = self.caption_blocks[-1]
        last.c_q_proj = last.c_q_layernorm = None
        # The portrait needs audio before video. Start placement there, while
        # the video tower retains first claim on the preload budget.
        runtime.prefer_towers(self, "vidu_blocks", "audio_blocks", "caption_blocks", startup="audio_blocks")
        runtime.next_block(self.a_embed[0], self.audio_blocks[0])
        runtime.next_block(self.audio_blocks[-1], self.patch_embed[0])
        runtime.next_block(self.patch_embed[0], self.vidu_blocks[0])
        runtime.next_block(self.vidu_blocks[-1], None)  # either audio or the patch embedding comes next

    def _interrupted(self):
        return self._interrupt_check is not None and self._interrupt_check()

    def install_distilled_step(self, delta, *, preserve_sink=True):
        """Append learned modulations for the jump to .75 and optionally for the last evaluation.
        The opening chunk can keep the original three rows. Check both sets before installing either."""
        if self.schedule != (3, 2, 1):
            raise ValueError("Step distillation requires the original three-step Avatar transformer")
        temporal = None
        motion_head = upper_head = None
        if "temporal.strength" in delta:
            from .avatar_pdd import TemporalJump
            if "heads.weight" not in delta or "late.final_delta" not in delta:
                raise ValueError("Expected a calibrated two-pass Avatar PDD adapter")
            delta = dict(delta)
            temporal = TemporalJump.load(delta)
        pdd = "heads.weight" in delta
        if pdd:
            from .avatar_pdd import prepare
            if not preserve_sink:
                raise ValueError("Avatar PDD requires the original opening")
            def prior_free(prefix):
                # All prior-free jumps share the temporal low-rank directions.
                data = {k[len(prefix):]: delta.pop(k) for k in list(delta) if k.startswith(prefix)}
                data, projection, extra_blocks, count = prepare(self, data)
                if count != 2 or extra_blocks:
                    raise ValueError("Expected two motion heads sharing the temporal PDD blocks")
                delta.update({prefix + k: v for k, v in data.items()})
                return projection
            if temporal is not None and "motion.heads.weight" in delta:
                motion_head = prior_free("motion.")
                if temporal.upper_motion is not None:
                    upper_head = prior_free("upper.")
            delta, head, blocks, passes = prepare(self, delta)
        tables = {f"vidu_blocks.{i}.delta": b.x_modulation_offset for i, b in enumerate(self.vidu_blocks)}
        tables["final_delta"] = self.final_layer.scale_offset
        dual = "late.final_delta" in delta
        sources = (("", 3), ("late.", 1)) if dual else (("", 3),)
        if motion_head is not None:
            sources += (("motion.", 3), ("motion.late.", 1))
        if upper_head is not None:
            sources += (("upper.", 3), ("upper.late.", 1))
        expected = {prefix + name for prefix, _ in sources for name in tables}
        scale = 1.0
        def read_scale(key, limit=1.):
            value = delta.get(key)
            if value is None or value.dtype != torch.float32 or value.shape != (1,) or not 0 < float(value.item()) <= limit:
                raise ValueError(f"Invalid Avatar {key}")
            expected.add(key)
            return float(value.item())
        if (dual or pdd) and "portrait_key_scale" in delta:
            scale = read_scale("portrait_key_scale")
        changed_scale = None
        if pdd and dual and scale < 1 and "changed_key_scale" in delta:
            changed_scale = read_scale("changed_key_scale")
        if motion_head is not None:
            motion_scale = read_scale("motion.scale", 8.)
            motion_gain = read_scale("motion.portrait_key_scale")
            threshold = read_scale("motion.threshold", 8.)
        if set(delta) != expected:
            raise ValueError("Invalid Avatar step checkpoint keys")
        for name, table in tables.items():
            for prefix, _ in sources:
                value = delta[prefix + name]
                if value.dtype != torch.float32 or value.shape != table.weight.shape[1:] or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid Avatar step tensor {prefix}{name}")
        for name, table in tables.items():
            rows = table.weight
            learned = [rows[i:i + 1] + delta[prefix + name] for prefix, i in sources]
            updated = torch.cat((rows if preserve_sink else rows[:-1], *learned))
            table.weight = nn.Parameter(updated, requires_grad=False)
            table.zero = torch.zeros_like(updated)
        first = len(TIMESTEPS) if preserve_sink else len(TIMESTEPS) - 1
        self.portrait_key_scale = scale
        self.changed_key_scale = changed_scale
        self.schedule = (first, first + 1 if dual else 1)
        self.temporal_jump = temporal
        if motion_head is not None:
            self.motion_scale = motion_scale
            self.motion_key_scale = motion_gain
            self.motion_threshold = threshold
            self.final_layer.motion_head = motion_head
            self.final_layer.upper_head = upper_head
        if pdd:
            self.final_layer.pdd_head = head
            self.pdd_blocks = bool(blocks)
            for block, delta_block in zip(self.vidu_blocks, blocks):
                block.pdd = delta_block
            if passes == 1:
                self.schedule = (first,)

    def attended_captions(self, rows):
        """The caption rows the blocks attend for a caption of rows tokens: the padded capacity with PADDED_CAPTION (one shape for every
        caption: one set of CUDA graphs), else the caption's own."""
        return self.capacity[0] if PADDED_CAPTION else rows

    def _caption_room(self, needed=0):
        # One pageable budget shared by the live speakers. Leave the last
        # 2 GiB alone and trim on access as memory pressure changes.
        room = min(256 << 20, max(0, psutil.virtual_memory().available - (2 << 30)) // 16)
        cache = self._projected_captions
        used = sum(saved.ram.nbytes for _, saved in cache.values())
        remaining = room - needed if needed <= room else room
        while cache and used > remaining:
            _, saved = cache.pop(next(iter(cache)))
            used -= saved.ram.nbytes
        return needed <= room

    def remember_caption(self, embedding):
        """Snapshot only a freshly projected caption, after publishing its first frames.
        Store the exact BF16 rows. Idle Q4/INT8 snapshots have a different contract."""
        target = self.buffers_kv["caption"]
        rows = self.caption_rows
        if not rows or rows != len(embedding) or not self._caption_room(target[:, :, :rows].nbytes):
            return
        try:
            saved = SavedKV(target, rows, "bf16", None)
        except (MemoryError, torch.OutOfMemoryError):
            return
        self._projected_captions[self.video, id(embedding)] = weakref.ref(embedding), saved

    def projected_caption(self, embedding):
        """A hit requires this live speaker and the exact encoder result kept by the timeline."""
        self._caption_room()
        key = self.video, id(embedding)
        found = self._projected_captions.pop(key, None)
        if found is not None and found[0]() is embedding and found[1].rows == len(embedding):
            self._projected_captions[key] = found
            return found[1]

    def encode_caption(self, caption, timing=None, *, projected=None):
        """caption [tokens, text dim]: its keys and values in every block (caption_kv); False when interrupted."""
        if timing is not None:
            timing.mark("backboneLoad")  # the MMGP entry hook has restored the base and any preloaded blocks
        self.caption_rows = len(caption) if projected is None else projected.rows
        valid = self.shared.caption_valid
        valid.copy_(torch.arange(len(valid), device=valid.device) < self.caption_rows)
        if projected is not None:
            # Write exactly the rows the caption tower would update, leaving
            # the same masked padding and graph addresses as a fresh forward.
            projected.restore(self.buffers_kv["caption"], None)
            return not self._interrupted()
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
            # The first reference can precede every video step. Enter the managed block
            # before reading its modulation rows, including with dynamic preload.
            tokens, kv = block(tokens, reference_inputs=(table, ids))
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
            shared = Shared(frame, reference_rows + (CACHE_FRAMES + BODY_FRAMES) * frame + BODY_AUDIO + caption_rows, AUDIO_CACHE + BODY_AUDIO + caption_rows,
                            shape, empty, self.video_cache.precision, caption_rows)
            if self.vidu_blocks[0].self_attention.pose_delta is not None:
                shared.pose = empty((BODY_FRAMES * frame, self.hidden), torch.bfloat16)
            return shared
        self.shared = state_tensors(self, "scratch", build, self._cache_device)
        if hasattr(self.shared, "pose"):
            self.shared.pose_segment = pose_segment(self.head_dim, self._cache_device)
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
        for key in list(self._projected_captions):
            if key[0] is video:
                del self._projected_captions[key]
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

    def forward(self, video, step, rows, audio=None, parity=0, prefix=None, pose=None):
        """One Euler step of the chunk's frames: video [tokens, channels] (FP32 or BF16) -> velocity (FP32). rows: the chunk's Rows; the cache
        rows its pass writes are set by prepare_step; audio: the chunk's audio features [tokens, 832] at its first step (its audio stream runs
        in this pass, its audio cache rows are written then: no later pass of the chunk reads the audio cache)."""
        velocities = self.forward_items([(video, step, rows, audio, parity)], prefix=prefix, pose=pose)
        return None if velocities is None else velocities[0]

    def forward_items(self, items, *, prefix=None, pose=None):
        """forward() of several steps [(video, step, rows, audio, parity)] of different chunks in one pass over the blocks (a joint pass across
        chunks: a chunk's last step, then the next chunk's first step, which reads the cache rows the first wrote in the same block): each
        block runs them in their order, as if they ran one after the other (the same calls in the same order for every block), its weights
        loaded once; each step reads its chunk's StepSet (parity), set by prepare_step and selected before each block call. At most one step
        runs the audio stream. Returns their velocities (FP32), None when interrupted."""
        cache, states = self.video_cache, []
        # A provisional first pass writes only spare rows. Resume a single pass at
        # a block boundary, with the same input to the remaining block graphs.
        resume = prefix is not None and prefix.hidden is not None
        if prefix is not None:
            assert len(items) == 1 and self.shared.sets[items[0][-1]].write is None
        # The blocks only read active. A single step shares its selection
        # across the audio tower and all video blocks, including graph replay.
        selected = None
        for _, _, rows, audio, parity in items:
            self.reference_rows = rows.references
            if audio is None:
                continue
            self.audio_rows = min(AUDIO_CACHE, rows.audio_history + rows.audio)
            if resume:
                continue
            if isinstance(audio, ProjectedAudio):
                for block, pair in zip(self.audio_blocks, audio.layers):
                    for target, source in zip(block.state.next_audio, pair):
                        target[:rows.audio].copy_(source)
                continue
            self.shared.select(parity)
            selected = parity
            a = self.a_embed(audio.to(torch.bfloat16))
            for block in self.audio_blocks:
                a = block(a, rows.audio, rows.audio_history, rows.captions)
                if self._interrupted():
                    return None
        if pose is not None:
            self.shared.pose[:len(pose)].copy_(self.patch_embed(pose))
        for video, step, rows, audio, parity in items:
            # Keep the first-step decision out of the video graphs. For a single step, install the entire tower at once.
            # In a joint pass the preceding step must still see its original audio until that block has finished.
            install = None
            if audio is not None and not resume:
                pair = self.buffers_kv["audio"]
                current = pair[:, :, -2 * BODY_AUDIO:-BODY_AUDIO][:, :, :rows.audio]
                following = pair[:, :, -BODY_AUDIO:][:, :, :rows.audio]
                if states:
                    install = current, following
                else:
                    current.copy_(following)
            x = prefix.hidden if resume else self.patch_embed(video.to(torch.bfloat16))
            states.append([x, step, rows, install, parity])
        # A step with no retained video rows always continues with the next
        # denoising step. This also covers the second half of a joint pass.
        # Leave MMGP in charge of the transfer, residency and the read source.
        again = self.shared.sets[states[-1][-1]].write is None
        runtime.next_block(self.vidu_blocks[-1], self.patch_embed[0] if again else None)
        # A joint pass has only one writer. Its second step reads the updated
        # rows on this same slot and writes only to scratch. Publish the rows
        # to RAM after both calls so the second fetch needn't wait on DMA.
        joint = len(states) == 2 and again
        if joint:
            cache.begin(self.shared.sets[states[0][-1]].write)
        for index, block in enumerate(self.vidu_blocks):
            if resume and index < prefix.blocks:
                continue
            if prefix is not None and prefix.stopping is not None and prefix.stopping():
                prefix.hidden = states[0][0].clone()
                prefix.blocks = index
                return None
            for state in states:
                x, step, rows, install, parity = state
                if install is not None:
                    install[0][index].copy_(install[1][index])
                if not joint:
                    cache.begin(self.shared.sets[parity].write)
                if parity != selected:
                    self.shared.select(parity)
                    selected = parity
                if self.pdd_blocks and (step in (len(TIMESTEPS), UPPER_JUMP) or step == MOTION_JUMP and self.motion_scale is not None):
                    gain = self.motion_scale if step == MOTION_JUMP else 1.
                    state[0] = block(x, rows.references, rows.history, rows.audio, rows.captions, cache.block(index), gain, pose=pose is not None)
                elif pose is not None:
                    state[0] = block(x, rows.references, rows.history, rows.audio, rows.captions, cache.block(index), pose=True)
                else:
                    state[0] = block(x, rows.references, rows.history, rows.audio, rows.captions, cache.block(index))
                if not joint:
                    cache.commit(index)
            if joint:
                cache.commit(index)
            if self._interrupted():
                return None
        return [self.final_layer(x, step).float() for x, step, _, _, _ in states]
