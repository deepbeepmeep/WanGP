# Adapted from Vidu S3 (https://github.com/shengshu-ai/Vidu-S3), Copyright (c) 2026 Shengshu Vidu S team, Vidu S3 Community Model License Agreement (see models/vidu_s3/LICENSE)
# Copyright (c) 2026 DeepBeepMeep - modifications and additions for WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Vidu S3 Editing Mini backbone: a causal DiT that edits a video one latent frame at a time. Each new frame's tokens attend to the edited
frames kept in a KV cache (the first one as a fixed sink, then a rolling window), to the reference images and the caption (encoded once by
prefill), and to the source frame's own tokens, which run through the same layers at t = 0. Single GPU, PyTorch attention through
pay_attention; the AdaLN modulations of the distilled schedule are stored precomputed in the WanGP checkpoint."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from mmgp import cuda_graphs, offload, runtime

from shared import attention_kit, kv_history
from shared.attention import pay_attention
from shared.kernels import ops, row_statistics, sage2_sm120, token_mean
from .rotary import ROPE_ORDER, RotaryPhases, _layout, apply_rotary, split_half_table, video_rotary

try:
    from . import rotary_triton
except ImportError:
    rotary_triton = None

TIMESTEPS = (0.0, 0.75, 1.0)  # the distilled Euler schedule (t = 1 noise); x_modulation rows follow it


class Chunk(NamedTuple):
    """What the blocks need to know of the chunk being edited (CUDA graph arguments: tables, index rows and ints)."""
    video: torch.Tensor  # split-half table of the frame being edited (and of its source frame), at its position in the cache
    window: torch.Tensor  # split-half table of the window slots' frames at their positions in this chunk, None without window frame
    source_segment: object  # segment rotation of the source frame's tokens
    frames: int  # frames in the cache (the sink, then up to WINDOW_FRAMES)
    rotate_step: int  # the step at which the window keys are rotated into place (the chunk's first)
    write: object  # where the frame's keys and values go at the last step: "sink", (window key rows, value rows), or None
    stale: tuple = None  # with a full cache: the rows changed since the previous attention (shared.kernels.row_statistics ranges) of the
    # keys and of the values at the chunk's first step, and of both at its last step: the quantizers' statistics of the others are kept


WINDOW_FRAMES = 6  # the rolling window of the KV cache, after the sink frame
# The caption padded to a multiple of CAPTION_BUCKET tokens, its rows after the window's, attended in a pass of its own with a key mask and
# merged with the rest of the attention by their log-sum-exp (attention_kit.masked_suffix_attention): the blocks' CUDA graphs then serve
# every caption up to that size (kept from one edit to the next). False: the caption after the reference images, attended unpadded with the
# rest (a graph per caption length).
PADDED_CAPTION = True
CAPTION_BUCKET = 256


class EditCache:
    """The KV cache of every block: keys and values of the rows [references | caption | frame edited | its source frame | sink frame | window
    slots], and the window frames' raw keys (normalized, unrotated: their positions change at each chunk). With MMGP's VRAM allocator each
    lives in a state ring (mmgp.runtime.state_ring, resident="dynamic"): in VRAM as far as the model's VRAM allows, planned with its weights
    by its dynamic preload, in RAM beyond and fetched with the blocks' weights; otherwise on the GPU (registered as the graphs' state). The
    blocks receive their tensors as an argument (the lists the rings rebind: CUDA graphs adopt them) and commit() records the rows a pass
    wrote once the block has run (outside its graph). Rows a pass rewrites before reading them are never fetched: the rotated window keys
    (with rings, rotated from the raw keys at every pass instead of once per chunk: the same keys) and the frame edited's values.
    q8: INT8 records of the sink and window frames (per token, head and 32 channels, FP16 scales: half their memory), which each pass
    dequantizes into 16-bit buffers shared by the blocks (scratch: the keys and values its attention reads), the rows it keeps quantized back
    into them; the prefix (reference images, caption) and the source frame in a 16-bit record of their own (rows [0, sink)), copied there:
    the edited frame copies its unedited parts from its source frame, and an INT8 source frame undid the edit (a red gown kept black)."""
    def __init__(self, blocks, prefix, frame, shape, device, q8=False, caption=0):
        main = prefix + (3 + WINDOW_FRAMES) * frame
        rows = main + caption  # caption: the padded caption's rows after the window's (PADDED_CAPTION), in a 16-bit record with q8
        self.prefix, self.frame, self.q8, self.blocks, self.rows, self.main, self.caption = prefix, frame, q8, len(blocks), rows, main, caption
        self.source_rows, self.sink_rows, self.window_rows = prefix + frame, prefix + 2 * frame, prefix + 3 * frame
        sizes = (("Keys", main if q8 else rows), ("Values", main if q8 else rows), ("Window Keys", WINDOW_FRAMES * frame)) + ((("Prefix", self.sink_rows + caption),) if q8 else ())
        dynamic = runtime.dynamic_state(blocks)
        self.rings = [runtime.state_ring(blocks, f"Vidu S3 Edit Cache {name}", resident="dynamic") if dynamic else None for name, _ in sizes]
        def record(size):
            return kv_history.record_shapes(size, *shape, torch.bfloat16, "int8" if q8 else "bf16")
        self.shapes = [record(size) for _, size in sizes[:3]] + [[((size, *shape), torch.bfloat16)] * 2 for _, size in sizes[3:]]
        # q8: the keys and values the attention reads, and a frame's rows quantized before they go to their window slot (set by the backbone:
        # graph state kept between videos)
        self.scratch_shapes = [] if not q8 else [((rows, *shape), torch.bfloat16)] * 2 + record(frame)
        self.scratch = ()
        self.handles = [[None if ring is not None else [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in shapes] for _ in blocks]
                        for ring, shapes in zip(self.rings, self.shapes)]
        self.skips = (slice(self.window_rows, main), slice(prefix, self.source_rows), None, slice(prefix, self.source_rows))
        self.stored, self.ends = [set() for _ in sizes], [0] * len(sizes)
        self.writes, self.slot = [], None

    @property
    def rotate_always(self):
        return self.rings[0] is not None or self.q8

    def state(self):
        """The tensors to register as the state of the blocks' CUDA graphs: those of a cache without rings (read in place, never copied)."""
        return [tensor for handles, ring in zip(self.handles, self.rings) if ring is None for block in handles for tensor in block]

    def begin(self, writes):
        """A pass starts: writes, [(tensor index (0 keys, 1 values, 2 window keys), rows)] it keeps."""
        self.writes = writes
        for kind, rows in writes:
            self.ends[kind] = max(self.ends[kind], rows.stop)

    def block(self, index):
        """The lists of block index's tensors (keys, values, window keys) for this pass, and whether its window keys are rotated at every
        pass."""
        for kind, ring in enumerate(self.rings):
            if ring is not None and index not in self.stored[kind]:  # not stored yet: the tensors its state is computed in
                self.handles[kind][index] = ring.reserve(index, self.shapes[kind])
        return self.handles[0][index], self.handles[1][index], self.handles[2][index], self.rotate_always, self.scratch, self.handles[3][index] if self.q8 else ()

    def commit(self, index):
        """Block index ran: the rows its pass wrote reach their records."""
        for kind, rows in self.writes:
            ring = self.rings[kind]
            if ring is None:
                continue
            if index in self.stored[kind]:
                ring.update(index, rows, skip=self.skips[kind])
            else:
                ring.store(index, self.handles[kind][index], current=True, rows=slice(0, self.ends[kind]), skip=self.skips[kind])
                self.stored[kind].add(index)

    def park(self):
        """The end of an edit, the cache kept for the next one (the same layout): the rings parked (their VRAM given back, their tensors and the
        CUDA graphs that adopted them kept). False without rings: released."""
        if self.rings[0] is None:
            self.release()
            return False
        for ring in self.rings:
            ring.park()
        self.handles = [[None] * self.blocks for _ in self.handles]
        self.stored, self.ends, self.writes = [set() for _ in self.stored], [0] * len(self.ends), []
        return True

    def release(self):
        for ring in self.rings:
            if ring is not None:
                ring.release()
        self.handles = [[] for _ in self.handles]


def attend(q, k, v):
    """q [Lq, heads, dim], k / v [Lk, heads, dim] -> [Lq, heads, dim]."""
    qkv = [q[None], k[None], v[None]]
    return pay_attention(qkv)[0]


class ModulationTable(nn.Module):
    """Modulation rows (scales and gates, multipliers) stored as FP32 multiplier - 1, the form ops.rms_norm_modulate reads (1 + scale),
    with zero shifts; kept in FP32 by MMGP (_lock_dtype)."""
    _lock_dtype = torch.float32

    def __init__(self, *shape):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(*shape, dtype=torch.float32), requires_grad=False)
        self.register_buffer("zero", torch.zeros(*shape, dtype=torch.float32), persistent=False)

    def rows(self, flat=False):
        """(shifts, scales - 1), as stored or flattened to (rows, dim)."""
        return (self.zero.flatten(0, -2), self.weight.flatten(0, -2)) if flat else (self.zero, self.weight)


def modulate(x, rows, span=0, residual=None):
    """BF16 weightless RMSNorm (eps 1e-6) of x (tokens, dim) times modulation rows, in FP32 rounded once. rows: (shifts, scales - 1), FP32
    (segments, dim) views (ModulationTable.rows), segment s applying to the tokens [s * span, (s + 1) * span) (span 0: one segment for all).
    Added to residual in place when given (one more rounding, as residual + modulated). One Triton pass where it runs."""
    shift, scale = rows
    span = span or x.shape[0]
    if ops.rms_norm_modulate_supported(x, shift, scale):
        if residual is not None:  # the sum in the same pass
            return ops.rms_norm_modulate(x, 1e-6, x.shape[0], 0, shift, scale, span, residual=residual)
        out = ops.rms_norm_modulate(x, 1e-6, x.shape[0], 0, shift, scale, span)
    else:
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
        for segment in range(scale.shape[0]):
            value[segment * span:(segment + 1) * span] *= 1 + scale[segment]
        out = value.to(x.dtype)
    return out if residual is None else residual.add_(out)


def modulated(x, rows, span=0):
    """modulate(x, rows, span) for an input that only linears read (an FFN, an attention's projections): an mmgp RowSource whose weight formats make their
    prepared inputs from x in one pass, bit for bit those of the modulated rows (ops.rms_norm_modulate_source: WGPKernels' INT8 / NVFP4), else the tensor."""
    shift, scale = rows
    source = ops.rms_norm_modulate_source(x, 1e-6, shift, scale, span or x.shape[0])
    return modulate(x, rows, span) if source is None else source


def table_rows(tables, row, count=1):
    """The (shifts, scales) views of rows row .. row + count of (steps * 4, dim) tables."""
    return tuple(table[row:row + count] for table in tables)


def pair_rows(tables, first, second):
    """The (shifts, scales) of two rows of (steps * 4, dim) tables, (2, dim) each: modulate's segments for two spans of tokens."""
    return tuple(torch.cat((table[first:first + 1], table[second:second + 1])) for table in tables)


class RMSNorm(nn.Module):
    eps = 1e-6

    def __init__(self, width, affine=True, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=dtype)) if affine else None

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), None if self.weight is None else self.weight.float(), eps=1e-6).to(x.dtype)


class GatedMLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=torch.bfloat16):
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden, 2 * ffn, bias=False, dtype=dtype)
        self.linear_fc2 = nn.Linear(ffn, hidden, bias=False, dtype=dtype)

    def forward(self, x):
        """fc2(silu(gate) * up) of x (rows, dim; or an mmgp RowSource: modulated()), fc1 rows gate | up: ops.mlp (chunked, the activation fused into fc2's
        INT8 / NVFP4 producer), x consumed."""
        return ops.mlp([x], self.linear_fc1, self.linear_fc2, "swiglu")


def norm_rope_(x, norm, table):
    """x (tokens, heads, head_dim) normalized per head and rotated (split-half, WanGP channel order) in place: one Triton pass in FP32 rounded
    once where it runs. table: the split-half table of video_tables (the PyTorch path reads its cosines and sines in place)."""
    if ops.norm_rope_once_(x[None], norm.weight, norm.eps, table) is None:
        x.copy_(apply_rotary(norm(x), RotaryPhases(table[0, :, 0, :, 0], table[0, :, 0, :, 1], (x.shape[-1],))))
    return x


def video_tables(grids, start, head_dim, device, pinned=False):
    """(phases, split-half table) of video_rotary grids in the WanGP channel order ("pow" frequencies)."""
    phases = video_rotary(grids, start, head_dim, device, mode="pow", pinned=pinned)
    return RotaryPhases(phases.cos, phases.sin, (head_dim,)), split_half_table(phases)


class Segment(NamedTuple):
    """A segment rotation (one table row for all tokens) and, for its Triton pass, the cosine and signed sine of each channel's pair in
    the WanGP channel order (FP32, made once per table: segment_table)."""
    phases: RotaryPhases
    cos: torch.Tensor
    sin: torch.Tensor


def segment_table(phases):
    _, sign, column = _layout(phases.widths, phases.cos.device, ROPE_ORDER)
    return Segment(phases, phases.cos.float()[0].index_select(0, column).contiguous(), phases.sin.float()[0].index_select(0, column).mul_(sign).contiguous())


def segment_(x, segment, out=None, *, low_precision=True):
    """The segment rotation of source and reference tokens x (the released channel order's halves, rounded as released) written into out
    (a new tensor when None, or x itself): one Triton pass where it runs, bit-identical to the PyTorch path."""
    out = torch.empty_like(x) if out is None else out
    if rotary_triton is not None and x.is_cuda and x.shape[-1] == 128:
        return rotary_triton.segment_rope(x, out, segment.cos, segment.sin, _layout(segment.phases.widths, x.device, ROPE_ORDER)[0], low_precision)
    return out.copy_(apply_rotary(x, segment.phases, low_precision=low_precision, order=ROPE_ORDER))


class EditingAttention(nn.Module):
    """The attention of a block. Its keys and values live in a KV cache made by the backbone for each edit (an EditCache, whose tensors it receives):
    rows [references | caption | frame edited | its source frame | sink frame | window slots]; the window's keys are kept normalized and
    unrotated (raw), their positions change at each chunk, and are rotated into place once per chunk."""
    def __init__(self, hidden, heads, last, dtype=torch.bfloat16):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(hidden, hidden, bias=False, dtype=dtype) for _ in range(3))
        self.c_q_proj, self.c_k_proj, self.c_v_proj = (nn.Linear(hidden, hidden, bias=False, dtype=dtype) for _ in range(3))
        self.x_proj = nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False, dtype=dtype)
        self.q_layernorm, self.k_layernorm = RMSNorm(self.head_dim, dtype=dtype), RMSNorm(self.head_dim, dtype=dtype)
        self.c_q_layernorm, self.c_k_layernorm = RMSNorm(self.head_dim, dtype=dtype), RMSNorm(self.head_dim, dtype=dtype)
        # the cache layout (reference rows, prefix rows, frame rows, the caption's first row, the padded caption's rows: 0 unpadded, the
        # caption then in the prefix); its tensors: an EditCache, a block argument
        self.layout = None
        self.caption_valid = None  # PADDED_CAPTION: the caption's rows of its padded rows (graph state)
        self.statistics = None  # the attention quantizers' partials of the full cache's keys and values (row_statistics), kept between calls

    def _heads(self, projection, x):
        """projection(x) as (tokens, heads, head_dim), x rows or their input prepared for q / k / v (_inputs)."""
        y = projection(x) if isinstance(x, torch.Tensor) else offload.linear_rows(projection, x, 0, projection.out_features)
        return y.view(-1, self.heads, self.head_dim)

    def _heads_into(self, projection, x, rows):
        """projection(x) written into the cache rows (tokens, heads, head_dim) where its weight format writes to a given output, else copied there."""
        if not isinstance(x, torch.Tensor):
            offload.linear_rows(projection, x, 0, projection.out_features, out=rows.view(len(rows), -1))
        elif ops.can_linear(projection, x):
            ops.linear(projection, [x], out=rows.view(len(x), -1))
        else:
            rows.copy_(self._heads(projection, x))
        return rows

    def _inputs(self, x, start, stop):
        """Prepare this stream's rows once, keeping the fused normalization path for a RowSource."""
        projections = (self.q_proj, self.k_proj, self.v_proj)
        if isinstance(x, torch.Tensor):
            return attention_kit.projection_input([x[start:stop]], projections)
        return offload.prepare_rows(x, start, stop, projections)

    def prefill(self, reference, caption, reference_rope, reference_segment, cache):
        (references, prefix, frame, caption_at, capacity), scratch = self.layout, cache[4]
        keys, values = scratch[:2] if scratch else (cache[0][0], cache[1][0])
        reference = attention_kit.projection_input([reference], (self.k_proj, self.v_proj, self.q_proj))
        segment_(norm_rope_(self._heads(self.k_proj, reference), self.k_layernorm, reference_rope), reference_segment, keys[:references])
        values[:references] = self._heads(self.v_proj, reference)
        text = slice(caption_at, caption_at + len(caption))  # after the reference images, or after the window (padded)
        projections = (self.c_k_proj, self.c_v_proj)
        caption = attention_kit.projection_input([caption], projections if self.c_proj is None else (*projections, self.c_q_proj))
        keys[text] = self.c_k_layernorm(self._heads(self.c_k_proj, caption))
        values[text] = self._heads(self.c_v_proj, caption)
        if scratch:  # the prefix's own 16-bit record (with the padded caption after its source frame's rows)
            cache[5][0][:prefix], cache[5][1][:prefix] = keys[:prefix], values[:prefix]
            if capacity:
                sink = prefix + 2 * frame
                cache[5][0][sink:sink + capacity], cache[5][1][sink:sink + capacity] = keys[caption_at:caption_at + capacity], values[caption_at:caption_at + capacity]
        rq = segment_(norm_rope_(self._heads(self.q_proj, reference), self.q_layernorm, reference_rope), reference_segment)
        if capacity:  # the reference images' and the caption's rows, in the order of the unpadded layout
            reference_out = self.x_proj(attend(rq, torch.cat((keys[:references], keys[text])), torch.cat((values[:references], values[text]))).flatten(1))
        else:
            reference_out = self.x_proj(attend(rq, keys[:prefix], values[:prefix]).flatten(1))
        if self.c_proj is None:
            return reference_out, None
        cq = self.c_q_layernorm(self._heads(self.c_q_proj, caption))
        return reference_out, self.c_proj(attend(cq, keys[text], values[text]).flatten(1))

    def _attend_all(self, q, keys, values, active, owned):
        """The frame edited's attention over the cache rows [0, active), and over the padded caption in a pass of its own with its key mask
        (PADDED_CAPTION; owned: keys are the shared buffers of an INT8 cache, which the smoothing may change)."""
        _, _, _, caption_at, capacity = self.layout
        if capacity:
            text = slice(caption_at, caption_at + capacity)
            return attention_kit.masked_suffix_attention(q, keys[:active], values[:active], keys[text], values[text], self.caption_valid, owned=owned)
        return attend(q, keys[:active], values[:active])

    def forward(self, x, rows, step, chunk, cache):
        """x: the modulated rows of the frame being edited (rows of them), followed at the chunk's first step by those of its source frame,
        whose keys and values then go to the cache (at the next steps they are already there: the source stream, at t = 0 and attending only
        to itself, computes the same values at every step). Each frame's rows are projected apart (the INT8 GEMM's launch configuration,
        hence its FP32 accumulation order, follows the row count), their keys and values straight into their cache rows (cache: the
        block's EditCache tensors, and whether the window keys are rotated at every step)."""
        records, rotate_always, scratch = cache[:3], cache[3], cache[4]
        _, prefix, frame, caption_at, capacity = self.layout
        source_rows, sink_rows, window_rows = prefix + frame, prefix + 2 * frame, prefix + 3 * frame
        write = chunk.write if step == 1 else None
        active = sink_rows + chunk.frames * frame
        if scratch:  # INT8 records: the rows read from them dequantized into the shared buffers (the window keys from their raw keys, below)
            keys, values, raw = scratch[0], scratch[1], None
            keys[:prefix], values[:prefix] = cache[5][0][:prefix], cache[5][1][:prefix]
            if capacity:  # the padded caption, after the window's rows
                keys[caption_at:caption_at + capacity] = cache[5][0][sink_rows:sink_rows + capacity]
                values[caption_at:caption_at + capacity] = cache[5][1][sink_rows:sink_rows + capacity]
            if x.shape[0] <= rows:  # the source frame's rows, computed by the chunk's first step
                keys[source_rows:sink_rows], values[source_rows:sink_rows] = cache[5][0][source_rows:sink_rows], cache[5][1][source_rows:sink_rows]
            loads = []
            for target, record, spans in ((keys, records[0], loads + [(sink_rows, min(active, window_rows))]), (values, records[1], loads + [(sink_rows, active)])):
                for start, stop in spans:
                    if stop > start:
                        attention_kit.dequantize_q8_into(target[None, start:stop], record[0][None, start:stop], record[1][None, start:stop])
        else:
            (keys,), (values,), (raw,) = records
        target, source = self._inputs(x, 0, rows), (self._inputs(x, rows, x.shape[0]) if x.shape[0] > rows else None)
        xq = self._heads(self.q_proj, target)
        xk = self._heads_into(self.k_proj, target, keys[prefix:source_rows])
        if isinstance(write, tuple):  # also written to a window slot (index_copy_ refuses a source that is a view of its target)
            xv = self._heads(self.v_proj, target)
            values[prefix:source_rows] = xv
        else:
            xv = self._heads_into(self.v_proj, target, values[prefix:source_rows])
        raw_key = self.k_layernorm(xk) if isinstance(write, tuple) else None  # a window frame's normalized, unrotated keys
        norm_rope_(xq, self.q_layernorm, chunk.video)
        norm_rope_(xk, self.k_layernorm, chunk.video)
        source_out = None
        if source is not None:  # the chunk's first step (never a writing step)
            source_keys = self._heads_into(self.k_proj, source, keys[source_rows:sink_rows])
            segment_(norm_rope_(source_keys, self.k_layernorm, chunk.video), chunk.source_segment, source_keys)  # in place
            self._heads_into(self.v_proj, source, values[source_rows:sink_rows])
            if scratch:  # kept in the 16-bit record, read back from it at the next step
                cache[5][0][source_rows:sink_rows], cache[5][1][source_rows:sink_rows] = keys[source_rows:sink_rows], values[source_rows:sink_rows]
            nq = segment_(norm_rope_(self._heads(self.q_proj, source), self.q_layernorm, chunk.video), chunk.source_segment)
            source_out = self.x_proj(attend(nq, source_keys, values[source_rows:sink_rows]).flatten(1))
            nq = None
        if (step == chunk.rotate_step or rotate_always) and chunk.window is not None:
            count = chunk.window.shape[1]
            if scratch:
                window = keys[None, window_rows:window_rows + count]
                # Unpack and rotate with the same intermediate BF16 rounding,
                # without writing and reading the whole window a second time.
                attention_kit.rotated_prefix_into(window, records[2][0][None, :count], records[2][1][None, :count], chunk.window)
            else:
                ops.rounded_norm_rope_(keys[None, window_rows:window_rows + count], chunk.window, source=raw[None, :count])
        if chunk.stale is not None and self.statistics is not None:  # a full cache: the statistics of the unchanged rows kept
            key_rows, value_rows = (chunk.stale[0], chunk.stale[1]) if step == chunk.rotate_step else (chunk.stale[2], chunk.stale[2])
            with row_statistics.reuse(row_statistics.Rows(keys[:active][None], self.statistics[0], key_rows),  # the views attend() makes
                                      row_statistics.Rows(values[:active][None], self.statistics[1], value_rows)):
                target_out = self.x_proj(self._attend_all(xq, keys, values, active, bool(scratch)).flatten(1))
        else:
            target_out = self.x_proj(self._attend_all(xq, keys, values, active, bool(scratch)).flatten(1))
        if scratch:  # the rows kept, quantized into the INT8 records
            quantize = lambda x, record, start: attention_kit.quantize_q8_into(x[None], record[0][None, start:start + len(x)], record[1][None, start:start + len(x)])
            if write == "sink":
                quantize(keys[prefix:source_rows], records[0], sink_rows)
                quantize(xv, records[1], sink_rows)
            elif write is not None:
                data, scales = scratch[2:]
                for x, record, rows_of in ((raw_key, records[2], write[0]), (xv, records[1], write[1])):
                    attention_kit.quantize_q8_into(x[None], data[None], scales[None])
                    record[0].index_copy_(0, rows_of, data)
                    record[1].index_copy_(0, rows_of, scales)
        elif write == "sink":  # the first frame, kept rotated at its fixed position
            keys[sink_rows:window_rows], values[sink_rows:window_rows] = keys[prefix:source_rows], xv
        elif write is not None:
            key_rows, value_rows = write
            raw.index_copy_(0, key_rows, raw_key)
            values.index_copy_(0, value_rows, xv)
        return target_out, source_out


class EditingBlock(nn.Module):
    # Two steps per history length, including the empty history and a
    # second set of full-window tables for paired file edits.
    _mm_graph_keys = (len(TIMESTEPS) - 1) * (WINDOW_FRAMES + 3)
    cuda_graph_cache_inputs = slice(1, None)

    def cuda_graph_replay_state(self):
        return self.self_attention.statistics or ()

    def cuda_graph_replay_key(self, x, rows, step, chunk, cache):
        attn = self.self_attention
        if type(self) is not EditingBlock or type(attn) is not EditingAttention:
            return None
        return (attn.heads, attn.head_dim, attn.q_layernorm.eps, attn.k_layernorm.eps, attn.layout, PADDED_CAPTION,
                rows, step, chunk.frames, chunk.rotate_step, bool(cache[4]), attn.statistics is not None)

    def __init__(self, hidden, heads, ffn, last, dtype=torch.bfloat16):
        super().__init__()
        self.self_attention = EditingAttention(hidden, heads, last, dtype)
        self.x_mlp = GatedMLP(hidden, ffn, dtype)
        self.c_mlp = None if last else GatedMLP(hidden, ffn, dtype)
        self.norm = RMSNorm(hidden, affine=False)
        # (scale, gate, mlp scale, mlp gate) of the video stream at each schedule time, of the caption stream at t = 0
        self.x_modulation_offset = ModulationTable(len(TIMESTEPS), 4, hidden)
        self.c_modulation_offset = ModulationTable(4, hidden)

    def prefill(self, reference, caption, reference_rope, reference_segment, cache):
        x_table, c_table = self.tables()  # rows (scale, gate, mlp scale, mlp gate) per schedule time
        rx, cx = self.self_attention.prefill(modulate(reference, table_rows(x_table, 0)), modulate(caption, table_rows(c_table, 0)), reference_rope, reference_segment, cache)
        modulate(rx, table_rows(x_table, 1), residual=reference)
        modulate(self.x_mlp(modulated(reference, table_rows(x_table, 2))), table_rows(x_table, 3), residual=reference)
        if self.c_mlp is not None:
            modulate(cx, table_rows(c_table, 1), residual=caption)
            modulate(self.c_mlp(modulated(caption, table_rows(c_table, 2))), table_rows(c_table, 3), residual=caption)
        return reference, caption

    def tables(self):
        """FP32 (shifts, scales - 1) of the video stream ((steps * 4, dim) rows) and of the caption stream (4 rows)."""
        return self.x_modulation_offset.rows(flat=True), self.c_modulation_offset.rows()

    def forward(self, x, rows, step, chunk, cache):
        """x: the rows of the frame being edited, followed at the chunk's first step by those of its source frame (rows each), updated in
        place; both frames' rows modulated together (segments: the target rows at the step's time, the source rows at t = 0); cache: the
        block's EditCache tensors."""
        table, t = self.tables()[0], 4 * step  # source rows at t = 0 (rows 0..3), target rows at the step's time
        both = len(x) > rows
        rows_of = (lambda k: pair_rows(table, t + k, k)) if both else (lambda k: table_rows(table, t + k))
        span = rows if both else 0
        vx, nx = self.self_attention(modulated(x, rows_of(0), span), rows, step, chunk, cache)
        modulate(vx, table_rows(table, t + 1), residual=x[:rows])
        if nx is not None:
            modulate(nx, table_rows(table, 1), residual=x[rows:])
        vx = nx = None
        modulate(self.x_mlp(modulated(x, rows_of(2), span)), rows_of(3), span, residual=x)
        return x


class CaptionEmbedding(nn.Module):
    def __init__(self, text_dim, hidden, dtype=torch.bfloat16):
        super().__init__()
        self.y_proj = nn.Linear(text_dim, hidden, dtype=dtype)

    def forward(self, prompt):
        return self.y_proj(prompt)


class FinalLayer(nn.Module):
    def __init__(self, hidden, channels, dtype=torch.bfloat16):
        super().__init__()
        self.linear = nn.Linear(hidden, channels, dtype=dtype)
        self.norm = RMSNorm(hidden, affine=False)
        self.scale_offset = ModulationTable(len(TIMESTEPS), hidden)

    def forward(self, video, step):
        return self.linear(modulate(video, table_rows(self.scale_offset.rows(), step)))


class ViduS3EditingBackbone(nn.Module):
    _offload_hooks = ["prefill"]
    # holds no weights itself: keeps MMGP from rounding its FP32 arguments to BF16 (the RoPE tables; forward rounds its latent itself)
    _lock_dtype = torch.float32

    def __init__(self, config, dtype=torch.bfloat16):
        super().__init__()
        hidden, heads, depth, ffn = config["hidden_size"], config["num_attention_heads"], config["num_layers"], config["ffn_hidden_size"]
        self.num_heads, self.head_dim, self.channels, self.caption_length = heads, hidden // heads, config["video_channels"], config["caption_length"]
        self.patch_embed = nn.Sequential(nn.Linear(self.channels, hidden, dtype=dtype), RMSNorm(hidden, dtype=dtype))
        self.c_embed = CaptionEmbedding(config["text_dim"], hidden, dtype)
        self.vidu_blocks = nn.ModuleList(EditingBlock(hidden, heads, ffn, i == depth - 1, dtype) for i in range(depth))
        self.final_layer = FinalLayer(hidden, self.channels, dtype)
        self._interrupt_check = None
        self.cache_layout = self.cache = self._kept_cache = None
        self._statistics_shapes = {}

    def prefill(self, reference, caption, reference_rope, reference_segment, frame_rows, q8=False):
        """Makes the KV cache of an edit whose frames have frame_rows tokens, with the keys and values of the reference tokens [tokens,
        channels] and caption [tokens, text dim] in every layer."""
        reference, caption = self.patch_embed(reference), self.c_embed(caption)
        self.open_cache(len(reference), len(caption), frame_rows, reference.device, q8)
        cache = self.cache
        text = slice(cache.main, cache.rows)  # the padded caption's rows (none unpadded)
        if cache.q8:
            cache.begin([(3, slice(0, cache.prefix))] + ([(3, slice(cache.sink_rows, cache.sink_rows + cache.caption))] if cache.caption else []))
        else:
            cache.begin([(0, slice(0, cache.prefix)), (1, slice(0, cache.prefix))] + ([(0, text), (1, text)] if cache.caption else []))
        for index, block in enumerate(self.vidu_blocks):
            reference, caption = block.prefill(reference, caption, reference_rope, reference_segment, cache.block(index))
            cache.commit(index)
            if self._interrupt_check is not None and self._interrupt_check():
                return

    def open_cache(self, references, captions, frame, device, q8=False):
        """The KV cache of every layer (references + caption + 9 frames of keys and values, the window's raw keys), registered as the
        state of the layers' CUDA graphs."""
        capacity = -(-captions // CAPTION_BUCKET) * CAPTION_BUCKET if PADDED_CAPTION else 0
        prefix = references if capacity else references + captions
        caption_at = prefix + (3 + WINDOW_FRAMES) * frame if capacity else references
        shape = (self.num_heads, self.head_dim)
        cache = self._kept_cache
        if cache is not None and (cache.prefix, cache.frame, cache.q8, cache.caption) != (prefix, frame, q8, capacity):
            # The full-window tables are created later. Replacing parked
            # tables then would also drop this edit's opening recordings.
            cuda_graphs.forget_state(self, "chunk tables")
            cache.release()  # another layout: its graphs go
            cache = None
        # kept from the previous edit otherwise (parked: the CUDA graphs reading it replay)
        self.cache = cache if cache is not None else EditCache(self.vidu_blocks, prefix, frame, shape, device, q8, capacity)
        self._kept_cache = None
        self.cache.scratch = tuple(cuda_graphs.state_tensors(self, "scratch", self.cache.scratch_shapes, device)) if q8 else ()
        cuda_graphs.register_state(self, "kv_cache", self.cache.state())
        full = prefix + (3 + WINDOW_FRAMES) * frame  # the rows a full cache's attention reads
        if self._statistics_shapes.get(full) is None:  # the quantizers' partial sums of the full cache (planned once on its shape and memory)
            scratch = torch.empty((1, full, *shape), dtype=torch.bfloat16, device=device)
            statistics = (token_mean.partial_buffer(scratch, 1), sage2_sm120.partial_buffer(scratch, True))
            self._statistics_shapes[full] = [] if statistics[0] is None else [(tuple(t.shape), t.dtype) for t in statistics]
            scratch = statistics = None
        shapes = self._statistics_shapes[full]
        # their contents: computed again by the first attention of a full cache ("first": every row stale)
        statistics = cuda_graphs.state_tensors(self, "statistics", shapes * len(self.vidu_blocks), device) if shapes else []
        valid = None
        if capacity:  # the caption's rows of the padded ones (the graphs read it in place)
            valid = cuda_graphs.state_tensors(self, "caption_valid", [((capacity,), torch.bool)], device)[0]
            valid.copy_(torch.arange(capacity, device=device) < captions)
        for index, block in enumerate(self.vidu_blocks):
            attention = block.self_attention
            attention.layout, attention.caption_valid = (references, prefix, frame, caption_at, capacity), valid
            attention.statistics = tuple(statistics[2 * index:2 * index + 2]) if shapes else None
        self.cache_layout = (prefix, frame)

    def close_cache(self):
        """The end of an edit: the cache and the state of the blocks' CUDA graphs give their VRAM back, their tensors and the graphs reading them
        kept for the next edit of the same layout (cuda_graphs.park_state, EditCache.park)."""
        cuda_graphs.park_state(self)
        for block in self.vidu_blocks:
            block.self_attention.statistics = None
        if self.cache is not None and self.cache.park():
            self._kept_cache = self.cache
        elif self.cache is not None:
            cuda_graphs.release_state(self, "kv_cache")
        self.cache_layout = self.cache = None

    def forward(self, video, source, step, chunk, write=None):
        """One Euler step of the frame being edited: video [tokens, channels] (its noisy latent), source [tokens, channels] (the source frame's
        latent: at the chunk's first step only, the source stream being the same at every step). Returns the velocity (FP32); the step that
        writes stores the frame's keys and values in the cache (write: "sink", the window slot of its frame, or None)."""
        velocities = self.forward_items([(video, source, step, chunk, write)])
        return None if velocities is None else velocities[0]

    def _writes(self, source, step, write):
        """The cache rows a pass keeps: [(EditCache tensor index, rows)]."""
        cache, writes = self.cache, []
        if source is not None:
            writes += [(3, slice(cache.source_rows, cache.sink_rows))] if cache.q8 else [(0, slice(cache.source_rows, cache.sink_rows)), (1, slice(cache.source_rows, cache.sink_rows))]
        if step == 1 and write == "sink":
            writes += [(0, slice(cache.sink_rows, cache.window_rows)), (1, slice(cache.sink_rows, cache.window_rows))]
        elif step == 1 and write is not None:
            slot = write * cache.frame
            writes += [(1, slice(cache.window_rows + slot, cache.window_rows + slot + cache.frame)), (2, slice(slot, slot + cache.frame))]
        return writes

    def forward_items(self, items):
        """forward() of several steps [(video, source, step, chunk, write)] in one pass over the blocks (a joint pass across chunks: the last
        step of a chunk, then the first step of the next one, which reads the cache rows the first wrote in the same block): each block runs
        them in their order, as if they ran one after the other (the same calls in the same order for every block), its weights loaded once.
        Returns their velocities (FP32), None when interrupted."""
        cache, states = self.cache, []
        for video, source, step, chunk, write in items:
            x = self.patch_embed(video.to(torch.bfloat16))
            if source is not None:  # the source frame's rows after the edited frame's: the blocks project both together
                x = torch.cat((x, self.patch_embed(source)))
            states.append([x, len(video), step, chunk, self._writes(source, step, write)])
        for index, block in enumerate(self.vidu_blocks):
            for state in states:
                x, rows, step, chunk, writes = state
                cache.begin(writes)
                state[0] = block(x, rows, step, chunk, cache.block(index))
                cache.commit(index)
            if self._interrupt_check is not None and self._interrupt_check():
                return None
        return [self.final_layer(x[:rows], step).float() for x, rows, step, _, _ in states]
